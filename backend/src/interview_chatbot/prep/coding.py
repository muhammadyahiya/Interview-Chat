"""Run candidate Python code against a challenge's test cases in an isolated subprocess.

Isolation: separate interpreter in isolated mode (``-I``), empty environment,
temp working directory, wall-clock timeout, and POSIX CPU/file-size rlimits.
This is a best-effort local sandbox, NOT a security boundary for untrusted
multi-tenant use; run inside a container for that.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile

TIMEOUT_SECONDS = 5
MAX_CODE_CHARS = 20_000

_HARNESS = r"""
import json, sys, os, io, traceback
payload = json.loads(sys.stdin.read())
real_out = sys.stdout
sys.stdout = io.StringIO()  # swallow user prints so only our JSON is emitted
out = {"error": None, "cases": []}
ns = {"__name__": "candidate"}
try:
    exec(compile(payload["code"], "<candidate>", "exec"), ns)
    fn = ns[payload["function"]]
except KeyError:
    out["error"] = "Function '%s' not defined." % payload["function"]
except BaseException:
    out["error"] = traceback.format_exc(limit=3)
if out["error"] is None:
    for args, expected in payload["tests"]:
        case = {"args": args, "expected": expected}
        try:
            got = fn(*args)
            case.update(got=got, passed=got == expected)
        except BaseException as e:
            case.update(got=None, passed=False, error=type(e).__name__ + ": " + str(e))
        out["cases"].append(case)
sys.stdout = real_out
print(json.dumps(out, default=repr))
"""


def _limits() -> None:  # pragma: no cover - runs in child
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_SECONDS, TIMEOUT_SECONDS))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))


def run_challenge(code: str, challenge: dict) -> dict:
    """Return ``{passed, total, error, cases}``."""
    total = len(challenge["tests"])
    if not code or not code.strip():
        return {"passed": 0, "total": total, "error": "No code submitted.", "cases": []}
    if len(code) > MAX_CODE_CHARS:
        return {"passed": 0, "total": total, "error": "Code too long.", "cases": []}
    payload = json.dumps({"code": code, "function": challenge["function"], "tests": challenge["tests"]})
    kwargs = {} if sys.platform == "win32" else {"preexec_fn": _limits}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _HARNESS],
                input=payload, capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
                cwd=tmp, env={}, **kwargs,
            )
    except subprocess.TimeoutExpired:
        return {"passed": 0, "total": total, "error": f"Timed out after {TIMEOUT_SECONDS}s.", "cases": []}
    try:
        out = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"passed": 0, "total": total, "error": (proc.stderr or "Execution failed.")[-500:], "cases": []}
    passed = sum(1 for c in out["cases"] if c.get("passed"))
    return {"passed": passed, "total": total, "error": out["error"], "cases": out["cases"]}
