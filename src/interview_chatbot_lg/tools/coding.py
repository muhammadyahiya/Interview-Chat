"""Coding-interview helpers: parse generated problems and run Python code.

Code execution is **best-effort and local-dev only**. Python runs in a separate
subprocess with a wall-clock timeout. Other languages are not executed here;
they are assessed by the LLM evaluator instead.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_PROBLEM_RE = re.compile(r"^#{2,3}\s*Problem\s*\d*\s*:?\s*(.*)$", re.IGNORECASE | re.MULTILINE)


@dataclass
class CodingProblem:
    title: str
    statement: str

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.statement}".strip()


def parse_problems(markdown: str) -> list[CodingProblem]:
    """Split LLM output into individual problems by their ``### Problem N:`` headers."""
    if not markdown:
        return []
    matches = list(_PROBLEM_RE.finditer(markdown))
    if not matches:
        # No headers — treat the whole thing as one problem.
        return [CodingProblem(title="Coding Problem", statement=markdown.strip())]
    problems: list[CodingProblem] = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        title = m.group(1).strip() or f"Problem {i + 1}"
        problems.append(CodingProblem(title=title, statement=markdown[start:end].strip()))
    return problems


@dataclass
class RunResult:
    ran: bool
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    exit_code: int | None = None

    def as_markdown(self) -> str:
        if not self.ran:
            return "_Execution not available for this language; evaluated statically._"
        if self.timed_out:
            return "⏱ **Execution timed out.**"
        parts = [f"**Exit code:** {self.exit_code}"]
        if self.stdout.strip():
            parts.append(f"**stdout:**\n```\n{self.stdout.strip()[:2000]}\n```")
        if self.stderr.strip():
            parts.append(f"**stderr:**\n```\n{self.stderr.strip()[:2000]}\n```")
        return "\n".join(parts)


def run_python(code: str, timeout: int = 8) -> RunResult:
    """Execute Python code in a subprocess with a timeout. Local-dev only."""
    if not code.strip():
        return RunResult(ran=True, exit_code=0, stdout="(no code)")
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "solution.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
            )
            return RunResult(
                ran=True, stdout=proc.stdout, stderr=proc.stderr, exit_code=proc.returncode
            )
        except subprocess.TimeoutExpired:
            return RunResult(ran=True, timed_out=True)
        except Exception as exc:  # noqa: BLE001
            return RunResult(ran=True, stderr=f"Runner error: {exc!r}", exit_code=-1)
