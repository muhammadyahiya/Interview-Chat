"""Command-line interface for headless runs and health checks."""
from __future__ import annotations

import argparse
import os
import sys
import time

from .llm import check_llm_health
from .service import run_interview, run_match, run_research


def _section(title: str, body: str) -> None:
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60 + f"\n{body}")


def _maybe_file(value: str) -> str:
    if os.path.isfile(value):
        with open(value, encoding="utf-8") as fh:
            return fh.read()
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="interview-chatbot-lg", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="Check the active LLM provider connection.")

    p_i = sub.add_parser("interview", help="Run the parallel interview graph.")
    p_i.add_argument("--role", required=True)
    p_i.add_argument("--resume", required=True, help="Resume text or path to a file.")

    p_m = sub.add_parser("match", help="Match a resume against a job description.")
    p_m.add_argument("--resume", required=True)
    p_m.add_argument("--jd", required=True)

    p_r = sub.add_parser("research", help="Run the deep-research subgraph.")
    p_r.add_argument("--topic", required=True)

    args = parser.parse_args(argv)

    if args.command == "health":
        ok, msg = check_llm_health()
        print(("OK: " if ok else "ERROR: ") + msg)
        return 0 if ok else 1

    if args.command == "interview":
        start = time.time()
        result = run_interview(args.role, _maybe_file(args.resume))
        _section("RESUME ANALYSIS", result["analysis"])
        _section("SKILLS", result["skills"])
        _section("HR QUESTIONS", result["hr_questions"])
        _section("TECHNICAL QUESTIONS", result["technical_questions"])
        print(f"\n[done in {time.time() - start:.1f}s]")
        return 0

    if args.command == "match":
        print(run_match(_maybe_file(args.resume), _maybe_file(args.jd)))
        return 0

    if args.command == "research":
        print(run_research(args.topic))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
