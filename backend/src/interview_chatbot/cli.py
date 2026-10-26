"""Command-line interface for quick, headless runs and health checks."""
from __future__ import annotations

import argparse
import sys

from .crew import run_interview, run_match, run_research
from .llm import check_ollama_health


def _print_section(title: str, body: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print(body)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="interview-chatbot", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="Check the LLM / Ollama connection.")

    p_interview = sub.add_parser("interview", help="Run the interview pipeline.")
    p_interview.add_argument("--role", required=True)
    p_interview.add_argument("--resume", required=True, help="Resume text or path to a .txt file.")
    p_interview.add_argument("--research", action="store_true", help="Enable web research.")

    p_match = sub.add_parser("match", help="Match a resume against a job description.")
    p_match.add_argument("--resume", required=True)
    p_match.add_argument("--jd", required=True)

    p_research = sub.add_parser("research", help="Run a research briefing.")
    p_research.add_argument("--topic", required=True)

    args = parser.parse_args(argv)

    if args.command == "health":
        ok, msg = check_ollama_health()
        print(("OK: " if ok else "ERROR: ") + msg)
        return 0 if ok else 1

    def _maybe_file(value: str) -> str:
        import os

        if os.path.isfile(value):
            with open(value, encoding="utf-8") as fh:
                return fh.read()
        return value

    if args.command == "interview":
        result = run_interview(args.role, _maybe_file(args.resume), use_research=args.research)
        _print_section("RESUME ANALYSIS", result["resume"])
        _print_section("SKILLS", result["skills"])
        _print_section("HR QUESTIONS", result["hr_questions"])
        _print_section("TECHNICAL QUESTIONS", result["questions"])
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
