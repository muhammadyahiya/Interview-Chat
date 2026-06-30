"""Persistent per-user resume storage + asked-questions tracking.

Resumes are saved as plain text so the user only uploads once.
Asked questions are tracked in a JSONL file for deduplication.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from ..config import get_settings

_lock = threading.Lock()


def _user_dir(username: str) -> Path:
    safe = re.sub(r"[^a-z0-9_-]+", "_", (username or "anon").lower())
    p = get_settings().users_path / safe
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_resume(username: str, resume_text: str) -> None:
    path = _user_dir(username) / "resume.txt"
    with _lock:
        path.write_text(resume_text, encoding="utf-8")


def load_resume(username: str) -> str:
    path = _user_dir(username) / "resume.txt"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return ""


def save_asked_questions(username: str, questions: list[str]) -> None:
    """Append questions to the user's asked-questions log."""
    path = _user_dir(username) / "asked_questions.jsonl"
    with _lock:
        with path.open("a", encoding="utf-8") as fh:
            for q in questions:
                fh.write(json.dumps({"q": q.strip()}) + "\n")


def load_asked_questions(username: str) -> set[str]:
    """Load all previously asked questions (normalised lowercase) for dedup."""
    path = _user_dir(username) / "asked_questions.jsonl"
    if not path.exists():
        return set()
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            seen.add(obj["q"].strip().lower())
        except (json.JSONDecodeError, KeyError):
            continue
    return seen
