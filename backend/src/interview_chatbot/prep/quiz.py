"""Quiz building/grading and resume-driven skill detection."""
from __future__ import annotations

import random

from .content import QUESTIONS, SKILLS


def detect_skills(resume_text: str) -> list[str]:
    """Return skill slugs mentioned in the resume (keyword match)."""
    text = (resume_text or "").lower()
    return [slug for slug, meta in SKILLS.items() if any(a in text for a in meta["aliases"])]


def build_quiz(
    skills: list[str] | None = None,
    per_skill: int = 2,
    seen: set[str] | None = None,
    seed: int | None = None,
) -> list[dict]:
    """Pick ``per_skill`` questions per skill, preferring ones not seen before (for re-tests)."""
    rng = random.Random(seed)
    seen = seen or set()
    quiz: list[dict] = []
    for skill in skills or list(SKILLS):
        pool = [q for q in QUESTIONS if q["skill"] == skill]
        fresh = [q for q in pool if q["id"] not in seen]
        stale = [q for q in pool if q["id"] in seen]
        rng.shuffle(fresh)
        rng.shuffle(stale)
        quiz.extend((fresh + stale)[:per_skill])
    return quiz


def grade_quiz(quiz: list[dict], answers: dict[str, int]) -> dict:
    """``answers`` maps question id -> chosen option index."""
    by_skill: dict[str, list[int]] = {}
    review = []
    for q in quiz:
        ok = answers.get(q["id"]) == q["answer"]
        c, t = by_skill.setdefault(q["skill"], [0, 0])
        by_skill[q["skill"]] = [c + ok, t + 1]
        review.append({"id": q["id"], "skill": q["skill"], "correct": ok, "explain": q["explain"],
                       "right_answer": q["options"][q["answer"]]})
    return {"results": {s: (c, t) for s, (c, t) in by_skill.items()}, "review": review}
