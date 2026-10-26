"""Learning cycle: weak areas -> learning items -> unlock re-test -> track improvement."""
from __future__ import annotations

from .content import RESOURCES, SKILLS
from .store import PASS_THRESHOLD, ProgressStore


def resources_for(store: ProgressStore, skill: str) -> list[dict]:
    done = store.completed()
    items = list(RESOURCES.get(skill, [])) + [r for r in store.custom_resources() if r["skill"] == skill]
    return [{**r, "done": r["id"] in done} for r in items]


def learning_plan(store: ProgressStore) -> list[dict]:
    """One entry per weak skill, with its resources and whether a re-test is unlocked."""
    mastery = store.mastery()
    plan = []
    for skill in store.weak_skills():
        items = resources_for(store, skill)
        plan.append({
            "skill": skill,
            "name": SKILLS.get(skill, {}).get("name", skill),
            "score": mastery[skill],
            "resources": items,
            "retest_ready": bool(items) and all(r["done"] for r in items),
        })
    return plan


def retest_skills(store: ProgressStore) -> list[str]:
    return [p["skill"] for p in learning_plan(store) if p["retest_ready"]]


def improvement(store: ProgressStore) -> dict[str, dict]:
    """Per-skill first/latest score and delta, for skills attempted more than once."""
    out = {}
    for skill in store.mastery():
        h = store.history_by_skill(skill)
        out[skill] = {"first": h[0], "latest": h[-1], "delta": round(h[-1] - h[0], 1),
                      "attempts": len(h), "passed": h[-1] >= PASS_THRESHOLD}
    return out
