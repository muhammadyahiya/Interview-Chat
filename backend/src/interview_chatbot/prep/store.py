"""Per-user progress store: attempts, skill mastery, completed learning items."""
from __future__ import annotations

import hashlib
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..config import get_settings

PASS_THRESHOLD = 70  # percent; below this a skill is a "weak area"
_lock = threading.Lock()


class ProgressStore:
    def __init__(self, username: str):
        name = (username or "").strip().lower()
        if not name:
            raise ValueError("username required")
        digest = hashlib.sha256(name.encode()).hexdigest()[:24]
        folder = get_settings().data_path / "progress"
        folder.mkdir(parents=True, exist_ok=True)
        self.path: Path = folder / f"{digest}.json"

    # ----- persistence -----
    def _read(self) -> dict:
        if not self.path.exists():
            return {"attempts": [], "completed": [], "custom_resources": [], "resume_text": ""}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, data: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    # ----- resume -----
    def save_resume(self, text: str) -> None:
        with _lock:
            d = self._read()
            d["resume_text"] = text
            self._write(d)

    def load_resume(self) -> str:
        return self._read().get("resume_text", "")

    # ----- attempts -----
    def record_attempt(self, kind: str, results: dict[str, tuple[int, int]], meta: dict | None = None) -> dict:
        """Store an attempt. ``results`` maps skill -> (correct, total)."""
        skills = {s: {"correct": c, "total": t} for s, (c, t) in results.items() if t > 0}
        correct = sum(v["correct"] for v in skills.values())
        total = sum(v["total"] for v in skills.values())
        attempt = {
            "id": uuid.uuid4().hex[:8],
            "ts": datetime.now(timezone.utc).isoformat(),
            "kind": kind,
            "skills": skills,
            "score": round(100 * correct / total, 1) if total else 0.0,
            "meta": meta or {},
        }
        with _lock:
            d = self._read()
            d["attempts"].append(attempt)
            self._write(d)
        return attempt

    def attempts(self) -> list[dict]:
        return self._read()["attempts"]

    def seen_question_ids(self) -> set[str]:
        ids: set[str] = set()
        for a in self.attempts():
            if a["kind"] == "quiz":
                ids.update(a["meta"].get("question_ids", []))
        return ids

    def mastery(self) -> dict[str, float]:
        """Latest percentage per skill (most recent attempt touching it)."""
        latest: dict[str, float] = {}
        for a in self.attempts():
            for s, v in a["skills"].items():
                latest[s] = round(100 * v["correct"] / v["total"], 1)
        return latest

    def history_by_skill(self, skill: str) -> list[float]:
        return [
            round(100 * a["skills"][skill]["correct"] / a["skills"][skill]["total"], 1)
            for a in self.attempts()
            if skill in a["skills"]
        ]

    def weak_skills(self, threshold: float = PASS_THRESHOLD) -> list[str]:
        return sorted((s for s, p in self.mastery().items() if p < threshold), key=lambda s: self.mastery()[s])

    # ----- learning items -----
    def completed(self) -> set[str]:
        return set(self._read()["completed"])

    def set_completed(self, resource_id: str, done: bool = True) -> None:
        with _lock:
            d = self._read()
            s = set(d["completed"])
            (s.add if done else s.discard)(resource_id)
            d["completed"] = sorted(s)
            self._write(d)

    def custom_resources(self) -> list[dict]:
        return self._read()["custom_resources"]

    def add_custom_resource(self, skill: str, title: str, url: str) -> dict:
        if not url.lower().startswith(("http://", "https://")):
            raise ValueError("URL must start with http:// or https://")
        item = {"id": "u_" + uuid.uuid4().hex[:8], "skill": skill, "kind": "url", "title": title or url, "url": url, "minutes": 0}
        with _lock:
            d = self._read()
            d["custom_resources"].append(item)
            self._write(d)
        return item
