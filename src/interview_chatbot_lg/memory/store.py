"""Two-tier memory.

* **Short-term (session)** — :class:`SessionMemory` keeps the current session's
  events in memory (held in Streamlit ``session_state``). It provides a compact
  transcript that can be fed back into prompts for continuity.
* **Long-term (history)** — :class:`HistoryStore` persists every completed
  activity to a per-user JSONL file so it survives restarts. It powers the
  dashboard metrics and the activity history view.

Each event is a dict::

    {"id", "ts", "kind", "topic", "score", "summary", "detail"}

``kind`` ∈ {interview, mock, mock_answer, coding, research, match}.
"""
from __future__ import annotations

import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..config import get_settings

_lock = threading.Lock()
_SCORE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*/\s*10")


def extract_score(text: str) -> float | None:
    """Pull a ``X/10`` score out of evaluation text, if present."""
    if not text:
        return None
    match = _SCORE_RE.search(text)
    if not match:
        return None
    try:
        val = float(match.group(1))
        return max(0.0, min(10.0, val))
    except ValueError:
        return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SessionMemory:
    """Short-term, in-session memory (the running conversation)."""

    events: list[dict] = field(default_factory=list)

    def add(self, kind: str, summary: str, **extra) -> None:
        self.events.append({"ts": _now(), "kind": kind, "summary": summary, **extra})

    def transcript(self, limit: int = 8) -> str:
        """Compact recent context to inject into prompts for continuity."""
        recent = self.events[-limit:]
        return "\n".join(f"- [{e['kind']}] {e['summary']}" for e in recent)

    def clear(self) -> None:
        self.events.clear()


class HistoryStore:
    """Per-user, append-only long-term history (JSONL)."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add_event(
        self, kind: str, topic: str = "", score: float | None = None,
        summary: str = "", detail: dict | None = None,
    ) -> dict:
        event = {
            "id": uuid.uuid4().hex[:12],
            "ts": _now(),
            "kind": kind,
            "topic": topic,
            "score": score,
            "summary": summary,
            "detail": detail or {},
        }
        with _lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event) + "\n")
        return event

    def events(self, kind: str | None = None, limit: int | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        out: list[dict] = []
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if kind is None or ev.get("kind") == kind:
                    out.append(ev)
        if limit:
            out = out[-limit:]
        return out

    def metrics(self) -> dict:
        """Aggregate metrics for the dashboard."""
        events = self.events()
        scored = [e for e in events if isinstance(e.get("score"), (int, float))]
        by_kind: dict[str, int] = {}
        by_topic: dict[str, int] = {}
        for e in events:
            by_kind[e["kind"]] = by_kind.get(e["kind"], 0) + 1
            if e.get("topic"):
                by_topic[e["topic"]] = by_topic.get(e["topic"], 0) + 1

        avg = round(sum(e["score"] for e in scored) / len(scored), 1) if scored else None
        # Score timeline (chronological) for charting.
        timeline = [
            {"ts": e["ts"], "score": e["score"], "kind": e["kind"]}
            for e in scored
        ]
        return {
            "total_activities": len(events),
            "counts_by_kind": by_kind,
            "counts_by_topic": by_topic,
            "avg_score": avg,
            "scored_count": len(scored),
            "timeline": timeline,
            "best_score": max((e["score"] for e in scored), default=None),
        }


def get_history_store(username: str) -> HistoryStore:
    safe = re.sub(r"[^a-z0-9_-]+", "_", (username or "anon").lower())
    return HistoryStore(get_settings().users_path / safe / "history.jsonl")
