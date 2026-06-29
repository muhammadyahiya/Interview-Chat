"""Deep research capability.

Performs an iterative research loop: it expands a topic into several focused
sub-queries, runs web searches for each, aggregates the findings, and asks the
LLM to synthesise a structured briefing. Falls back to a raw findings dump if
the LLM is unavailable.
"""
from __future__ import annotations

import logging

from crewai.tools import BaseTool

from ..config import get_settings
from .web_search_tool import web_search, format_results

logger = logging.getLogger(__name__)


def _generate_subqueries(topic: str, max_queries: int) -> list[str]:
    """Derive focused sub-queries for a research topic.

    Uses a deterministic template so deep research works even when the LLM is
    offline; the synthesis step (below) still uses the LLM when available.
    """
    base = topic.strip().rstrip("?")
    angles = [
        base,
        f"{base} interview questions",
        f"{base} key concepts and best practices",
        f"{base} latest trends 2026",
        f"{base} common mistakes",
        f"{base} real world examples",
    ]
    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique = []
    for q in angles:
        if q.lower() not in seen:
            seen.add(q.lower())
            unique.append(q)
    return unique[:max_queries]


def deep_research(topic: str, max_queries: int | None = None) -> str:
    """Run a multi-step research workflow and return a synthesised briefing."""
    settings = get_settings()
    n = max_queries or settings.deep_research_max_queries
    subqueries = _generate_subqueries(topic, n)

    findings_blocks: list[str] = []
    for q in subqueries:
        results = web_search(q, max_results=3)
        if results:
            findings_blocks.append(format_results(q, results))

    if not findings_blocks:
        return (
            f"Deep research on '{topic}' could not gather web sources "
            "(search backend unavailable). Try again or check connectivity."
        )

    raw_findings = "\n\n".join(findings_blocks)

    # Synthesise with the LLM when possible.
    try:
        from ..llm import get_llm

        llm = get_llm()
        prompt = (
            "You are a research analyst. Using ONLY the web findings below, "
            f"write a concise, well-structured briefing on: '{topic}'.\n"
            "Include: (1) Overview, (2) Key points, (3) Things to know for an "
            "interview, (4) Sources (list the URLs you used).\n\n"
            f"WEB FINDINGS:\n{raw_findings}"
        )
        synthesis = llm.call(prompt)
        return synthesis if isinstance(synthesis, str) else str(synthesis)
    except Exception as exc:  # noqa: BLE001 - never fail the research call
        logger.warning("LLM synthesis failed, returning raw findings: %s", exc)
        return f"Research findings for '{topic}':\n\n{raw_findings}"


class DeepResearchTool(BaseTool):
    """CrewAI tool wrapper around :func:`deep_research`."""

    name: str = "Deep Research"
    description: str = (
        "Conduct in-depth, multi-step research on a topic. Input a topic or "
        "question. Runs several web searches and returns a synthesised briefing "
        "with sources. Use for thorough background research, not quick lookups."
    )

    def _run(self, topic: str) -> str:
        return deep_research(topic)
