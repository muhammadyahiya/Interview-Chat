"""Web search capability backed by DuckDuckGo (no API key required)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from crewai.tools import BaseTool

from ..config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str

    def as_markdown(self) -> str:
        return f"- **{self.title}**\n  {self.snippet}\n  <{self.url}>"


def web_search(query: str, max_results: int | None = None) -> list[SearchResult]:
    """Run a DuckDuckGo text search and return structured results.

    Returns an empty list (never raises) if the search backend is unavailable,
    so callers can degrade gracefully.
    """
    settings = get_settings()
    limit = max_results or settings.web_search_max_results
    try:
        from ddgs import DDGS  # imported lazily so the package stays optional
    except ImportError:  # pragma: no cover - dependency guaranteed in pyproject
        logger.warning("ddgs package not installed; web search disabled.")
        return []

    results: list[SearchResult] = []
    try:
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=limit):
                results.append(
                    SearchResult(
                        title=item.get("title", "").strip(),
                        url=item.get("href", item.get("url", "")).strip(),
                        snippet=item.get("body", "").strip(),
                    )
                )
    except Exception as exc:  # noqa: BLE001 - network errors must not crash agents
        logger.warning("Web search failed for %r: %s", query, exc)
        return []
    return results


def format_results(query: str, results: list[SearchResult]) -> str:
    if not results:
        return f"No web results found for '{query}'."
    body = "\n".join(r.as_markdown() for r in results)
    return f"Web search results for '{query}':\n{body}"


class WebSearchTool(BaseTool):
    """CrewAI tool wrapper around :func:`web_search`."""

    name: str = "Web Search"
    description: str = (
        "Search the public web for up-to-date information. Input a concise "
        "search query string. Returns titles, snippets and URLs."
    )

    def _run(self, query: str) -> str:
        return format_results(query, web_search(query))
