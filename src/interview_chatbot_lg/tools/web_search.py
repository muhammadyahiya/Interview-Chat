"""Web search via DuckDuckGo (no API key). Exposed as a function and LC tool."""
from __future__ import annotations

import logging
from dataclasses import dataclass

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
    """Run a DuckDuckGo text search. Returns [] on failure (never raises)."""
    limit = max_results or get_settings().web_search_max_results
    try:
        from ddgs import DDGS
    except ImportError:  # pragma: no cover
        logger.warning("ddgs not installed; web search disabled.")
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
    except Exception as exc:  # noqa: BLE001
        logger.warning("Web search failed for %r: %s", query, exc)
        return []
    return results


def format_results(query: str, results: list[SearchResult]) -> str:
    if not results:
        return f"No web results found for '{query}'."
    body = "\n".join(r.as_markdown() for r in results)
    return f"Web search results for '{query}':\n{body}"


def make_web_search_tool():
    """Expose web search as a LangChain tool for tool-calling agents."""
    from langchain_core.tools import tool

    @tool
    def web_search_tool(query: str) -> str:
        """Search the public web for up-to-date information. Input a concise query."""
        return format_results(query, web_search(query))

    return web_search_tool
