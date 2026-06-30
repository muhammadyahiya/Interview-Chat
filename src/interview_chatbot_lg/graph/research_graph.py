"""LangGraph deep-research subgraph (map-reduce).

Topology::

    plan ──(Send per query)──▶ search ──▶ synthesize ──▶ END
                              (parallel)

Inspired by LangChain's Open Deep Research supervisor pattern, but simplified
for a small local model: the *graph* owns control flow (so we never rely on the
3B model to emit valid tool calls). ``plan`` expands the topic into sub-queries;
each is dispatched to a parallel ``search`` node via ``Send``; their findings
accumulate through a reducer; ``synthesize`` writes the final briefing.
"""
from __future__ import annotations

import logging

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from ..chains import build_subquery_chain, build_synthesis_chain
from ..config import get_settings
from ..tools.web_search import format_results, web_search
from .state import ResearchState

logger = logging.getLogger(__name__)


def _plan_node(state: ResearchState) -> dict:
    """Generate focused sub-queries (LLM, with a deterministic fallback)."""
    topic = state["topic"]
    n = get_settings().deep_research_max_queries
    try:
        raw = build_subquery_chain().invoke({"topic": topic, "n": n})
        queries = [ln.strip(" -•\t") for ln in raw.splitlines() if ln.strip()]
        queries = [q for q in queries if len(q) > 3][:n]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Subquery generation failed (%s); using templates.", exc)
        queries = []
    if not queries:
        base = topic.rstrip("?")
        queries = [base, f"{base} interview questions", f"{base} best practices", f"{base} 2026 trends"][:n]
    return {"subqueries": queries}


def _fan_out(state: ResearchState):
    """Dispatch one parallel ``search`` task per sub-query."""
    return [Send("search", {"query": q}) for q in state["subqueries"]]


def _search_node(payload: dict) -> dict:
    """Run a single web search; append its findings via the state reducer."""
    query = payload["query"]
    results = web_search(query, max_results=3)
    if not results:
        return {"findings": []}
    return {"findings": [format_results(query, results)]}


def _synthesize_node(state: ResearchState) -> dict:
    findings = "\n\n".join(state.get("findings", []))
    if not findings:
        return {
            "briefing": (
                f"Could not gather web sources for '{state['topic']}'. "
                "Check connectivity and try again."
            )
        }
    try:
        briefing = build_synthesis_chain().invoke(
            {"topic": state["topic"], "findings": findings}
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Synthesis failed (%s); returning raw findings.", exc)
        briefing = f"Research findings for '{state['topic']}':\n\n{findings}"
    return {"briefing": briefing}


def build_research_graph():
    g = StateGraph(ResearchState)
    g.add_node("plan", _plan_node)
    g.add_node("search", _search_node)
    g.add_node("synthesize", _synthesize_node)

    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", _fan_out, ["search"])
    g.add_edge("search", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()


def run_research_graph(topic: str) -> str:
    graph = build_research_graph()
    result = graph.invoke({"topic": topic})
    return result.get("briefing", "")
