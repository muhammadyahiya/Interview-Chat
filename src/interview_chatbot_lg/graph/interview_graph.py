"""Interview-prep graph with parallel fan-out / fan-in.

Topology::

            ┌─────────────┐
            │  analyze    │   (resume analysis — needed by the rest)
            └──────┬──────┘
        ┌──────────┼───────────┐         (fan-out: run concurrently)
        ▼          ▼           ▼
    ┌───────┐  ┌────────┐  ┌────────────┐
    │skills │  │   hr   │  │ technical  │
    └───┬───┘  └────┬───┘  └─────┬──────┘
        └──────────┼────────────┘          (fan-in)
                   ▼
                 END

The three generation branches depend only on the resume + analysis, so they run
in the same LangGraph "superstep" — concurrently — instead of sequentially as in
the CrewAI version. Each branch writes a distinct state key (no reducer needed).
"""
from __future__ import annotations

import logging

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from ..chains import (
    build_questions_chain,
    build_resume_analysis_chain,
    build_skills_chain,
)
from ..tools.question_bank import retrieve_seed_questions
from .state import InterviewState

logger = logging.getLogger(__name__)

_FALLBACK = "_(generation unavailable — the local model did not return a result)_"


def _safe(chain, inputs: dict, what: str) -> str:
    """Invoke a chain, returning a fallback string instead of raising."""
    try:
        return (chain.invoke(inputs) or "").strip() or _FALLBACK
    except Exception as exc:  # noqa: BLE001 - one branch failing must not abort all
        logger.warning("Node %s failed: %s", what, exc)
        return f"{_FALLBACK}\n\n> error: {exc!r}"


def _analyze_node(state: InterviewState) -> dict:
    chain = build_resume_analysis_chain()
    out = _safe(
        chain,
        {"role": state["role"], "resume": state["resume"], "skills": state.get("skills_hint", "")},
        "analyze",
    )
    return {"analysis": out}


def _skills_node(state: InterviewState) -> dict:
    chain = build_skills_chain()
    out = _safe(chain, {"role": state["role"], "resume": state["resume"]}, "skills")
    return {"skills": out}


def _hr_node(state: InterviewState) -> dict:
    seeds = retrieve_seed_questions("behavioral", state["role"], state["resume"], limit=3)
    chain = build_questions_chain()
    out = _safe(
        chain,
        {
            "role": state["role"],
            "resume": state["resume"],
            "kind": "behavioural / HR",
            "count": 5,
            "guidance": "Focus on soft skills, collaboration, and ownership.",
            "seeds": "\n".join(f"- {s}" for s in seeds),
            "skills": state.get("skills_hint", ""),
        },
        "hr",
    )
    return {"hr_questions": out}


def _technical_node(state: InterviewState) -> dict:
    seeds = retrieve_seed_questions("technical", state["role"], state["resume"], limit=3)
    chain = build_questions_chain()
    out = _safe(
        chain,
        {
            "role": state["role"],
            "resume": state["resume"],
            "kind": "technical",
            "count": 5,
            "guidance": "Target technologies in the resume; test depth, not trivia.",
            "seeds": "\n".join(f"- {s}" for s in seeds),
            "skills": state.get("skills_hint", ""),
        },
        "technical",
    )
    return {"technical_questions": out}


def build_interview_graph():
    """Compile the interview graph with an in-memory checkpointer."""
    g = StateGraph(InterviewState)
    g.add_node("analyze", _analyze_node)
    g.add_node("skills", _skills_node)
    g.add_node("hr", _hr_node)
    g.add_node("technical", _technical_node)

    g.add_edge(START, "analyze")
    # Fan-out: these three run concurrently after analysis.
    g.add_edge("analyze", "skills")
    g.add_edge("analyze", "hr")
    g.add_edge("analyze", "technical")
    # Fan-in: END waits for all three branches.
    g.add_edge("skills", END)
    g.add_edge("hr", END)
    g.add_edge("technical", END)

    return g.compile(checkpointer=MemorySaver())


def run_interview_graph(role: str, resume: str, skills_hint: str = "") -> dict:
    """Run the interview graph and return the four output sections."""
    graph = build_interview_graph()
    config = {"configurable": {"thread_id": "interview"}}
    result = graph.invoke(
        {"role": role, "resume": resume, "skills_hint": skills_hint}, config=config
    )
    return {
        "analysis": result.get("analysis", ""),
        "skills": result.get("skills", ""),
        "hr_questions": result.get("hr_questions", ""),
        "technical_questions": result.get("technical_questions", ""),
    }
