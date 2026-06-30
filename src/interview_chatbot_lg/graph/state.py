"""Typed graph state definitions with reducers for parallel writes."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class InterviewState(TypedDict, total=False):
    """State for the interview-prep graph.

    Inputs (read-only): role, resume, skills_hint.
    Each parallel branch writes a distinct output key, so no reducer is needed
    for them — LangGraph merges disjoint keys produced in the same superstep.
    """

    # inputs
    role: str
    resume: str
    skills_hint: str
    # outputs (one writer each)
    analysis: str
    skills: str
    hr_questions: str
    technical_questions: str


class ResearchState(TypedDict, total=False):
    """State for the deep-research map-reduce subgraph."""

    topic: str
    subqueries: list[str]
    # ``findings`` is written by many parallel search nodes -> needs a reducer.
    findings: Annotated[list[str], operator.add]
    briefing: str
