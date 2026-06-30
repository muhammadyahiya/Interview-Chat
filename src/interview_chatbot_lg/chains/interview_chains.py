"""LCEL chain builders.

Each builder returns a runnable ``prompt | llm | StrOutputParser`` chain with
retry behaviour. Chains are deliberately small and single-purpose so the
LangGraph layer can compose and parallelise them.
"""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable

from ..llm import get_chat_llm
from . import prompts


def _llm(temperature: float | None = None):
    # Retry transient Ollama hiccups; small models occasionally drop connections.
    return get_chat_llm(temperature=temperature).with_retry(
        stop_after_attempt=2, wait_exponential_jitter=True
    )


def build_resume_analysis_chain(temperature: float = 0.2) -> Runnable:
    return prompts.RESUME_ANALYSIS | _llm(temperature) | StrOutputParser()


def build_skills_chain(temperature: float = 0.1) -> Runnable:
    return prompts.SKILLS | _llm(temperature) | StrOutputParser()


def build_questions_chain(temperature: float = 0.5) -> Runnable:
    """Reusable for HR/technical/etc. via the ``kind``/``guidance``/``seeds`` inputs."""
    return prompts.QUESTIONS | _llm(temperature) | StrOutputParser()


def build_match_chain(temperature: float = 0.2) -> Runnable:
    return prompts.MATCH | _llm(temperature) | StrOutputParser()


def build_evaluation_chain(temperature: float = 0.2) -> Runnable:
    return prompts.EVALUATION | _llm(temperature) | StrOutputParser()


def build_subquery_chain(temperature: float = 0.4) -> Runnable:
    return prompts.SUBQUERIES | _llm(temperature) | StrOutputParser()


def build_synthesis_chain(temperature: float = 0.3) -> Runnable:
    return prompts.SYNTHESIS | _llm(temperature) | StrOutputParser()


def build_overall_feedback_chain(temperature: float = 0.3) -> Runnable:
    return prompts.OVERALL_FEEDBACK | _llm(temperature) | StrOutputParser()


def build_coding_questions_chain(temperature: float = 0.5) -> Runnable:
    return prompts.CODING_QUESTIONS | _llm(temperature) | StrOutputParser()


def build_code_evaluation_chain(temperature: float = 0.2) -> Runnable:
    return prompts.CODE_EVALUATION | _llm(temperature) | StrOutputParser()


def build_mock_coding_chain(temperature: float = 0.5) -> Runnable:
    return prompts.MOCK_CODING | _llm(temperature) | StrOutputParser()


def build_resume_questions_chain(temperature: float = 0.6) -> Runnable:
    return prompts.RESUME_QUESTIONS | _llm(temperature) | StrOutputParser()


def build_mock_questions_batch_chain(temperature: float = 0.6) -> Runnable:
    """Single-call chain that generates all interview phases at once."""
    return prompts.MOCK_QUESTIONS_BATCH | _llm(temperature) | StrOutputParser()
