"""Coordinator — wires agents, tools, and tasks into runnable CrewAI pipelines.

Reliability strategy for small local models (llama3.2:3B):
    * Resume context and user-defined skill guidance are injected as *text* into
      task descriptions (deterministic, no tool-calling required).
    * Resume RAG is performed up-front with the deterministic keyword retriever.
    * The reasoning agents (resume/skill/HR/technical/match/evaluation) run
      tool-free, which avoids the tool-calling thrash that crashes 3B models.
    * Genuine agent tool-use (web search, deep research, MCP) is reserved for the
      research agent, with a deterministic fallback when the agent fails.

Public entry points used by the UI and CLI:
    * :func:`run_interview`   — full resume → skills → HR + technical questions
    * :func:`run_match`       — resume vs. job-description match analysis
    * :func:`run_evaluation`  — score a candidate's answer
    * :func:`run_research`    — web/deep research briefing for a topic
"""
from __future__ import annotations

import logging
import traceback

from crewai import Crew, Process

from ..agents import (
    create_answer_evaluator_agent,
    create_hr_interviewer_agent,
    create_research_agent,
    create_resume_analyst_agent,
    create_resume_match_agent,
    create_skill_extractor_agent,
    create_technical_interviewer_agent,
)
from ..skills import SkillTool, get_skill_registry
from ..tasks import (
    analyze_resume_task,
    evaluate_answer_task,
    extract_skills_task,
    generate_hr_questions_task,
    generate_technical_questions_task,
    match_resume_task,
    research_topic_task,
)
from ..tools import (
    DeepResearchTool,
    ResumeRetrieverTool,
    WebSearchTool,
    deep_research,
    load_mcp_tools,
)

logger = logging.getLogger(__name__)


def build_shared_tools(resume_text: str | None = None, include_research: bool = True):
    """Assemble a tool set (used by the research agent and for introspection).

    Always includes the skill-lookup tool and (optionally) web search, deep
    research and MCP tools. A resume retriever is added when resume text is
    supplied. The core reasoning pipeline does not use these — see module docs.
    """
    tools = []
    if resume_text:
        tools.append(ResumeRetrieverTool(resume_text=resume_text))
    if include_research:
        tools.append(WebSearchTool())
        tools.append(DeepResearchTool())
    tools.append(SkillTool(get_skill_registry()))
    tools.extend(load_mcp_tools())
    return tools


def _skill_hint(selected_skills: list[str] | None) -> str:
    try:
        return get_skill_registry().combined_instructions(selected_skills)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load skill instructions: %s", exc)
        return ""


def _run_single(agent, task) -> str:
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    result = crew.kickoff()
    return (result.raw if result else "").strip()


def run_interview(
    role: str,
    resume: str,
    selected_skills: list[str] | None = None,
    use_research: bool = False,
) -> dict:
    """Run the full interview-prep pipeline. Returns a dict of section outputs."""
    try:
        skill_hint = _skill_hint(selected_skills)

        # Deterministic resume RAG: retrieve the most relevant passages up-front.
        retriever = ResumeRetrieverTool(resume_text=resume)
        resume_context = retriever.search(
            "experience skills projects education achievements", top_k=8
        )

        # Optional deterministic research augmentation (no agent tool-calling).
        research = ""
        if use_research:
            research = deep_research(f"{role} interview preparation")

        resume_agent = create_resume_analyst_agent()
        skill_agent = create_skill_extractor_agent()
        hr_agent = create_hr_interviewer_agent()
        tech_agent = create_technical_interviewer_agent()

        resume_task = analyze_resume_task(resume_agent, role, resume_context, skill_hint, research)
        skills_task = extract_skills_task(skill_agent, role, resume_context, [resume_task], skill_hint)
        hr_task = generate_hr_questions_task(
            hr_agent, role, resume_context, [resume_task], skill_hint, research
        )
        tech_task = generate_technical_questions_task(
            tech_agent, role, resume_context, [skills_task, resume_task], skill_hint, research
        )

        crew = Crew(
            agents=[resume_agent, skill_agent, hr_agent, tech_agent],
            tasks=[resume_task, skills_task, hr_task, tech_task],
            process=Process.sequential,
            verbose=True,
        )
        crew.kickoff()

        def out(task):
            return task.output.raw if task.output else ""

        return {
            "resume": out(resume_task),
            "skills": out(skills_task),
            "hr_questions": out(hr_task),
            "questions": out(tech_task),
        }
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        msg = f"Pipeline error: {exc!r}"
        return {"resume": msg, "skills": msg, "hr_questions": msg, "questions": msg}


def run_match(resume: str, job_description: str, selected_skills: list[str] | None = None) -> str:
    """Compare a resume against a job description."""
    try:
        skill_hint = _skill_hint(selected_skills)
        agent = create_resume_match_agent()  # tool-free for reliability
        task = match_resume_task(agent, resume, job_description, skill_hint)
        return _run_single(agent, task)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return f"Match analysis error: {exc!r}"


def run_evaluation(question: str, answer: str, selected_skills: list[str] | None = None) -> str:
    """Evaluate a candidate's answer to an interview question."""
    try:
        skill_hint = _skill_hint(selected_skills)
        agent = create_answer_evaluator_agent()  # tool-free for reliability
        task = evaluate_answer_task(agent, question, answer, skill_hint)
        return _run_single(agent, task)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return f"Evaluation error: {exc!r}"


def run_research(topic: str, selected_skills: list[str] | None = None) -> str:
    """Run a research briefing via the research agent (web search + deep research).

    Falls back to the deterministic deep-research workflow if the agent fails or
    returns nothing — so the feature always produces a useful result.
    """
    try:
        skill_hint = _skill_hint(selected_skills)
        tools = [WebSearchTool(), DeepResearchTool()]
        tools.extend(load_mcp_tools())
        agent = create_research_agent(tools=tools)
        task = research_topic_task(agent, topic, skill_hint)
        result = _run_single(agent, task)
        if result:
            return result
        logger.info("Research agent returned empty output; using deterministic fallback.")
        return deep_research(topic)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Research agent failed (%r); using deterministic fallback.", exc)
        try:
            return deep_research(topic)
        except Exception as exc2:  # noqa: BLE001
            return f"Research error: {exc2!r}"
