"""CrewAI agent factories.

Each factory returns a configured :class:`crewai.Agent`. Tools are injected by
the coordinator so the same agent definitions work with or without resume RAG,
web search, MCP, and skill tools.
"""
from __future__ import annotations

from crewai import Agent

from ..llm import get_llm


def _agent(role: str, goal: str, backstory: str, tools=None, allow_delegation=False) -> Agent:
    return Agent(
        role=role,
        goal=goal,
        backstory=backstory,
        tools=tools or [],
        llm=get_llm(),
        allow_delegation=allow_delegation,
        verbose=True,
        max_iter=8,
    )


def create_resume_analyst_agent(tools=None) -> Agent:
    return _agent(
        role="Resume Analyst",
        goal="Analyze candidate resumes to identify skills, strengths, and weaknesses",
        backstory=(
            "You are an experienced HR professional and career coach with expertise "
            "in analyzing resumes across industries. You quickly surface key strengths, "
            "weaknesses, and areas for improvement."
        ),
        tools=tools,
    )


def create_skill_extractor_agent(tools=None) -> Agent:
    return _agent(
        role="Skill Extractor",
        goal="Extract and categorize all technical skills from candidate resumes",
        backstory=(
            "You are a technical recruiter with deep knowledge of programming languages, "
            "frameworks, tools, and technologies. You identify both explicit and implicit "
            "technical competencies."
        ),
        tools=tools,
    )


def create_hr_interviewer_agent(tools=None) -> Agent:
    return _agent(
        role="HR Interviewer",
        goal="Generate insightful behavioral and HR interview questions tailored to the candidate",
        backstory=(
            "You are a senior HR interviewer who crafts questions revealing soft skills, "
            "cultural fit, problem-solving approach, and work ethic."
        ),
        tools=tools,
    )


def create_technical_interviewer_agent(tools=None) -> Agent:
    return _agent(
        role="Technical Interviewer",
        goal="Generate challenging technical interview questions specific to the role and skills",
        backstory=(
            "You are a senior engineer and technical interviewer. You design questions that "
            "assess depth of knowledge, problem-solving ability, and practical experience."
        ),
        tools=tools,
    )


def create_resume_match_agent(tools=None) -> Agent:
    return _agent(
        role="Resume Match Analyst",
        goal="Compare resumes against job descriptions and provide match analysis",
        backstory=(
            "You are a recruitment specialist who matches candidate profiles to job "
            "requirements, identifying alignment, gaps, and actionable improvements."
        ),
        tools=tools,
    )


def create_answer_evaluator_agent(tools=None) -> Agent:
    return _agent(
        role="Answer Evaluator",
        goal="Evaluate candidate answers objectively with scores and constructive feedback",
        backstory=(
            "You are an experienced interviewer and educator. You evaluate answers fairly, "
            "identifying strengths and giving specific, actionable feedback."
        ),
        tools=tools,
    )


def create_research_agent(tools=None) -> Agent:
    return _agent(
        role="Interview Research Specialist",
        goal="Research roles, companies, and technical topics to prepare the candidate",
        backstory=(
            "You are a meticulous research analyst. You use web search and deep research "
            "tools to gather current, relevant information and synthesise it into clear, "
            "actionable interview-prep briefings with sources."
        ),
        tools=tools,
    )
