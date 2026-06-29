"""CrewAI task factories.

Design note: small local models (e.g. llama3.2:3B) are unreliable at agentic
tool-calling. We therefore inject the resume context and user-defined skill
guidance directly into task descriptions as text, so the core pipeline does not
depend on the model correctly invoking tools. Genuine tool use (web search,
deep research, MCP) is reserved for the dedicated research agent.
"""
from __future__ import annotations

from crewai import Task


def _augment(description: str, skill_hint: str = "", research: str = "") -> str:
    parts = [description]
    if research:
        parts.append(f"\nRELEVANT RESEARCH (use to inform your answer):\n{research}")
    if skill_hint:
        parts.append(f"\n{skill_hint}")
    return "\n".join(parts)


def analyze_resume_task(agent, role: str, resume_context: str, skill_hint: str = "", research: str = "") -> Task:
    return Task(
        description=_augment(
            f"Analyze the following resume for a '{role}' position.\n\n"
            f"RESUME:\n{resume_context}\n\n"
            "Provide: 1) Key skills identified, 2) Strengths, 3) Weaknesses or gaps.",
            skill_hint,
            research,
        ),
        expected_output="A structured analysis with Skills, Strengths, and Weaknesses sections.",
        agent=agent,
    )


def extract_skills_task(agent, role: str, resume_context: str, context=None, skill_hint: str = "") -> Task:
    return Task(
        description=_augment(
            f"Extract and categorize all technical skills relevant to the '{role}' role "
            "from the resume below, grouped by category (Programming Languages, Frameworks, "
            f"Databases, Cloud, Tools).\n\nRESUME:\n{resume_context}",
            skill_hint,
        ),
        expected_output="A categorized list of technical skills extracted from the resume.",
        agent=agent,
        context=context or [],
    )


def generate_hr_questions_task(agent, role: str, resume_context: str, context=None, skill_hint: str = "", research: str = "") -> Task:
    return Task(
        description=_augment(
            f"Generate 5 behavioral/HR interview questions for a '{role}' candidate, "
            "tailored to their experience level based on the resume below.\n\n"
            f"RESUME:\n{resume_context}",
            skill_hint,
            research,
        ),
        expected_output="A numbered list of 5 HR/behavioral interview questions.",
        agent=agent,
        context=context or [],
    )


def generate_technical_questions_task(agent, role: str, resume_context: str, context=None, skill_hint: str = "", research: str = "") -> Task:
    return Task(
        description=_augment(
            f"Generate 5 technical interview questions for a '{role}' candidate that are "
            "specific to technologies in the resume below, test depth (not surface "
            f"familiarity), and match the role level.\n\nRESUME:\n{resume_context}",
            skill_hint,
            research,
        ),
        expected_output="A numbered list of 5 technical interview questions.",
        agent=agent,
        context=context or [],
    )


def match_resume_task(agent, resume: str, job_description: str, skill_hint: str = "") -> Task:
    return Task(
        description=_augment(
            "Compare the resume against the job description and provide a match analysis.\n\n"
            f"Resume:\n{resume}\n\nJob Description:\n{job_description}\n\n"
            "Provide: 1) Match percentage, 2) Missing skills, 3) Suggestions for improvement.",
            skill_hint,
        ),
        expected_output="A structured analysis with Match %, Missing Skills, and Suggestions.",
        agent=agent,
    )


def evaluate_answer_task(agent, question: str, answer: str, skill_hint: str = "") -> Task:
    return Task(
        description=_augment(
            "Evaluate the candidate's answer to the interview question.\n\n"
            f"Question:\n{question}\n\nCandidate Answer:\n{answer}\n\n"
            "Provide: 1) Score out of 10, 2) Strengths, 3) Areas for improvement.",
            skill_hint,
        ),
        expected_output="A structured evaluation with Score (out of 10), Strengths, and Improvements.",
        agent=agent,
    )


def research_topic_task(agent, topic: str, skill_hint: str = "") -> Task:
    return Task(
        description=_augment(
            f"Research the following topic for interview preparation: '{topic}'.\n"
            "Use the Web Search and Deep Research tools to gather current information. "
            "Produce a briefing with an overview, key points, likely interview questions, "
            "and sources (URLs).",
            skill_hint,
        ),
        expected_output="A structured research briefing with sections and source URLs.",
        agent=agent,
    )
