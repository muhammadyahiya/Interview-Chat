"""High-level application service — the single API used by the UI and CLI.

Wraps the LangGraph graphs and LCEL chains behind simple functions, handling
skill-hint injection, resume retrieval, and error fallbacks in one place.
"""
from __future__ import annotations

import logging
import re

from .chains import (
    build_code_evaluation_chain,
    build_coding_questions_chain,
    build_evaluation_chain,
    build_match_chain,
    build_mock_coding_chain,
    build_overall_feedback_chain,
    build_resume_questions_chain,
)
from .graph import run_interview_graph, run_research_graph
from .memory import (
    extract_score,
    get_history_store,
    load_asked_questions,
    load_resume,
    save_asked_questions,
    save_resume,
)
from .skills import get_skill_registry
from .tools.coding import CodingProblem, parse_problems, run_python
from .tools.question_bank import retrieve_seed_questions, search_web_questions
from .tools.rag import ResumeRetriever
from .tools.web_search import web_search

logger = logging.getLogger(__name__)

DIFFICULTY_LEVELS = {
    "Low": {"total": 10, "coding": 2, "difficulty": "easy"},
    "Medium": {"total": 15, "coding": 3, "difficulty": "medium"},
    "High": {"total": 20, "coding": 4, "difficulty": "hard"},
}

INTERVIEW_TYPES = {
    "Full Interview": "all",
    "HR / Behavioural": "hr",
    "Technical": "technical",
    "Coding Only": "coding",
}


def _record(username: str | None, kind: str, topic: str = "", score: float | None = None, summary: str = "", detail: dict | None = None) -> None:
    if not username:
        return
    try:
        get_history_store(username).add_event(kind, topic, score, summary, detail)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to record history event: %s", exc)


def _skill_hint(selected_skills: list[str] | None) -> str:
    try:
        return get_skill_registry().combined_instructions(selected_skills)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load skills: %s", exc)
        return ""


def _resume_context(resume: str) -> str:
    retriever = ResumeRetriever(resume)
    return retriever.full_text(max_chars=3500)


def _extract_skills_from_resume(resume: str) -> str:
    """Extract key skills and technologies from resume text for question targeting."""
    retriever = ResumeRetriever(resume)
    chunks = retriever.chunks
    skills_text = []
    skill_keywords = {
        "python", "java", "javascript", "typescript", "react", "node", "django",
        "flask", "fastapi", "sql", "nosql", "mongodb", "postgres", "mysql",
        "docker", "kubernetes", "aws", "azure", "gcp", "terraform", "ci/cd",
        "jenkins", "github", "git", "linux", "redis", "kafka", "rabbitmq",
        "graphql", "rest", "api", "ml", "ai", "llm", "langchain", "pytorch",
        "tensorflow", "pandas", "numpy", "spark", "airflow", "agile", "scrum",
    }
    for chunk in chunks[:8]:
        words = set(re.findall(r"[a-z0-9+#./]+", chunk.lower()))
        matches = words & skill_keywords
        if matches:
            skills_text.append(chunk[:300])
    return "\n".join(skills_text) if skills_text else resume[:1000]


# --------------------------------------------------------------------------- #
# Resume persistence
# --------------------------------------------------------------------------- #
def persist_resume(username: str, resume_text: str) -> None:
    save_resume(username, resume_text)


def get_saved_resume(username: str) -> str:
    return load_resume(username)


# --------------------------------------------------------------------------- #
# Core flows
# --------------------------------------------------------------------------- #
def run_interview(
    role: str, resume: str, selected_skills: list[str] | None = None, username: str | None = None
) -> dict:
    result = run_interview_graph(role, _resume_context(resume), _skill_hint(selected_skills))
    _record(username, "interview", topic=role, summary=f"Generated prep for '{role}'")
    return result


def run_match(
    resume: str, job_description: str, selected_skills: list[str] | None = None, username: str | None = None
) -> str:
    try:
        chain = build_match_chain()
        out = chain.invoke(
            {"resume": _resume_context(resume), "jd": job_description, "skills": _skill_hint(selected_skills)}
        ).strip()
        _record(username, "match", score=extract_score(out), summary="Resume↔JD match")
        return out
    except Exception as exc:  # noqa: BLE001
        logger.exception("match failed")
        return f"Match analysis error: {exc!r}"


def run_evaluation(
    question: str, answer: str, selected_skills: list[str] | None = None,
    topic: str = "", username: str | None = None,
) -> str:
    try:
        chain = build_evaluation_chain()
        out = chain.invoke(
            {"question": question, "answer": answer, "skills": _skill_hint(selected_skills)}
        ).strip()
        _record(username, "mock_answer", topic=topic, score=extract_score(out),
                summary=question[:80])
        return out
    except Exception as exc:  # noqa: BLE001
        logger.exception("evaluation failed")
        return f"Evaluation error: {exc!r}"


def run_research(topic: str, username: str | None = None) -> str:
    try:
        out = run_research_graph(topic)
        _record(username, "research", topic=topic, summary=f"Researched '{topic}'")
        return out
    except Exception as exc:  # noqa: BLE001
        logger.exception("research failed")
        return f"Research error: {exc!r}"


# --------------------------------------------------------------------------- #
# Learning path — web search for resources when score < 7/10
# --------------------------------------------------------------------------- #
def search_learning_resources(topic: str, weak_areas: list[str], limit: int = 3) -> list[dict]:
    resources: list[dict] = []
    for area in weak_areas[:5]:
        query = f"{area} {topic} tutorial guide learn"
        results = web_search(query, max_results=limit)
        for r in results:
            resources.append({
                "area": area,
                "title": r.title,
                "url": r.url,
                "snippet": r.snippet,
            })
    return resources


def get_learning_path(topic: str, transcript: list[dict]) -> list[dict]:
    weak_areas: list[str] = []
    for item in transcript:
        score = extract_score(item.get("feedback", ""))
        if score is not None and score < 7.0:
            q = item.get("question", "")
            phase = item.get("phase", "")
            weak_areas.append(f"{phase} {q[:80]}")
    if not weak_areas:
        return []
    return search_learning_resources(topic, weak_areas, limit=2)


# --------------------------------------------------------------------------- #
# Coding interview (standalone tab)
# --------------------------------------------------------------------------- #
def generate_coding_problems(
    topic: str, language: str, count: int = 2, selected_skills: list[str] | None = None
) -> list[CodingProblem]:
    try:
        raw = build_coding_questions_chain().invoke(
            {"topic": topic, "language": language, "count": count, "skills": _skill_hint(selected_skills)}
        )
        problems = parse_problems(raw)
        return problems[:count] if problems else [CodingProblem("Coding Problem", raw.strip())]
    except Exception as exc:  # noqa: BLE001
        logger.exception("coding question generation failed")
        return [CodingProblem("Generation error", f"{exc!r}")]


def evaluate_code(
    problem: str, language: str, code: str,
    selected_skills: list[str] | None = None, topic: str = "", username: str | None = None,
) -> dict:
    run_md = "_No execution performed._"
    run_note = ""
    if language.lower() == "python":
        result = run_python(code)
        run_md = result.as_markdown()
        run_note = f"EXECUTION RESULT:\n{run_md}\n"
    try:
        evaluation = build_code_evaluation_chain().invoke(
            {
                "problem": problem, "language": language, "code": code,
                "run_output": run_note, "skills": _skill_hint(selected_skills),
            }
        ).strip()
    except Exception as exc:  # noqa: BLE001
        logger.exception("code evaluation failed")
        evaluation = f"Code evaluation error: {exc!r}"
    score = extract_score(evaluation)
    _record(username, "coding", topic=topic or language, score=score, summary=problem[:80])
    return {"run": run_md, "evaluation": evaluation, "score": score}


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #
def dashboard_metrics(username: str) -> dict:
    return get_history_store(username).metrics()


def recent_activity(username: str, limit: int = 20) -> list[dict]:
    return list(reversed(get_history_store(username).events(limit=limit)))


# --------------------------------------------------------------------------- #
# Phased mock interview with unique questions from resume + web
# --------------------------------------------------------------------------- #
def _phase_distribution(level: str, interview_type: str = "all") -> list[tuple[str, str, int]]:
    """Return (label, phase_key, count) per phase for a difficulty and type."""
    cfg = DIFFICULTY_LEVELS.get(level, DIFFICULTY_LEVELS["Medium"])
    total = cfg["total"]
    coding = cfg["coding"]

    if interview_type == "hr":
        # HR/Behavioural only — no technical or coding
        return [
            ("Introduction", "introduction", max(2, total // 4)),
            ("Behavioural", "behavioral", total - max(2, total // 4) - 1),
            ("Closing", "closing", 1),
        ]
    elif interview_type == "technical":
        # Technical only — no HR/behavioural
        return [
            ("Introduction", "introduction", 1),
            ("Technical", "technical", total - coding - 2),
            ("Closing", "closing", 1),
        ]
    elif interview_type == "coding":
        # Coding only — override coding count to fill the total
        return []

    # Full interview
    if level == "Low":
        return [
            ("Introduction", "introduction", 2),
            ("Technical", "technical", 3),
            ("Behavioural", "behavioral", 2),
            ("Closing", "closing", 1),
        ]
    elif level == "High":
        return [
            ("Introduction", "introduction", 3),
            ("Technical", "technical", 7),
            ("Behavioural", "behavioral", 4),
            ("Closing", "closing", 2),
        ]
    else:
        return [
            ("Introduction", "introduction", 2),
            ("Technical", "technical", 5),
            ("Behavioural", "behavioral", 3),
            ("Closing", "closing", 2),
        ]


def _parse_numbered_questions(text: str) -> list[str]:
    """Extract questions from LLM output (numbered list)."""
    questions = []
    for line in text.strip().split("\n"):
        line = re.sub(r"^\s*\d+[\.\)]\s*", "", line).strip()
        if len(line) > 10 and ("?" in line or len(line) > 20):
            questions.append(line)
    return questions


def _generate_resume_based_questions(
    role: str, resume: str, phase: str, count: int,
    exclude: set[str], selected_skills: list[str] | None = None,
) -> list[str]:
    """Generate unique questions using resume RAG + web seeds + LLM."""
    context = _resume_context(resume)
    skills_extracted = _extract_skills_from_resume(resume)

    # Get seed questions from the bank (excluding already-asked)
    seeds = retrieve_seed_questions(phase, role, context, limit=3, exclude=exclude)
    seeds_text = "\n".join(f"- {s}" for s in seeds) if seeds else "(none)"

    # Search web for fresh question ideas
    try:
        web_seeds = search_web_questions(role, phase, limit=3)
        web_text = "\n".join(f"- {q}" for q in web_seeds) if web_seeds else "(none)"
    except Exception:  # noqa: BLE001
        web_text = "(web search unavailable)"

    exclude_text = "\n".join(f"- {q}" for q in list(exclude)[:20]) if exclude else "(none)"

    try:
        chain = build_resume_questions_chain()
        raw = chain.invoke({
            "count": count,
            "phase": phase,
            "role": role,
            "resume": context,
            "skills_extracted": skills_extracted,
            "seeds": seeds_text,
            "exclude": exclude_text,
            "web_seeds": web_text,
            "skills": _skill_hint(selected_skills),
        })
        parsed = _parse_numbered_questions(raw)
        if parsed:
            return parsed[:count]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Resume-based question generation failed for %s: %s", phase, exc)

    # Fallback to bank questions (still excluding already-asked)
    return retrieve_seed_questions(phase, role, context, limit=count, exclude=exclude)


def generate_mock_questions(
    role: str, resume: str, selected_skills: list[str] | None = None,
    level: str = "Medium", username: str | None = None,
    interview_type: str = "all",
) -> list[dict]:
    """Build a phased list of unique mock-interview questions from the user's resume."""
    previously_asked = load_asked_questions(username) if username else set()
    all_new_questions: list[str] = []
    questions: list[dict] = []

    phases = _phase_distribution(level, interview_type)
    for label, phase, count in phases:
        exclude = previously_asked | {q.strip().lower() for q in all_new_questions}
        generated = _generate_resume_based_questions(
            role, resume, phase, count, exclude, selected_skills
        )
        for q in generated:
            questions.append({"phase": label, "question": q, "type": "interview"})
            all_new_questions.append(q)

    # Coding questions — included for "all", "technical", and "coding" types
    cfg = DIFFICULTY_LEVELS.get(level, DIFFICULTY_LEVELS["Medium"])
    include_coding = interview_type in ("all", "technical", "coding")
    if include_coding:
        if interview_type == "coding":
            coding_count = cfg["total"]
        else:
            coding_count = cfg["coding"]
        difficulty = cfg["difficulty"]
        try:
            raw = build_mock_coding_chain().invoke({
                "count": coding_count,
                "difficulty": difficulty,
                "skills": _skill_hint(selected_skills),
            })
            problems = parse_problems(raw)
            for p in problems[:coding_count]:
                questions.append({
                    "phase": "Coding",
                    "question": f"**{p.title}**\n\n{p.statement}",
                    "type": "coding",
                    "title": p.title,
                    "statement": p.statement,
                })
                all_new_questions.append(p.title)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Mock coding generation failed: %s", exc)
            questions.append({
                "phase": "Coding",
                "question": "Write a Python function to find the missing number in a list of integers from 1 to N.",
                "type": "coding",
                "title": "Find Missing Number",
                "statement": "Given a list of N-1 integers in the range [1, N], find the missing number.",
            })

    if username and all_new_questions:
        save_asked_questions(username, all_new_questions)

    return questions


def evaluate_mock_answer(
    question: str, answer: str, selected_skills: list[str] | None = None,
    topic: str = "", username: str | None = None,
) -> str:
    return run_evaluation(question, answer, selected_skills, topic=topic, username=username)


def evaluate_mock_code(
    problem: str, code: str, selected_skills: list[str] | None = None,
    topic: str = "", username: str | None = None,
) -> dict:
    return evaluate_code(problem, "Python", code, selected_skills, topic=topic, username=username)


def overall_mock_feedback(
    role: str, transcript: list[dict], selected_skills: list[str] | None = None,
    username: str | None = None,
) -> str:
    try:
        lines = []
        for i, item in enumerate(transcript, 1):
            lines.append(
                f"{i}. [{item.get('phase', '')}] Q: {item.get('question', '')}\n"
                f"   A: {item.get('answer', '')}\n"
                f"   Notes: {item.get('feedback', '')}"
            )
        chain = build_overall_feedback_chain()
        out = chain.invoke(
            {"role": role, "transcript": "\n".join(lines), "skills": _skill_hint(selected_skills)}
        ).strip()
        scores = [extract_score(t.get("feedback", "")) for t in transcript]
        scores = [s for s in scores if s is not None]
        session_score = round(sum(scores) / len(scores), 1) if scores else extract_score(out)
        _record(
            username, "mock", topic=role, score=session_score,
            summary=f"Mock interview ({len(transcript)} questions)",
        )
        return out
    except Exception as exc:  # noqa: BLE001
        logger.exception("overall feedback failed")
        return f"Overall feedback error: {exc!r}"
