"""High-level application service — the single API used by the UI and CLI.

Wraps the LangGraph graphs and LCEL chains behind simple functions, handling
skill-hint injection, resume retrieval, and error fallbacks in one place.
"""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor

from .chains import (
    build_code_evaluation_chain,
    build_coding_questions_chain,
    build_evaluation_chain,
    build_match_chain,
    build_mock_coding_chain,
    build_mock_questions_batch_chain,
    build_overall_feedback_chain,
    build_resume_questions_chain,
)
from .config import get_settings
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
from .tools.question_bank import retrieve_seed_questions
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


def _clean_question(line: str) -> str:
    """Strip list markers / numbering / markdown emphasis from a question line."""
    line = line.strip()
    line = re.sub(r"^\s*[-*]\s*", "", line)
    line = re.sub(r"^\s*\d+[\.\)]\s*", "", line)
    line = line.strip().strip("*").strip()
    return line


def _parse_numbered_questions(text: str) -> list[str]:
    """Extract questions from LLM output (numbered/bulleted list)."""
    questions = []
    for raw in text.strip().split("\n"):
        line = _clean_question(raw)
        if line.startswith("#"):
            continue
        if len(line) > 10 and ("?" in line or len(line) > 20):
            questions.append(line)
    return questions


def _parse_phased_output(text: str, labels: list[str]) -> dict[str, list[str]]:
    """Parse a phase-tagged batch response into ``{label: [questions]}``.

    Recognises headers like ``## Technical`` / ``Technical:`` / ``[Technical]``
    case-insensitively and collects the questions listed under each.
    """
    result: dict[str, list[str]] = {label: [] for label in labels}
    label_by_lower = {label.lower(): label for label in labels}
    current: str | None = None

    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        # Detect a header: strip markdown/brackets/punctuation and match a label.
        header = re.sub(r"[#>\[\]*:_\-]", " ", stripped).strip().lower()
        matched = None
        for low, original in label_by_lower.items():
            if header == low or header.startswith(low + " ") or header == low + " phase":
                matched = original
                break
        if matched:
            current = matched
            continue
        if current is None:
            continue
        q = _clean_question(stripped)
        if len(q) > 10 and ("?" in q or len(q) > 20):
            result[current].append(q)
    return result


def _generate_resume_based_questions(
    role: str, resume: str, phase: str, count: int,
    exclude: set[str], selected_skills: list[str] | None = None,
) -> list[str]:
    """Per-phase fallback generator (no web search — kept off the hot path)."""
    context = _resume_context(resume)
    seeds = retrieve_seed_questions(phase, role, context, limit=3, exclude=exclude)
    seeds_text = "\n".join(f"- {s}" for s in seeds) if seeds else "(none)"
    exclude_text = "\n".join(f"- {q}" for q in list(exclude)[:12]) if exclude else "(none)"
    try:
        raw = build_resume_questions_chain().invoke({
            "count": count, "phase": phase, "role": role, "resume": context,
            "skills_extracted": _extract_skills_from_resume(resume),
            "seeds": seeds_text, "exclude": exclude_text, "web_seeds": "(none)",
            "skills": _skill_hint(selected_skills),
        })
        parsed = _parse_numbered_questions(raw)
        if parsed:
            return parsed[:count]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Per-phase generation failed for %s: %s", phase, exc)
    return retrieve_seed_questions(phase, role, context, limit=count, exclude=exclude)


def _generate_coding_problems_for_mock(
    coding_count: int, difficulty: str, selected_skills: list[str] | None,
) -> list[dict]:
    """Generate coding problems for the mock flow (runs in its own thread)."""
    try:
        raw = build_mock_coding_chain().invoke({
            "count": coding_count, "difficulty": difficulty,
            "skills": _skill_hint(selected_skills),
        })
        problems = parse_problems(raw)
        out = []
        for p in problems[:coding_count]:
            out.append({
                "phase": "Coding",
                "question": f"**{p.title}**\n\n{p.statement}",
                "type": "coding", "title": p.title, "statement": p.statement,
            })
        if out:
            return out
    except Exception as exc:  # noqa: BLE001
        logger.warning("Mock coding generation failed: %s", exc)
    return [{
        "phase": "Coding",
        "question": "Write a Python function to find the missing number in a list of integers from 1 to N.",
        "type": "coding", "title": "Find Missing Number",
        "statement": "Given a list of N-1 integers in the range [1, N], find the missing number.",
    }]


def _generate_interview_questions_batch(
    role: str, resume: str, phases: list[tuple[str, str, int]],
    exclude: set[str], selected_skills: list[str] | None,
) -> dict[str, list[str]]:
    """Generate all interview phases in ONE LLM call (runs in its own thread)."""
    if not phases:
        return {}
    plan = "\n".join(f"- {label}: {count} questions" for label, _, count in phases)
    format_hint = "\n".join(f"## {label}\n1. ...\n" for label, _, _ in phases)
    exclude_text = "\n".join(f"- {q}" for q in list(exclude)[:15]) if exclude else "(none)"
    try:
        raw = build_mock_questions_batch_chain().invoke({
            "role": role,
            "resume": _resume_context(resume),
            "skills_extracted": _extract_skills_from_resume(resume),
            "plan": plan,
            "exclude": exclude_text,
            "format_hint": format_hint,
            "skills": _skill_hint(selected_skills),
        })
        return _parse_phased_output(raw, [label for label, _, _ in phases])
    except Exception as exc:  # noqa: BLE001
        logger.warning("Batch question generation failed: %s", exc)
        return {}


def generate_mock_questions(
    role: str, resume: str, selected_skills: list[str] | None = None,
    level: str = "Medium", username: str | None = None,
    interview_type: str = "all",
) -> list[dict]:
    """Build a phased list of unique mock-interview questions from the user's resume.

    Fast path: one batch LLM call for all interview phases, run concurrently with
    the coding-problem call. Falls back to the question bank to guarantee counts.
    """
    previously_asked = load_asked_questions(username) if username else set()
    phases = _phase_distribution(level, interview_type)

    cfg = DIFFICULTY_LEVELS.get(level, DIFFICULTY_LEVELS["Medium"])
    include_coding = interview_type in ("all", "technical", "coding")
    coding_count = cfg["total"] if interview_type == "coding" else cfg["coding"]

    # Run the (single) interview-questions call and the coding call in parallel.
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_interview = pool.submit(
            _generate_interview_questions_batch,
            role, resume, phases, set(previously_asked), selected_skills,
        ) if phases else None
        fut_coding = pool.submit(
            _generate_coding_problems_for_mock,
            coding_count, cfg["difficulty"], selected_skills,
        ) if include_coding else None

        phased = fut_interview.result() if fut_interview else {}
        coding_items = fut_coding.result() if fut_coding else []

    # Assemble interview questions, backfilling from the bank to hit each count.
    all_new_questions: list[str] = []
    questions: list[dict] = []
    seen_lower = set(previously_asked)
    context = _resume_context(resume)

    for label, phase, count in phases:
        picked: list[str] = []
        for q in phased.get(label, []):
            ql = q.strip().lower()
            if ql in seen_lower:
                continue
            picked.append(q)
            seen_lower.add(ql)
            if len(picked) >= count:
                break
        # Backfill from the curated bank if the model under-produced.
        if len(picked) < count:
            for q in retrieve_seed_questions(phase, role, context, limit=count * 2, exclude=seen_lower):
                ql = q.strip().lower()
                if ql in seen_lower:
                    continue
                picked.append(q)
                seen_lower.add(ql)
                if len(picked) >= count:
                    break
        for q in picked[:count]:
            questions.append({"phase": label, "question": q, "type": "interview"})
            all_new_questions.append(q)

    # Append coding questions.
    for item in coding_items[:coding_count]:
        questions.append(item)
        all_new_questions.append(item.get("title", ""))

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


def _safe_batch(chain, inputs: list[dict], max_concurrency: int) -> list[str]:
    """Run chain.batch with concurrency; fall back to sequential on failure."""
    if not inputs:
        return []
    try:
        outs = chain.batch(inputs, config={"max_concurrency": max_concurrency})
        return [(o or "").strip() for o in outs]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Batch eval failed (%s); running sequentially.", exc)
        results = []
        for inp in inputs:
            try:
                results.append((chain.invoke(inp) or "").strip())
            except Exception as e:  # noqa: BLE001
                results.append(f"Evaluation error: {e!r}")
        return results


def evaluate_mock_batch(
    transcript: list[dict], selected_skills: list[str] | None = None,
    topic: str = "", username: str | None = None,
) -> list[dict]:
    """Evaluate ALL collected answers at once (concurrently) at interview end.

    Each ``transcript`` item is a dict with ``phase``, ``question``, ``answer``,
    ``type`` ("interview"/"coding"); coding items may carry ``code``/``problem``.
    Returns the same list with a ``feedback`` (and ``run`` for coding) key added.
    """
    skills = _skill_hint(selected_skills)
    max_conc = max(2, get_settings().llm_num_parallel)

    interview_idx: list[int] = []
    interview_inputs: list[dict] = []
    coding_idx: list[int] = []
    coding_inputs: list[dict] = []

    for i, item in enumerate(transcript):
        if item.get("type") == "coding":
            code = item.get("code") or item.get("answer") or ""
            run_md = run_python(code).as_markdown() if code.strip() else "_No code submitted._"
            item["run"] = run_md
            problem = item.get("problem") or item.get("question", "")
            coding_inputs.append({
                "problem": problem, "language": "Python", "code": code,
                "run_output": f"EXECUTION RESULT:\n{run_md}\n", "skills": skills,
            })
            coding_idx.append(i)
        else:
            interview_inputs.append({
                "question": item.get("question", ""),
                "answer": item.get("answer", ""),
                "skills": skills,
            })
            interview_idx.append(i)

    feedback: dict[int, str] = {}
    for idx, out in zip(interview_idx, _safe_batch(build_evaluation_chain(), interview_inputs, max_conc)):
        feedback[idx] = out
    for idx, out in zip(coding_idx, _safe_batch(build_code_evaluation_chain(), coding_inputs, max_conc)):
        feedback[idx] = out

    for i, item in enumerate(transcript):
        fb = feedback.get(i, "_(not evaluated)_")
        item["feedback"] = fb
        score = extract_score(fb)
        kind = "coding" if item.get("type") == "coding" else "mock_answer"
        _record(username, kind, topic=topic, score=score, summary=item.get("question", "")[:80])

    return transcript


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
