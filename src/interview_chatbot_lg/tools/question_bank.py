"""Interview question bank — curated offline bank + web-sourced seeds.

Two sources of questions:
1. Built-in curated bank (offline, instant) — expanded to 50+ questions
2. Web search for role-specific questions — fetched on demand

Retrieved questions are passed to the LLM as exemplars so generated
questions stay realistic, on-topic, and never repeat.
"""
from __future__ import annotations

import logging
import re
from collections import Counter

logger = logging.getLogger(__name__)

_BANK: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "introduction": [
        ("Walk me through your background and what drew you to this role.", ()),
        ("What are you looking for in your next position?", ()),
        ("Which of your past projects are you most proud of, and why?", ()),
        ("How would your current team describe your working style?", ()),
        ("What motivates you as a professional and keeps you learning?", ()),
        ("Tell me about a recent achievement that shaped your career direction.", ()),
    ],
    "technical": [
        ("How do you design a REST API for scale and backwards compatibility?", ("api", "backend", "rest", "fastapi", "django", "flask")),
        ("Explain how you would diagnose and fix a slow database query.", ("sql", "database", "postgres", "mysql", "performance")),
        ("How do you decide between synchronous and asynchronous processing?", ("python", "async", "concurrency", "backend")),
        ("Describe your approach to testing and what coverage you aim for.", ("test", "pytest", "ci", "quality")),
        ("How would you containerise and deploy a service to production?", ("docker", "kubernetes", "devops", "aws", "cloud", "ci/cd")),
        ("Explain a data pipeline you built and the trade-offs you made.", ("data", "etl", "pipeline", "spark", "airflow")),
        ("How do you train, evaluate and monitor a machine-learning model in production?", ("ml", "machine", "learning", "model", "tensorflow", "pytorch", "nlp")),
        ("Walk me through designing a scalable system for high traffic.", ("system", "design", "scale", "architecture", "microservices")),
        ("How do you secure an application against common vulnerabilities?", ("security", "auth", "oauth", "encryption")),
        ("What front-end performance optimisations have you applied?", ("react", "frontend", "javascript", "typescript", "ui")),
        ("Explain how you would build a CI/CD pipeline from scratch for a new project.", ("ci/cd", "devops", "jenkins", "github", "actions")),
        ("How do you handle database migrations in a live production system?", ("database", "migration", "sql", "alembic", "schema")),
        ("Describe the difference between horizontal and vertical scaling and when to use each.", ("system", "design", "scale", "cloud")),
        ("How would you implement caching to improve application performance?", ("cache", "redis", "performance", "backend")),
        ("Explain your experience with message queues and event-driven architectures.", ("kafka", "rabbitmq", "queue", "events", "async")),
        ("How do you approach debugging a production incident?", ("debug", "monitoring", "observability", "logs")),
        ("Describe how you would design an authentication and authorization system.", ("auth", "oauth", "jwt", "security", "rbac")),
        ("What is your experience with infrastructure as code?", ("terraform", "ansible", "cloud", "devops", "iac")),
        ("How do you handle API versioning and backward compatibility?", ("api", "versioning", "rest", "graphql")),
        ("Explain how you would build a real-time data processing system.", ("streaming", "kafka", "spark", "realtime", "data")),
        ("Describe your experience with LLM integration and prompt engineering.", ("llm", "ai", "langchain", "openai", "prompt", "gpt", "claude")),
        ("How would you design a RAG pipeline for document question-answering?", ("rag", "vector", "embedding", "ai", "llm", "langchain")),
        ("Explain the trade-offs between fine-tuning and few-shot prompting.", ("llm", "ai", "fine-tuning", "ml", "training")),
        ("How do you evaluate and monitor AI model performance in production?", ("ai", "ml", "monitoring", "evaluation", "metrics")),
        ("Describe your approach to building agentic AI applications.", ("agent", "ai", "langchain", "langgraph", "tools")),
        ("How would you implement rate limiting and load balancing?", ("backend", "api", "performance", "scale")),
        ("Explain list comprehensions, generators, and when to use each in Python.", ("python", "data", "performance")),
        ("How do you manage Python dependencies and virtual environments?", ("python", "packaging", "pip", "uv", "poetry")),
        ("Describe the decorator pattern in Python and a real use case.", ("python", "design", "patterns")),
        ("Explain Python's GIL and how to work around it for CPU-bound tasks.", ("python", "concurrency", "performance", "threading")),
    ],
    "behavioral": [
        ("Tell me about a time you disagreed with a teammate and how you resolved it.", ()),
        ("Describe a situation where you missed a deadline. What did you learn?", ()),
        ("Give an example of leading a project under pressure.", ("lead", "manager", "senior", "mentor")),
        ("Tell me about a time you had to learn a new technology quickly.", ()),
        ("Describe a difficult technical decision and how you made it.", ("senior", "architect", "design")),
        ("Tell me about a time you received critical feedback and how you handled it.", ()),
        ("Describe a situation where you had to prioritise multiple competing tasks.", ()),
        ("Give an example of how you mentored or helped a junior colleague.", ("senior", "lead", "mentor")),
        ("Tell me about a time you identified a problem before others noticed it.", ()),
        ("Describe how you handled a situation with unclear requirements.", ()),
    ],
    "closing": [
        ("Where do you see yourself growing over the next two years?", ()),
        ("What questions do you have for us about the team or role?", ()),
        ("What would your ideal first 90 days in this role look like?", ()),
        ("Is there anything about your experience we haven't covered that you'd like to share?", ()),
    ],
}

_TOKEN_RE = re.compile(r"[a-z0-9+#./]+")


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1}


def retrieve_seed_questions(
    phase: str, role: str, context: str = "", limit: int = 3,
    exclude: set[str] | None = None,
) -> list[str]:
    """Return seed questions for a phase ranked by overlap with role + context.

    ``exclude`` is a set of lowercased question strings to skip (deduplication).
    """
    entries = _BANK.get(phase.lower(), [])
    if not entries:
        return []
    query_terms = _tokens(f"{role} {context}")
    exclude = exclude or set()

    scored: list[tuple[int, str]] = []
    for question, keywords in entries:
        if question.strip().lower() in exclude:
            continue
        if not keywords:
            score = 1
        else:
            score = sum(1 for kw in keywords if kw in query_terms) * 3
        scored.append((score, question))

    scored.sort(key=lambda x: x[0], reverse=True)
    picked = [q for s, q in scored if s > 0][:limit]
    if not picked:
        picked = [q for _, q in scored[:limit]]
    return picked


def search_web_questions(role: str, phase: str, limit: int = 5) -> list[str]:
    """Search the web for interview questions relevant to the role and phase."""
    from ..tools.web_search import web_search

    query = f"{role} {phase} interview questions examples"
    results = web_search(query, max_results=limit)
    questions: list[str] = []
    for r in results:
        text = r.snippet
        for sent in re.split(r"[?\n]", text):
            sent = sent.strip()
            if len(sent) > 20 and ("?" in sent + "?" or any(w in sent.lower() for w in ("how", "what", "tell", "describe", "explain", "why"))):
                if not sent.endswith("?"):
                    sent += "?"
                questions.append(sent)
    return questions[:limit]
