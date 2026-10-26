"""Shared pytest fixtures. Routes all storage to a temp dir per test session."""
from __future__ import annotations

import importlib
import os

import pytest


@pytest.fixture(autouse=True)
def _isolated_storage(tmp_path, monkeypatch):
    """Point DATA_DIR / SKILLS_DIR at a temp dir and reset cached settings."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SKILLS_DIR", str(tmp_path / "data" / "skills"))
    monkeypatch.setenv("LLM_MODEL", "ollama/llama3.2")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434")

    from interview_chatbot import config

    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


SAMPLE_RESUME = """
John Doe
Senior Python Developer

EXPERIENCE
- 6 years building scalable backend services with Python, FastAPI and Django.
- Designed microservices on AWS (ECS, Lambda, S3) with PostgreSQL and Redis.
- Led a team of 4 engineers; mentored juniors and ran code reviews.

SKILLS
Python, FastAPI, Django, PostgreSQL, Redis, Docker, Kubernetes, AWS, CI/CD.

EDUCATION
B.Sc. Computer Science.
"""
