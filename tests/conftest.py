"""Shared fixtures. Isolates storage and avoids any live LLM/network."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_storage(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SKILLS_DIR", str(tmp_path / "data" / "skills"))
    monkeypatch.setenv("LLM_MODEL", "llama3.2")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")

    from interview_chatbot_lg import config

    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


class FakeChain:
    """A stand-in runnable that records inputs and returns a canned string."""

    def __init__(self, response="canned response"):
        self.response = response
        self.calls = []

    def invoke(self, inputs, *args, **kwargs):
        self.calls.append(inputs)
        return self.response

    def batch(self, inputs, *args, **kwargs):
        self.calls.extend(inputs)
        return [self.response for _ in inputs]


SAMPLE_RESUME = """
John Doe — Senior Python Developer
6 years with Python, FastAPI, Django; microservices on AWS with PostgreSQL and Redis.
Led a team of 4; built CI/CD with Docker and Kubernetes. Skills: pytest, REST APIs.
"""
