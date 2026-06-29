"""LLM factory — defaults to a local Ollama ``llama3.2`` model.

Uses CrewAI's provider-agnostic :class:`crewai.LLM` (backed by LiteLLM) so the
same code path works for Ollama (local), OpenAI, Gemini, Anthropic, etc., by
changing ``LLM_MODEL`` in the environment.
"""
from __future__ import annotations

import logging

import requests
from crewai import LLM

from .config import get_settings

logger = logging.getLogger(__name__)

# Cloud providers derive their endpoint internally and must NOT receive a
# base_url override (doing so produces malformed URLs).
_CLOUD_PROVIDERS = ("gemini/", "google/", "anthropic/", "cohere/", "mistral/")


def get_llm() -> LLM:
    """Build a configured :class:`crewai.LLM` from application settings."""
    settings = get_settings()
    model = settings.llm_model

    kwargs: dict = {"model": model, "temperature": settings.llm_temperature}

    if settings.llm_api_key and settings.llm_api_key.strip():
        kwargs["api_key"] = settings.llm_api_key.strip()

    model_lower = model.lower()
    is_cloud = any(model_lower.startswith(p) for p in _CLOUD_PROVIDERS)
    if settings.llm_base_url and not is_cloud:
        kwargs["base_url"] = settings.llm_base_url

    logger.info("Creating LLM for model=%s", model)
    return LLM(**kwargs)


def check_ollama_health() -> tuple[bool, str]:
    """Check whether the local Ollama server is reachable and the model present.

    Returns a ``(ok, message)`` tuple suitable for surfacing in the UI.
    """
    settings = get_settings()
    if not settings.is_local_llm:
        return True, f"Using cloud/remote model: {settings.llm_model}"

    base = (settings.llm_base_url or "http://localhost:11434").rstrip("/")
    # Model name after the "ollama/" prefix, e.g. "llama3.2".
    wanted = settings.llm_model.split("/", 1)[-1]
    try:
        resp = requests.get(f"{base}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
    except Exception as exc:  # noqa: BLE001 - surface any connectivity issue
        return False, (
            f"Cannot reach Ollama at {base}. Start it with `ollama serve`. ({exc})"
        )

    # Ollama tags include a version suffix (e.g. "llama3.2:latest").
    if any(name == wanted or name.split(":")[0] == wanted for name in models):
        return True, f"Ollama is running with model '{wanted}'."
    return False, (
        f"Ollama is running but model '{wanted}' is missing. "
        f"Pull it with `ollama pull {wanted}`. Available: {', '.join(models) or 'none'}"
    )
