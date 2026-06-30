"""LLM & embeddings factories for a local Ollama model, plus a health check."""
from __future__ import annotations

import logging

import requests
from langchain_ollama import ChatOllama, OllamaEmbeddings

from .config import get_settings

logger = logging.getLogger(__name__)


def get_chat_llm(temperature: float | None = None, **overrides) -> ChatOllama:
    """Return a configured :class:`ChatOllama` with sensible retry behaviour.

    The model is wrapped with ``.with_retry`` at call sites that need it; we keep
    the base object here so it can be reused and bound with tools when required.
    """
    settings = get_settings()
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature if temperature is None else temperature,
        **overrides,
    )


def get_embeddings() -> OllamaEmbeddings:
    """Return an OllamaEmbeddings instance backed by the configured model."""
    settings = get_settings()
    return OllamaEmbeddings(model=settings.llm_model, base_url=settings.ollama_base_url)


def check_ollama_health() -> tuple[bool, str]:
    """Check that Ollama is reachable and the configured model is available."""
    settings = get_settings()
    base = settings.ollama_base_url.rstrip("/")
    wanted = settings.llm_model
    try:
        resp = requests.get(f"{base}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
    except Exception as exc:  # noqa: BLE001
        return False, f"Cannot reach Ollama at {base}. Run `ollama serve`. ({exc})"

    if any(name == wanted or name.split(":")[0] == wanted for name in models):
        return True, f"Ollama is running with model '{wanted}'."
    return False, (
        f"Ollama is running but model '{wanted}' is missing. "
        f"Pull it with `ollama pull {wanted}`. Available: {', '.join(models) or 'none'}"
    )
