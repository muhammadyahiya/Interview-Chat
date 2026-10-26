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
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
HF_BASE = "https://router.huggingface.co/v1"


def get_llm() -> LLM:
    """Build a configured :class:`crewai.LLM`.

    Defaults to OpenRouter. ``huggingface/<repo>`` models use the Hugging Face
    OpenAI-compatible router; ``ollama/...`` and other providers still work.
    """
    s = get_settings()
    model = s.llm_model.strip()
    low = model.lower()
    generic_key = (s.llm_api_key or "").strip() or None
    kwargs: dict = {"temperature": s.llm_temperature}

    if low.startswith("openrouter/"):
        kwargs.update(
            model=model,
            api_key=(s.openrouter_api_key or "").strip() or generic_key,
            base_url=s.llm_base_url or OPENROUTER_BASE,
            extra_headers={"HTTP-Referer": s.app_url, "X-Title": s.app_title},
        )
    elif low.startswith(("huggingface/", "hf/")):
        repo = model.split("/", 1)[1]
        kwargs.update(
            model=f"openai/{repo}",
            api_key=(s.hf_token or "").strip() or generic_key,
            base_url=s.llm_base_url or HF_BASE,
        )
    else:
        kwargs["model"] = model
        if generic_key:
            kwargs["api_key"] = generic_key
        if s.llm_base_url and not low.startswith(_CLOUD_PROVIDERS):
            kwargs["base_url"] = s.llm_base_url

    logger.info("Creating LLM for model=%s", model)
    return LLM(**kwargs)


def check_ollama_health() -> tuple[bool, str]:
    """Check whether the local Ollama server is reachable and the model present.

    Returns a ``(ok, message)`` tuple suitable for surfacing in the UI.
    """
    settings = get_settings()
    if not settings.is_local_llm:
        low = settings.llm_model.lower()
        if low.startswith("openrouter/"):
            key = settings.openrouter_api_key or settings.llm_api_key
            name = "OPENROUTER_API_KEY"
        elif low.startswith(("huggingface/", "hf/")):
            key = settings.hf_token or settings.llm_api_key
            name = "HF_TOKEN"
        else:
            return True, f"Using cloud/remote model: {settings.llm_model}"
        if not (key or "").strip():
            return False, f"Set {name} in .env to use {settings.llm_model}."
        return True, f"Using {settings.llm_model}"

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
