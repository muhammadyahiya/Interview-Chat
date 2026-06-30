"""LLM & embeddings factories with a HuggingFace → Ollama fallback.

Provider selection (``LLM_PROVIDER``):
  * ``auto`` (default) — use HuggingFace Inference API when ``HF_API_KEY`` is set
    and reachable, otherwise fall back to local Ollama.
  * ``huggingface`` — force HuggingFace (falls back to Ollama if the key is missing).
  * ``ollama`` — force local Ollama.

The provider decision is resolved once and cached. If a HuggingFace call fails at
runtime, we permanently fall back to Ollama for the rest of the process so the app
keeps working.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import requests
from langchain_ollama import ChatOllama, OllamaEmbeddings

from .config import get_settings

logger = logging.getLogger(__name__)

# Resolved provider: "huggingface" | "ollama" | None (unresolved)
_PROVIDER: str | None = None


def _resolve_provider() -> str:
    """Decide which backend to use, once, and cache it."""
    global _PROVIDER
    if _PROVIDER is not None:
        return _PROVIDER
    s = get_settings()
    provider = (s.llm_provider or "auto").lower()
    if provider == "ollama":
        _PROVIDER = "ollama"
    elif provider == "huggingface":
        if not s.hf_api_key:
            logger.warning("LLM_PROVIDER=huggingface but HF_API_KEY is empty; using Ollama.")
            _PROVIDER = "ollama"
        else:
            _PROVIDER = "huggingface"
    else:  # auto
        _PROVIDER = "huggingface" if s.hf_api_key else "ollama"
    logger.info("LLM provider resolved to '%s'.", _PROVIDER)
    return _PROVIDER


def _force_ollama() -> None:
    global _PROVIDER
    _PROVIDER = "ollama"
    # Reset the health cache so the UI reflects the new provider.
    check_llm_health.cache_clear()


@lru_cache(maxsize=16)
def _hf_chat_cached(temperature: float):
    """Build (and cache) a ChatHuggingFace for a given temperature.

    Caching avoids re-fetching the tokenizer/chat-template on every call.
    Raises on failure so the caller can fall back to Ollama.
    """
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

    s = get_settings()
    # HF text-generation requires temperature strictly > 0.
    temp = max(0.01, float(temperature))
    endpoint = HuggingFaceEndpoint(
        repo_id=s.hf_model,
        huggingfacehub_api_token=s.hf_api_key,
        task="text-generation",
        max_new_tokens=s.hf_max_new_tokens,
        temperature=temp,
        timeout=s.hf_timeout,
        do_sample=True,
    )
    return ChatHuggingFace(llm=endpoint)


def get_chat_llm(temperature: float | None = None, **overrides):
    """Return a configured chat model for the active provider.

    Falls back to Ollama if HuggingFace construction fails.
    """
    settings = get_settings()
    temp = settings.llm_temperature if temperature is None else temperature

    if _resolve_provider() == "huggingface":
        try:
            return _hf_chat_cached(round(float(temp), 3))
        except Exception as exc:  # noqa: BLE001 - any HF failure → Ollama
            logger.warning("HuggingFace LLM unavailable (%s); falling back to Ollama.", exc)
            _force_ollama()

    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=temp,
        **overrides,
    )


def get_embeddings() -> OllamaEmbeddings:
    """Return an OllamaEmbeddings instance (embeddings stay local for speed)."""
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


def _check_hf_health() -> tuple[bool, str]:
    s = get_settings()
    try:
        from huggingface_hub import HfApi

        info = HfApi().whoami(token=s.hf_api_key)
        user = info.get("name", "user") if isinstance(info, dict) else "user"
        return True, f"HuggingFace Inference API ready · model '{s.hf_model}' (auth: {user})."
    except Exception as exc:  # noqa: BLE001
        return False, (
            f"HuggingFace key invalid/unreachable ({exc}). "
            f"Will fall back to Ollama on first call."
        )


@lru_cache(maxsize=1)
def check_llm_health() -> tuple[bool, str]:
    """Provider-aware health check for the active backend (cached)."""
    if _resolve_provider() == "huggingface":
        ok, msg = _check_hf_health()
        if ok:
            return True, msg
        # HF configured but unhealthy — report Ollama as the effective backend.
        o_ok, o_msg = check_ollama_health()
        return o_ok, f"{msg}  →  {o_msg}"
    return check_ollama_health()
