"""Centralised, validated application configuration (pydantic-settings)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ----- LLM -----
    # Provider selection: "auto" (HF if key present & reachable, else Ollama),
    # "huggingface", or "ollama".
    llm_provider: str = Field(default="auto", alias="LLM_PROVIDER")
    llm_model: str = Field(default="llama3.2", alias="LLM_MODEL")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    llm_temperature: float = Field(default=0.3, alias="LLM_TEMPERATURE")
    llm_num_parallel: int = Field(default=3, alias="LLM_NUM_PARALLEL")
    llm_request_timeout: int = Field(default=180, alias="LLM_REQUEST_TIMEOUT")

    # ----- HuggingFace Inference API (optional, used when a key is present) -----
    # Accepts either HF_API_KEY or HUGGINGFACE_API_KEY.
    hf_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("HF_API_KEY", "HUGGINGFACE_API_KEY"),
    )
    hf_model: str = Field(
        default="Qwen/Qwen2.5-7B-Instruct", alias="HF_MODEL"
    )
    hf_timeout: int = Field(default=120, alias="HF_TIMEOUT")
    hf_max_new_tokens: int = Field(default=1024, alias="HF_MAX_NEW_TOKENS")

    # ----- Speech (STT/TTS) -----
    # Whisper model: tiny(.en) | base(.en) | small(.en) | medium(.en) | large-v3.
    # small.en is a large accuracy jump over base for English, still fast on CPU.
    whisper_model: str = Field(default="small.en", alias="WHISPER_MODEL")
    whisper_device: str = Field(default="auto", alias="WHISPER_DEVICE")  # auto|cpu|cuda
    whisper_compute_type: str = Field(default="auto", alias="WHISPER_COMPUTE_TYPE")
    # edge-tts neural voice (see `edge-tts --list-voices`).
    tts_voice: str = Field(default="en-US-AriaNeural", alias="TTS_VOICE")

    # ----- Research -----
    web_search_max_results: int = Field(default=5, alias="WEB_SEARCH_MAX_RESULTS")
    deep_research_max_queries: int = Field(default=4, alias="DEEP_RESEARCH_MAX_QUERIES")

    # ----- MCP -----
    mcp_config_path: str | None = Field(default=None, alias="MCP_CONFIG_PATH")

    # ----- Storage -----
    data_dir: str = Field(default="data", alias="DATA_DIR")
    skills_dir: str = Field(default="data/skills", alias="SKILLS_DIR")

    def _resolve(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    @property
    def data_path(self) -> Path:
        p = self._resolve(self.data_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def skills_path(self) -> Path:
        p = self._resolve(self.skills_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def users_path(self) -> Path:
        p = self.data_path / "users"
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()
