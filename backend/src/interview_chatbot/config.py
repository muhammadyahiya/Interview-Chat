"""Centralised application configuration.

Settings are loaded from environment variables (and an optional ``.env`` file)
using pydantic-settings, giving us validation and sensible defaults in one place.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = two levels up from this file (src/interview_chatbot/config.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Strongly-typed application settings."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ----- LLM -----
    llm_model: str = Field(default="openrouter/openai/gpt-oss-20b:free", alias="LLM_MODEL")
    llm_base_url: str | None = Field(default=None, alias="LLM_BASE_URL")
    llm_api_key: str | None = Field(default=None, alias="LLM_API_KEY")
    openrouter_api_key: str | None = Field(default=None, alias="OPENROUTER_API_KEY")
    hf_token: str | None = Field(default=None, alias="HF_TOKEN")
    app_url: str = Field(default="http://localhost:8501", alias="APP_URL")
    app_title: str = Field(default="AI Interview Chatbot", alias="APP_TITLE")
    llm_temperature: float = Field(default=0.4, alias="LLM_TEMPERATURE")

    # ----- Web search / research -----
    web_search_max_results: int = Field(default=5, alias="WEB_SEARCH_MAX_RESULTS")
    deep_research_max_queries: int = Field(default=4, alias="DEEP_RESEARCH_MAX_QUERIES")

    # ----- MCP -----
    mcp_config_path: str | None = Field(default=None, alias="MCP_CONFIG_PATH")

    # ----- Storage -----
    data_dir: str = Field(default="data", alias="DATA_DIR")
    skills_dir: str = Field(default="data/skills", alias="SKILLS_DIR")

    @property
    def data_path(self) -> Path:
        p = (PROJECT_ROOT / self.data_dir) if not Path(self.data_dir).is_absolute() else Path(self.data_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def skills_path(self) -> Path:
        p = (PROJECT_ROOT / self.skills_dir) if not Path(self.skills_dir).is_absolute() else Path(self.skills_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def users_path(self) -> Path:
        p = self.data_path / "users"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def is_local_llm(self) -> bool:
        """True when the configured model is a self-hosted/local provider."""
        local_prefixes = ("ollama/", "lmstudio/", "llamacpp/")
        return self.llm_model.lower().startswith(local_prefixes)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
