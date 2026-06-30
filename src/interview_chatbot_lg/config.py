"""Centralised, validated application configuration (pydantic-settings)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ----- LLM -----
    llm_model: str = Field(default="llama3.2", alias="LLM_MODEL")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    llm_temperature: float = Field(default=0.3, alias="LLM_TEMPERATURE")
    llm_num_parallel: int = Field(default=3, alias="LLM_NUM_PARALLEL")
    llm_request_timeout: int = Field(default=180, alias="LLM_REQUEST_TIMEOUT")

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
