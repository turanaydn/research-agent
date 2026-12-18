"""Application settings, loaded from environment variables / a ``.env`` file."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


class Settings(BaseSettings):
    """All runtime configuration. Model names are never hard-coded in the code base."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM provider -------------------------------------------------------
    llm_provider: Literal["anthropic", "openai"] = "anthropic"
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = ""
    openai_api_key: SecretStr | None = None
    openai_model: str = ""
    openai_base_url: str | None = None
    max_output_tokens: int = 4096

    # --- Search -------------------------------------------------------------
    search_provider: Literal["ddgs", "tavily"] = "ddgs"
    tavily_api_key: SecretStr | None = None
    search_max_results: int = 5

    # --- Safety limits ------------------------------------------------------
    max_steps: int = 15
    max_sources: int = 8
    request_timeout: float = 20.0
    max_retries: int = 3
    retry_base_delay: float = 1.0
    max_page_tokens: int = 3000

    # --- Observability ------------------------------------------------------
    runs_dir: Path = Path("runs")
    price_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0

    @property
    def model_name(self) -> str:
        """Model configured for the selected LLM provider."""
        return self.anthropic_model if self.llm_provider == "anthropic" else self.openai_model

    def validate_for_run(self) -> None:
        """Fail early, with a helpful message, if the selected providers are not configured."""
        if self.llm_provider == "anthropic":
            if self.anthropic_api_key is None or not self.anthropic_model:
                raise ConfigError("Set ANTHROPIC_API_KEY and ANTHROPIC_MODEL in your .env file.")
        elif self.openai_api_key is None or not self.openai_model:
            raise ConfigError("Set OPENAI_API_KEY and OPENAI_MODEL in your .env file.")
        if self.search_provider == "tavily" and self.tavily_api_key is None:
            raise ConfigError("SEARCH_PROVIDER=tavily requires TAVILY_API_KEY.")
