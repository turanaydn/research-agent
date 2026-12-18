"""LLM provider abstraction and factory."""

from __future__ import annotations

from research_agent.config import ConfigError, Settings
from research_agent.llm.base import (
    LLMProvider,
    LLMResponse,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)

__all__ = [
    "LLMProvider",
    "LLMResponse",
    "Message",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "create_provider",
]


def create_provider(settings: Settings) -> LLMProvider:
    """Build the provider selected by ``settings.llm_provider``."""
    settings.validate_for_run()
    if settings.llm_provider == "anthropic":
        from research_agent.llm.anthropic import AnthropicProvider

        assert settings.anthropic_api_key is not None
        return AnthropicProvider(
            api_key=settings.anthropic_api_key.get_secret_value(),
            model=settings.anthropic_model,
            max_retries=settings.max_retries,
            retry_base_delay=settings.retry_base_delay,
        )
    if settings.llm_provider == "openai":
        from research_agent.llm.openai import OpenAIProvider

        assert settings.openai_api_key is not None
        return OpenAIProvider(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            max_retries=settings.max_retries,
            retry_base_delay=settings.retry_base_delay,
        )
    raise ConfigError(f"Unknown LLM provider: {settings.llm_provider}")
