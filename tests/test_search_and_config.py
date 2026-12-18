from __future__ import annotations

import httpx
import pytest
from helpers import make_settings

from research_agent.config import ConfigError, Settings
from research_agent.llm.base import ToolCall
from research_agent.tools.search import (
    DDGSearch,
    SearchResult,
    TavilySearch,
    create_search_backend,
    format_results,
    make_search_tool,
)


def test_format_results() -> None:
    text = format_results([SearchResult("Title", "https://a.test", "line one\n  line two")])
    assert "1. Title" in text and "https://a.test" in text and "line one line two" in text
    assert "No results" in format_results([])


async def test_ddg_search_maps_fields_and_skips_entries_without_url() -> None:
    def fake_text(query: str, max_results: int) -> list[dict[str, str]]:
        return [
            {"title": "A", "href": "https://a.test", "body": "about a"},
            {"title": "no url", "body": "skipped"},
        ]

    backend = DDGSearch(text_fn=fake_text, retry_base_delay=0.0)
    results = await backend.search("q", 5)
    assert results == [SearchResult("A", "https://a.test", "about a")]


async def test_ddg_search_retries_transient_errors() -> None:
    calls = {"n": 0}

    def flaky(query: str, max_results: int) -> list[dict[str, str]]:
        calls["n"] += 1
        if calls["n"] < 2:
            raise RuntimeError("rate limited")
        return [{"title": "A", "href": "https://a.test", "body": ""}]

    results = await DDGSearch(text_fn=flaky, max_retries=3, retry_base_delay=0.0).search("q", 3)
    assert calls["n"] == 2 and len(results) == 1


async def test_tavily_search_sends_key_and_parses_results() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(
            200, json={"results": [{"title": "T", "url": "https://t.test", "content": "c"}]}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = TavilySearch(api_key="secret", client=client, retry_base_delay=0.0)
    assert await backend.search("q", 3) == [SearchResult("T", "https://t.test", "c")]
    assert seen["auth"] == "Bearer secret"


async def test_search_tool_turns_backend_failure_into_tool_error() -> None:
    class Broken:
        async def search(self, query: str, max_results: int) -> list[SearchResult]:
            raise RuntimeError("network down")

    from research_agent.tools.registry import ToolRegistry

    registry = ToolRegistry()
    registry.register(make_search_tool(Broken(), 5))
    result = await registry.execute(ToolCall("1", "web_search", {"query": "x"}))
    assert result.is_error and "network down" in result.text


def test_search_backend_selection(tmp_path) -> None:
    assert isinstance(create_search_backend(make_settings(tmp_path)), DDGSearch)
    tavily = make_settings(tmp_path, search_provider="tavily", tavily_api_key="k")
    assert isinstance(create_search_backend(tavily), TavilySearch)


# --- configuration ----------------------------------------------------------------------------
def test_validate_requires_key_and_model(tmp_path) -> None:
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        make_settings(tmp_path, openai_api_key=None).validate_for_run()
    with pytest.raises(ConfigError, match="OPENAI_MODEL"):
        make_settings(tmp_path, openai_model="").validate_for_run()


def test_tavily_requires_its_key(tmp_path) -> None:
    with pytest.raises(ConfigError, match="TAVILY_API_KEY"):
        make_settings(tmp_path, search_provider="tavily", tavily_api_key=None).validate_for_run()


def test_model_name_follows_provider(tmp_path) -> None:
    settings = make_settings(tmp_path, anthropic_model="claude-x")
    assert settings.model_name == "test-model"
    assert settings.model_copy(update={"llm_provider": "anthropic"}).model_name == "claude-x"


def test_secrets_are_not_leaked_in_repr(tmp_path) -> None:
    assert "test-key" not in repr(make_settings(tmp_path))


def test_defaults_have_no_hardcoded_models() -> None:
    assert Settings.model_fields["anthropic_model"].default == ""
    assert Settings.model_fields["openai_model"].default == ""
