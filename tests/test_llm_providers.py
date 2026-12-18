from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import openai
import pytest
from helpers import make_settings

from research_agent.config import ConfigError
from research_agent.llm import create_provider
from research_agent.llm.anthropic import AnthropicProvider, to_anthropic_messages
from research_agent.llm.base import Message, ToolCall, ToolSpec
from research_agent.llm.openai import OpenAIProvider, to_openai_messages

REQUEST = httpx.Request("POST", "https://example.invalid")
TOOL = ToolSpec("web_search", "search", {"type": "object", "properties": {}})
HISTORY = [
    Message.user("question"),
    Message.assistant(
        "thinking",
        [ToolCall("a", "web_search", {"query": "x"}), ToolCall("b", "web_search", {"query": "y"})],
    ),
    Message.tool_result("a", "result a"),
    Message.tool_result("b", "boom", is_error=True),
]


def test_anthropic_groups_tool_results_into_one_user_message() -> None:
    out = to_anthropic_messages(HISTORY)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert [b["type"] for b in out[1]["content"]] == ["text", "tool_use", "tool_use"]
    results = out[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]
    assert [r["is_error"] for r in results] == [False, True]


def test_openai_translates_tool_calls_and_results() -> None:
    out = to_openai_messages("sys", HISTORY)
    assert out[0] == {"role": "system", "content": "sys"}
    assistant = out[2]
    assert assistant["tool_calls"][0]["function"]["name"] == "web_search"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"query": "x"}
    assert [m["role"] for m in out[3:]] == ["tool", "tool"]
    assert out[3]["tool_call_id"] == "a"


async def test_anthropic_provider_parses_response_and_retries() -> None:
    attempts = {"n": 0}

    async def create(**kwargs: Any) -> Any:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise anthropic.APIConnectionError(request=REQUEST)
        assert kwargs["tools"][0]["input_schema"] == TOOL.parameters
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="hello"),
                SimpleNamespace(type="tool_use", id="t1", name="web_search", input={"query": "q"}),
            ],
            usage=SimpleNamespace(input_tokens=11, output_tokens=7),
            stop_reason="tool_use",
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    provider = AnthropicProvider(api_key="k", model="m", retry_base_delay=0.0, client=client)
    result = await provider.complete(system="s", messages=[Message.user("hi")], tools=[TOOL])

    assert attempts["n"] == 2
    assert result.text == "hello"
    assert result.tool_calls == [ToolCall("t1", "web_search", {"query": "q"})]
    assert (result.usage.input_tokens, result.usage.output_tokens) == (11, 7)


async def test_openai_provider_parses_response_and_bad_arguments() -> None:
    async def create(**kwargs: Any) -> Any:
        assert kwargs["model"] == "m"
        message = SimpleNamespace(
            content=None,
            tool_calls=[
                SimpleNamespace(
                    id="1", function=SimpleNamespace(name="web_search", arguments='{"query": "q"}')
                ),
                SimpleNamespace(
                    id="2", function=SimpleNamespace(name="web_search", arguments="{not json")
                ),
            ],
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = OpenAIProvider(api_key="k", model="m", client=client)
    result = await provider.complete(system="s", messages=[Message.user("hi")], tools=[TOOL])

    assert result.text == ""
    assert [c.arguments for c in result.tool_calls] == [{"query": "q"}, {}]
    assert result.usage.input_tokens == 5


async def test_openai_provider_gives_up_after_max_retries() -> None:
    calls = {"n": 0}

    async def create(**kwargs: Any) -> Any:
        calls["n"] += 1
        raise openai.APIConnectionError(request=REQUEST)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = OpenAIProvider(
        api_key="k", model="m", max_retries=3, retry_base_delay=0.0, client=client
    )
    with pytest.raises(openai.APIConnectionError):
        await provider.complete(system="s", messages=[Message.user("hi")])
    assert calls["n"] == 3


def test_factory_builds_selected_provider(tmp_path) -> None:
    provider = create_provider(make_settings(tmp_path, llm_provider="openai"))
    assert provider.name == "openai" and provider.model == "test-model"


def test_factory_requires_configuration(tmp_path) -> None:
    with pytest.raises(ConfigError):
        create_provider(
            make_settings(
                tmp_path, llm_provider="anthropic", anthropic_api_key=None, anthropic_model=""
            )
        )
