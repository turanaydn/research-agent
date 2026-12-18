"""OpenAI implementation of ``LLMProvider`` (also works with OpenAI-compatible endpoints)."""

from __future__ import annotations

import json
from typing import Any

import openai

from research_agent.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolSpec, Usage
from research_agent.retry import retry_async


def to_openai_messages(system: str, messages: list[Message]) -> list[dict[str, Any]]:
    """Translate neutral messages into the Chat Completions format."""
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for m in messages:
        if m.role == "user":
            out.append({"role": "user", "content": m.text})
        elif m.role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": m.text or None}
            if m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in m.tool_calls
                ]
            out.append(msg)
        else:
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.text})
    return out


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


class OpenAIProvider(LLMProvider):
    """GPT models through the official ``openai`` SDK."""

    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str | None = None,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._client: Any = client or openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, max_retries=0
        )

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(system, messages),
            "max_completion_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]

        async def _call() -> Any:
            return await self._client.chat.completions.create(**kwargs)

        resp = await retry_async(
            _call,
            attempts=self._max_retries,
            base_delay=self._retry_base_delay,
            retry_on=(openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError),
        )

        choice = resp.choices[0]
        calls = [
            ToolCall(
                id=c.id, name=c.function.name, arguments=_parse_arguments(c.function.arguments)
            )
            for c in (choice.message.tool_calls or [])
        ]
        usage = Usage(
            getattr(resp.usage, "prompt_tokens", 0) or 0,
            getattr(resp.usage, "completion_tokens", 0) or 0,
        )
        return LLMResponse(choice.message.content or "", calls, usage, str(choice.finish_reason))
