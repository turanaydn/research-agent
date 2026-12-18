"""Anthropic implementation of ``LLMProvider``."""

from __future__ import annotations

from typing import Any

import anthropic

from research_agent.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolSpec, Usage
from research_agent.retry import retry_async


def to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Translate neutral messages into Anthropic's block-based format."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "user":
            out.append({"role": "user", "content": m.text})
        elif m.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if m.text:
                blocks.append({"type": "text", "text": m.text})
            blocks.extend(
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                for c in m.tool_calls
            )
            out.append({"role": "assistant", "content": blocks})
        else:
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": m.tool_call_id,
                "content": m.text,
                "is_error": m.is_error,
            }
            # All results for one assistant turn must live in a single user message.
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    return out


class AnthropicProvider(LLMProvider):
    """Claude models through the official ``anthropic`` SDK."""

    name = "anthropic"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        # The SDK has its own retries; we disable them so retry behaviour lives in one place.
        self._client: Any = client or anthropic.AsyncAnthropic(api_key=api_key, max_retries=0)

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
            "max_tokens": max_tokens,
            "system": system,
            "messages": to_anthropic_messages(messages),
        }
        if tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]

        async def _call() -> Any:
            return await self._client.messages.create(**kwargs)

        resp = await retry_async(
            _call,
            attempts=self._max_retries,
            base_delay=self._retry_base_delay,
            retry_on=(
                anthropic.APIConnectionError,
                anthropic.RateLimitError,
                anthropic.InternalServerError,
            ),
        )

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
        usage = Usage(resp.usage.input_tokens, resp.usage.output_tokens)
        return LLMResponse("".join(text_parts), calls, usage, str(resp.stop_reason))
