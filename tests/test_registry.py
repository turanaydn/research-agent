from __future__ import annotations

from typing import Any

import pytest

from research_agent.llm.base import ToolCall, ToolSpec
from research_agent.tools.registry import Tool, ToolError, ToolRegistry, validate_arguments

SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}, "n": {"type": "integer"}},
    "required": ["text"],
}


def make_tool(name: str = "echo", handler: Any = None) -> Tool:
    async def default(args: dict[str, Any]) -> str:
        return f"echo:{args['text']}"

    return Tool(ToolSpec(name, "echoes text", SCHEMA), handler or default)


async def test_execute_registered_tool() -> None:
    registry = ToolRegistry()
    registry.register(make_tool())
    result = await registry.execute(ToolCall("1", "echo", {"text": "hi"}))
    assert result.text == "echo:hi"
    assert not result.is_error


async def test_unknown_tool_is_error_not_exception() -> None:
    registry = ToolRegistry()
    registry.register(make_tool())
    result = await registry.execute(ToolCall("1", "nope", {}))
    assert result.is_error
    assert "echo" in result.text  # lists the available tools


async def test_invalid_arguments_rejected() -> None:
    registry = ToolRegistry()
    registry.register(make_tool())
    missing = await registry.execute(ToolCall("1", "echo", {}))
    wrong_type = await registry.execute(ToolCall("2", "echo", {"text": 5}))
    assert missing.is_error and "text" in missing.text
    assert wrong_type.is_error


async def test_tool_error_message_reaches_model() -> None:
    async def failing(args: dict[str, Any]) -> str:
        raise ToolError("page not found")

    registry = ToolRegistry()
    registry.register(make_tool(handler=failing))
    result = await registry.execute(ToolCall("1", "echo", {"text": "x"}))
    assert result.is_error
    assert result.text == "page not found"


async def test_unexpected_exception_is_contained() -> None:
    async def crashing(args: dict[str, Any]) -> str:
        raise RuntimeError("boom")

    registry = ToolRegistry()
    registry.register(make_tool(handler=crashing))
    result = await registry.execute(ToolCall("1", "echo", {"text": "x"}))
    assert result.is_error
    assert "RuntimeError" in result.text and "boom" in result.text


def test_duplicate_registration_fails() -> None:
    registry = ToolRegistry()
    registry.register(make_tool())
    with pytest.raises(ValueError):
        registry.register(make_tool())


def test_specs_and_names() -> None:
    registry = ToolRegistry()
    registry.register(make_tool("a"))
    registry.register(make_tool("b"))
    assert registry.names() == ["a", "b"]
    assert [s.name for s in registry.specs()] == ["a", "b"]


def test_validate_arguments_bool_is_not_integer() -> None:
    assert validate_arguments(SCHEMA, {"text": "x", "n": True}) is not None
    assert validate_arguments(SCHEMA, {"text": "x", "n": 3}) is None
