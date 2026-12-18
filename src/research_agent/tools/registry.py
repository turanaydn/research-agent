"""Tool registry: maps tool names to async handlers and executes model tool calls safely."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from research_agent.llm.base import ToolCall, ToolSpec

ToolHandler = Callable[[dict[str, Any]], Awaitable[str]]

_JSON_TYPES: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


class ToolError(Exception):
    """An *expected* tool failure. Its message is shown to the model so it can adapt."""


@dataclass(frozen=True)
class Tool:
    """A tool the model may call: its JSON-Schema description plus the async implementation."""

    spec: ToolSpec
    handler: ToolHandler


@dataclass(frozen=True)
class ToolResult:
    """What a tool call produced. ``is_error`` is forwarded to the model."""

    text: str
    is_error: bool = False


def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> str | None:
    """Minimal JSON-Schema check (required keys + primitive types). Returns an error or None."""
    properties: dict[str, Any] = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in arguments:
            return f"Missing required argument '{key}'."
    for key, value in arguments.items():
        expected = properties.get(key, {}).get("type")
        python_type = _JSON_TYPES.get(expected) if isinstance(expected, str) else None
        if python_type is None:
            continue
        if isinstance(value, bool) and expected != "boolean":
            return f"Argument '{key}' must be of type {expected}."
        if not isinstance(value, python_type):
            return f"Argument '{key}' must be of type {expected}."
    return None


class ToolRegistry:
    """Holds the available tools and turns ``ToolCall`` objects into ``ToolResult`` objects."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.spec.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.spec.name}")
        self._tools[tool.spec.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[ToolSpec]:
        """Specs to hand to the LLM provider."""
        return [t.spec for t in self._tools.values()]

    async def execute(self, call: ToolCall) -> ToolResult:
        """Run one tool call. Never raises: every failure becomes an error ``ToolResult``."""
        tool = self._tools.get(call.name)
        if tool is None:
            known = ", ".join(self._tools) or "none"
            return ToolResult(f"Unknown tool '{call.name}'. Available tools: {known}.", True)
        problem = validate_arguments(tool.spec.parameters, call.arguments)
        if problem is not None:
            return ToolResult(f"Invalid arguments for {call.name}: {problem}", True)
        try:
            return ToolResult(await tool.handler(call.arguments))
        except ToolError as exc:
            return ToolResult(str(exc), True)
        except Exception as exc:
            return ToolResult(f"{call.name} failed: {type(exc).__name__}: {exc}", True)
