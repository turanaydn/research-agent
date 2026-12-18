"""Agent tools and the registry that exposes them to the model."""

from __future__ import annotations

from research_agent.config import Settings
from research_agent.tools.fetch import PageFetcher, make_fetch_tool
from research_agent.tools.notes import make_notes_tool
from research_agent.tools.registry import Tool, ToolError, ToolRegistry, ToolResult
from research_agent.tools.search import SearchBackend, make_search_tool
from research_agent.tools.state import ResearchState, Source

__all__ = [
    "PageFetcher",
    "ResearchState",
    "SearchBackend",
    "Source",
    "Tool",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "build_registry",
]


def build_registry(
    *,
    state: ResearchState,
    search: SearchBackend,
    fetcher: PageFetcher,
    settings: Settings,
) -> ToolRegistry:
    """Create a registry with the three research tools bound to this run's state."""
    registry = ToolRegistry()
    registry.register(make_search_tool(search, settings.search_max_results))
    registry.register(make_fetch_tool(fetcher, state))
    registry.register(make_notes_tool(state))
    return registry
