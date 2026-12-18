"""Web search backends (DuckDuckGo via ``ddgs`` by default, optional Tavily) and the tool."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from research_agent.config import Settings
from research_agent.llm.base import ToolSpec
from research_agent.retry import retry_async
from research_agent.tools.registry import Tool, ToolError

TAVILY_URL = "https://api.tavily.com/search"


@dataclass(frozen=True)
class SearchResult:
    """One search hit."""

    title: str
    url: str
    snippet: str


class SearchBackend(Protocol):
    """Anything that can answer a text query."""

    async def search(self, query: str, max_results: int) -> list[SearchResult]: ...


class DDGSearch:
    """Key-less search using the ``ddgs`` library (blocking, so run in a worker thread)."""

    def __init__(
        self,
        *,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        text_fn: Callable[[str, int], list[dict[str, Any]]] | None = None,
    ) -> None:
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._text_fn = text_fn or self._default_text

    @staticmethod
    def _default_text(query: str, max_results: int) -> list[dict[str, Any]]:
        from ddgs import DDGS

        return list(DDGS().text(query, max_results=max_results))

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        async def _call() -> list[dict[str, Any]]:
            return await asyncio.to_thread(self._text_fn, query, max_results)

        raw = await retry_async(
            _call, attempts=self._max_retries, base_delay=self._retry_base_delay
        )
        return [
            SearchResult(
                title=str(r.get("title", "")),
                url=str(r.get("href") or r.get("url") or ""),
                snippet=str(r.get("body", "")),
            )
            for r in raw
            if r.get("href") or r.get("url")
        ]


class TavilySearch:
    """Search through the Tavily API (requires ``TAVILY_API_KEY``)."""

    def __init__(
        self,
        *,
        api_key: str,
        timeout: float = 20.0,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        async def _call() -> dict[str, Any]:
            resp = await self._client.post(
                TAVILY_URL,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"query": query, "max_results": max_results},
            )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {}

        data = await retry_async(
            _call,
            attempts=self._max_retries,
            base_delay=self._retry_base_delay,
            retry_on=(httpx.TransportError,),
        )
        return [
            SearchResult(
                title=str(r.get("title", "")),
                url=str(r.get("url", "")),
                snippet=str(r.get("content", "")),
            )
            for r in data.get("results", [])
            if r.get("url")
        ]

    async def aclose(self) -> None:
        await self._client.aclose()


def create_search_backend(settings: Settings) -> SearchBackend:
    """Build the backend selected by ``settings.search_provider``."""
    if settings.search_provider == "tavily":
        assert settings.tavily_api_key is not None
        return TavilySearch(
            api_key=settings.tavily_api_key.get_secret_value(),
            timeout=settings.request_timeout,
            max_retries=settings.max_retries,
            retry_base_delay=settings.retry_base_delay,
        )
    return DDGSearch(max_retries=settings.max_retries, retry_base_delay=settings.retry_base_delay)


def format_results(results: list[SearchResult]) -> str:
    """Render hits as compact text for the model."""
    if not results:
        return "No results found. Try a different or broader query."
    lines = []
    for i, r in enumerate(results, start=1):
        snippet = " ".join(r.snippet.split())
        lines.append(f"{i}. {r.title}\n   URL: {r.url}\n   {snippet}")
    return "\n".join(lines)


def make_search_tool(backend: SearchBackend, max_results: int) -> Tool:
    """Create the ``web_search`` tool."""

    async def handler(args: dict[str, Any]) -> str:
        query = str(args["query"]).strip()
        if not query:
            raise ToolError("The query must not be empty.")
        try:
            results = await backend.search(query, max_results)
        except Exception as exc:
            raise ToolError(f"Search failed: {type(exc).__name__}: {exc}") from exc
        return format_results(results)

    spec = ToolSpec(
        name="web_search",
        description=(
            "Search the web. Returns titles, URLs and short snippets. "
            "Use fetch_page afterwards to read a promising result in full."
        ),
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string", "description": "The search query."}},
            "required": ["query"],
        },
    )
    return Tool(spec, handler)
