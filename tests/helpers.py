"""Test doubles shared across the test-suite. No network, no API keys."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from research_agent.config import Settings
from research_agent.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolSpec, Usage
from research_agent.tools.search import SearchResult


class FakeLLM(LLMProvider):
    """Returns scripted responses in order; repeats the last one when the script runs out."""

    name = "fake"
    model = "fake-model"

    def __init__(self, script: list[LLMResponse]) -> None:
        self._script = script
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        self.calls.append(
            {"system": system, "messages": list(messages), "tools": tools, "max_tokens": max_tokens}
        )
        index = min(len(self.calls) - 1, len(self._script) - 1)
        return self._script[index]


class FakeSearch:
    """Search backend returning a fixed result list."""

    def __init__(self, results: list[SearchResult] | None = None) -> None:
        self.results = results or []
        self.queries: list[str] = []

    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        self.queries.append(query)
        return self.results[:max_results]


def resp(
    text: str = "", calls: list[ToolCall] | None = None, stop: str = "end_turn"
) -> LLMResponse:
    return LLMResponse(text, calls or [], Usage(100, 20), stop)


def call(call_id: str, name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def plan_json(*questions: str) -> str:
    return json.dumps({"sub_questions": list(questions)})


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    """Settings that ignore any real ``.env`` and write traces under ``tmp_path``."""
    values: dict[str, Any] = {
        "llm_provider": "openai",
        "openai_api_key": "test-key",
        "openai_model": "test-model",
        "runs_dir": tmp_path / "runs",
        "max_retries": 2,
        "retry_base_delay": 0.0,
        "max_steps": 6,
        "max_sources": 5,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


HTML_PAGE = """<html><head><title>{title}</title></head><body>
<nav>menu menu menu</nav>
<article><h1>{title}</h1>
<p>{body}</p>
<p>Solar panels convert sunlight into electricity using photovoltaic cells made of silicon,
and recent laboratory cells have reached record efficiencies under controlled conditions.</p>
<p>Researchers continue to improve materials and manufacturing methods every year.</p>
</article><footer>copyright</footer></body></html>"""


def html_page(title: str, body: str = "Detailed article text about the subject.") -> str:
    return HTML_PAGE.format(title=title, body=body)
