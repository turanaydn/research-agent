"""The agent loop, written from scratch: plan -> (search / fetch / note)* -> synthesize.

There are three phases, each a plain function of the previous one, so the same pieces can be
re-wired as nodes in a graph framework later:

1. ``plan``       one LLM call (no tools) -> list of sub-questions
2. ``research``   tool-calling loop bounded by ``max_steps`` and ``max_sources``
3. ``synthesize`` one LLM call (no tools) over the collected sources -> Markdown body

Citation numbering and the source list are produced in code (``report.py``), not by the model.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Literal

from research_agent import prompts
from research_agent.config import Settings
from research_agent.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolSpec
from research_agent.report import LABELS, build_report
from research_agent.tools import PageFetcher, ResearchState, SearchBackend, build_registry
from research_agent.tools.registry import ToolRegistry, ToolResult
from research_agent.tools.state import Source
from research_agent.tracing import Tracer

StopReason = Literal["completed", "max_steps"]
_TRUNCATED_STOPS = {"max_tokens", "length"}


@dataclass
class ResearchResult:
    """Everything a run produced."""

    topic: str
    report: str
    sub_questions: list[str]
    sources: list[Source]
    notes: list[str] = field(default_factory=list)
    stop_reason: StopReason = "completed"
    steps: int = 0


def parse_sub_questions(text: str, depth: int, fallback: str) -> list[str]:
    """Extract sub-questions from the planner's reply; tolerant of prose around the JSON."""
    candidates: list[object] = []
    for pattern in (r"\{.*\}", r"\[.*\]"):
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
            found = data.get("sub_questions", []) if isinstance(data, dict) else data
            candidates = found if isinstance(found, list) else []
            break
    questions = [q.strip() for q in candidates if isinstance(q, str) and q.strip()]
    if not questions:  # fall back to numbered / bulleted lines
        for line in text.splitlines():
            cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip()
            if cleaned and cleaned != line.strip():
                questions.append(cleaned)
    return questions[:depth] or [fallback]


class ResearchAgent:
    """Orchestrates one research run. Dependencies are injected, so tests need no network."""

    def __init__(
        self,
        *,
        llm: LLMProvider,
        settings: Settings,
        tracer: Tracer,
        search: SearchBackend,
        fetcher: PageFetcher,
    ) -> None:
        self._llm = llm
        self._settings = settings
        self._tracer = tracer
        self._search = search
        self._fetcher = fetcher

    async def run(
        self,
        topic: str,
        *,
        depth: int = 3,
        max_sources: int | None = None,
        lang: str = "en",
    ) -> ResearchResult:
        """Research ``topic`` and return the finished report (not yet written to disk)."""
        state = ResearchState(max_sources=max_sources or self._settings.max_sources)
        registry = build_registry(
            state=state, search=self._search, fetcher=self._fetcher, settings=self._settings
        )
        self._tracer.start_run(
            topic=topic,
            depth=depth,
            lang=lang,
            provider=self._llm.name,
            model=self._llm.model,
            max_steps=self._settings.max_steps,
            max_sources=state.max_sources,
        )

        sub_questions = await self._plan(topic, depth, lang)
        stop_reason = await self._research(topic, sub_questions, lang, state, registry)
        report = await self._synthesize(topic, sub_questions, lang, state, stop_reason)

        return ResearchResult(
            topic=topic,
            report=report,
            sub_questions=sub_questions,
            sources=state.sources,
            notes=state.notes,
            stop_reason=stop_reason,
            steps=self._tracer.steps,
        )

    # --- phase 1: planning --------------------------------------------------------------------
    async def _plan(self, topic: str, depth: int, lang: str) -> list[str]:
        resp = await self._complete(
            "plan",
            system=prompts.planner_system(lang),
            messages=[Message.user(prompts.planner_user(topic, depth))],
            max_tokens=1024,
        )
        questions = parse_sub_questions(resp.text, depth, fallback=topic)
        self._tracer.event("plan", sub_questions=questions)
        return questions

    # --- phase 2: the tool-calling loop -------------------------------------------------------
    async def _research(
        self,
        topic: str,
        sub_questions: list[str],
        lang: str,
        state: ResearchState,
        registry: ToolRegistry,
    ) -> StopReason:
        system = prompts.research_system(lang, self._settings.max_steps, state.max_sources)
        messages = [Message.user(prompts.research_user(topic, sub_questions))]

        for step in range(1, self._settings.max_steps + 1):
            self._tracer.start_step(step)
            resp = await self._complete(
                "research",
                system=system,
                messages=messages,
                tools=registry.specs(),
                max_tokens=self._settings.max_output_tokens,
            )
            messages.append(Message.assistant(resp.text, resp.tool_calls))
            if not resp.tool_calls:
                return "completed"  # the model decided it has enough evidence

            # Independent tool calls of one turn run concurrently (e.g. parallel page fetches).
            results = await asyncio.gather(*(self._run_tool(registry, c) for c in resp.tool_calls))
            for call, result in zip(resp.tool_calls, results, strict=True):
                messages.append(Message.tool_result(call.id, result.text, result.is_error))

        self._tracer.event("limit_reached", limit="max_steps", value=self._settings.max_steps)
        return "max_steps"

    async def _run_tool(self, registry: ToolRegistry, call: ToolCall) -> ToolResult:
        started = time.perf_counter()
        result = await registry.execute(call)
        self._tracer.record_tool(
            call.name, call.arguments, time.perf_counter() - started, result.is_error, result.text
        )
        return result

    # --- phase 3: synthesis -------------------------------------------------------------------
    async def _synthesize(
        self,
        topic: str,
        sub_questions: list[str],
        lang: str,
        state: ResearchState,
        stop_reason: StopReason,
    ) -> str:
        sources = state.sources
        if not sources:
            # Nothing was read, so there is nothing the model could faithfully report.
            return build_report(
                f"# {topic}\n\n{LABELS.get(lang, LABELS['en'])['no_sources']}",
                [],
                lang=lang,
                notice="The research found no readable pages.",
            )

        resp = await self._complete(
            "synthesize",
            system=prompts.synthesis_system(lang),
            messages=[
                Message.user(prompts.synthesis_user(topic, sub_questions, sources, state.notes))
            ],
            max_tokens=self._settings.max_output_tokens,
        )
        notices: list[str] = []
        if stop_reason == "max_steps":
            notices.append("Research stopped at the step limit; coverage may be incomplete.")
        if resp.stop_reason in _TRUNCATED_STOPS:
            notices.append("The report hit the output token limit and may be cut off.")
        return build_report(resp.text, sources, lang=lang, notice=" ".join(notices) or None)

    # --- shared -------------------------------------------------------------------------------
    async def _complete(
        self,
        label: str,
        *,
        system: str,
        messages: list[Message],
        max_tokens: int,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse:
        started = time.perf_counter()
        resp = await self._llm.complete(
            system=system, messages=messages, tools=tools, max_tokens=max_tokens
        )
        self._tracer.record_llm(label, resp.usage, time.perf_counter() - started, resp.stop_reason)
        return resp
