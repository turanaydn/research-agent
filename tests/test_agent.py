from __future__ import annotations

import httpx
from helpers import FakeLLM, FakeSearch, call, html_page, make_settings, plan_json, resp

from research_agent.agent import ResearchAgent, parse_sub_questions
from research_agent.tools import PageFetcher
from research_agent.tools.search import SearchResult
from research_agent.tracing import Tracer


def make_agent(tmp_path, script, *, handler=None, **settings):
    settings_obj = make_settings(tmp_path, **settings)
    llm = FakeLLM(script)
    transport = httpx.MockTransport(
        handler or (lambda r: httpx.Response(200, html=html_page(f"Page {r.url.path}")))
    )
    fetcher = PageFetcher(client=httpx.AsyncClient(transport=transport), retry_base_delay=0.0)
    search = FakeSearch([SearchResult("Hit", "https://example.com/a", "snippet")])
    tracer = Tracer(runs_dir=settings_obj.runs_dir)
    agent = ResearchAgent(
        llm=llm, settings=settings_obj, tracer=tracer, search=search, fetcher=fetcher
    )
    return agent, llm, tracer, search, fetcher


# --- planner parsing --------------------------------------------------------------------------
def test_parse_sub_questions_json_object() -> None:
    assert parse_sub_questions('{"sub_questions": ["a?", "b?"]}', 3, "topic") == ["a?", "b?"]


def test_parse_sub_questions_tolerates_prose_and_limits_depth() -> None:
    text = 'Sure! ```json\n{"sub_questions": ["a", "b", "c", "d"]}\n```'
    assert parse_sub_questions(text, 2, "topic") == ["a", "b"]


def test_parse_sub_questions_bullet_fallback_and_topic_fallback() -> None:
    assert parse_sub_questions("1. first\n2) second\n- third", 5, "t") == [
        "first",
        "second",
        "third",
    ]
    assert parse_sub_questions("no structure here", 3, "my topic") == ["my topic"]


# --- the full loop ----------------------------------------------------------------------------
async def test_happy_path_plan_research_synthesize(tmp_path) -> None:
    script = [
        resp(plan_json("What is X?", "Why does X matter?")),
        resp(calls=[call("c1", "web_search", query="x")]),
        resp(
            calls=[
                call("c2", "fetch_page", url="https://example.com/a"),
                call("c3", "fetch_page", url="https://example.com/b"),
                call("c4", "save_note", text="Both pages agree [1][2]"),
            ]
        ),
        resp("Research complete."),
        resp("# Report\n\n## TL;DR\nX is real [2].\n\n## Findings\nMore on X [1, 2]."),
    ]
    agent, llm, tracer, search, _ = make_agent(tmp_path, script)

    result = await agent.run("topic X", depth=2, lang="en")

    assert result.stop_reason == "completed"
    assert result.sub_questions == ["What is X?", "Why does X matter?"]
    assert search.queries == ["x"]
    assert len(result.sources) == 2
    assert result.notes == ["Both pages agree [1][2]"]
    # citations renumbered by first appearance: [2] became [1], then [1, 2] -> [2, 1]
    assert "X is real [1]." in result.report
    assert "## Sources" in result.report
    assert "https://example.com/b" in result.report
    # the synthesis call saw both sources and the note
    synth_prompt = llm.calls[-1]["messages"][0].text
    assert "[1]" in synth_prompt and "[2]" in synth_prompt and "Both pages agree" in synth_prompt
    assert llm.calls[-1]["tools"] is None
    # tracing
    summary = tracer.close()
    assert summary.tool_calls == {"web_search": 1, "fetch_page": 2, "save_note": 1}
    assert summary.llm_calls == 5
    assert summary.input_tokens == 500
    events = [line for line in tracer.path.read_text(encoding="utf-8").splitlines()]
    assert events[0].count("run_start") == 1 and "run_end" in events[-1]


async def test_stops_at_max_steps(tmp_path) -> None:
    # The model never stops asking for tools; the loop must still terminate.
    looping = resp(calls=[call("c", "web_search", query="again")])
    script = [resp(plan_json("q")), looping, looping, looping]
    agent, llm, tracer, search, _ = make_agent(tmp_path, script, max_steps=3)

    result = await agent.run("topic")

    assert result.stop_reason == "max_steps"
    assert len(search.queries) == 3
    research_calls = [c for c in llm.calls if c["tools"] is not None]
    assert len(research_calls) == 3
    assert tracer.steps == 3
    assert "No sources" in result.report or "no sources" in result.report.lower()


async def test_max_steps_notice_is_added_to_report(tmp_path) -> None:
    fetch = resp(calls=[call("c", "fetch_page", url="https://example.com/a")])
    script = [resp(plan_json("q")), fetch, resp("# R\n\nClaim [1].")]
    agent, _, _, _, _ = make_agent(tmp_path, script, max_steps=1)
    result = await agent.run("topic")
    assert result.stop_reason == "max_steps"
    assert "step limit" in result.report


async def test_source_limit_is_enforced_and_error_is_fed_back(tmp_path) -> None:
    fetch = lambda i: call(f"f{i}", "fetch_page", url=f"https://example.com/{i}")  # noqa: E731
    script = [
        resp(plan_json("q")),
        resp(calls=[fetch(1), fetch(2)]),
        resp("done"),
        resp("# R\n\nA [1]."),
    ]
    agent, llm, _, _, _ = make_agent(tmp_path, script)
    result = await agent.run("topic", max_sources=1)

    assert len(result.sources) == 1
    tool_messages = [m for m in llm.calls[2]["messages"] if m.role == "tool"]
    assert len(tool_messages) == 2
    assert sum(m.is_error for m in tool_messages) == 1


async def test_failed_fetch_is_reported_to_model_not_raised(tmp_path) -> None:
    script = [
        resp(plan_json("q")),
        resp(calls=[call("f", "fetch_page", url="https://example.com/gone")]),
        resp("done"),
    ]
    agent, llm, _, _, _ = make_agent(tmp_path, script, handler=lambda r: httpx.Response(404))
    result = await agent.run("topic")
    tool_msg = next(m for m in llm.calls[2]["messages"] if m.role == "tool")
    assert tool_msg.is_error and "404" in tool_msg.text
    assert result.sources == []
    assert len(llm.calls) == 3  # no synthesis call without sources


async def test_llm_exception_propagates(tmp_path) -> None:
    import pytest

    agent, llm, _, _, _ = make_agent(tmp_path, [resp(plan_json("q"))])

    async def boom(**kwargs):
        raise RuntimeError("api down")

    llm.complete = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="api down"):
        await agent.run("topic")
