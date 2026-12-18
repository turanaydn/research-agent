from __future__ import annotations

import json

from rich.console import Console

from research_agent.llm.base import Usage
from research_agent.tracing import Tracer, estimate_cost, render_summary


def test_estimate_cost_uses_per_million_prices() -> None:
    assert estimate_cost(Usage(1_000_000, 500_000), 3.0, 15.0) == 3.0 + 7.5


def test_estimate_cost_is_none_without_prices() -> None:
    assert estimate_cost(Usage(10, 10), 0.0, 0.0) is None


def test_tracer_accumulates_and_writes_jsonl(tmp_path) -> None:
    live: list[str] = []
    tracer = Tracer(
        runs_dir=tmp_path / "runs",
        price_input_per_mtok=2.0,
        price_output_per_mtok=10.0,
        on_event=live.append,
        run_id="test-run",
    )
    tracer.start_run(topic="t")
    tracer.start_step(1)
    tracer.record_llm("research", Usage(1000, 200), 0.5, "tool_use")
    tracer.record_tool("web_search", {"query": "q"}, 0.1, False, "result")
    tracer.record_tool("web_search", {"query": "q2"}, 0.1, True, "failed")
    tracer.record_tool("fetch_page", {"url": "https://x.test"}, 0.2, False, "page")
    summary = tracer.close()

    assert summary.steps == 1
    assert summary.llm_calls == 1
    assert summary.tool_calls == {"web_search": 2, "fetch_page": 1}
    assert (summary.input_tokens, summary.output_tokens) == (1000, 200)
    assert summary.cost_usd == (1000 * 2.0 + 200 * 10.0) / 1_000_000

    path = tmp_path / "runs" / "test-run.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [e["event"] for e in events] == [
        "run_start",
        "step",
        "llm_call",
        "tool_call",
        "tool_call",
        "tool_call",
        "run_end",
    ]
    assert events[-1]["tool_calls"] == {"web_search": 2, "fetch_page": 1}
    assert events[4]["is_error"] is True
    assert any("web_search" in line for line in live)


def test_render_summary_prints_table(tmp_path) -> None:
    tracer = Tracer(runs_dir=tmp_path, run_id="r")
    tracer.record_llm("x", Usage(1234, 56), 0.1, "end_turn")
    tracer.record_tool("save_note", {"text": "n"}, 0.0, False, "ok")
    console = Console(record=True, width=100)
    render_summary(tracer.close(), console)
    text = console.export_text()
    assert "Run summary" in text
    assert "1,234" in text
    assert "save_note x1" in text
    assert "n/a" in text  # no prices configured
