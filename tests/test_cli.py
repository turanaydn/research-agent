from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from research_agent import __version__, cli
from research_agent.agent import ResearchResult
from research_agent.tools.state import Source
from research_agent.tracing import Tracer

runner = CliRunner()


def plain(text: str) -> str:
    """Strip ANSI colour codes (Typer forces colours when GITHUB_ACTIONS is set)."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run every CLI test in an empty directory without provider settings from the host."""
    monkeypatch.chdir(tmp_path)
    for name in (
        "LLM_PROVIDER",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_MODEL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "SEARCH_PROVIDER",
        "TAVILY_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_version() -> None:
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in plain(result.output)


def test_help_lists_options() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    for option in ("--depth", "--max-sources", "--lang", "--output"):
        assert option in plain(result.output)


def test_missing_configuration_exits_with_code_2() -> None:
    result = runner.invoke(cli.app, ["some topic"])
    assert result.exit_code == 2


def test_invalid_language_is_rejected() -> None:
    result = runner.invoke(cli.app, ["topic", "--lang", "xx"])
    assert result.exit_code != 0


def test_successful_run_saves_report_and_trace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs"))
    captured: dict[str, object] = {}

    async def fake_run(settings, topic, *, depth, max_sources, lang):
        captured.update(topic=topic, depth=depth, max_sources=max_sources, lang=lang)
        tracer = Tracer(runs_dir=settings.runs_dir, run_id="cli-test")
        tracer.start_run(topic=topic)
        source = Source(1, "https://example.com", "Example", "text")
        result = ResearchResult(topic, "# Report\n\nClaim [1].\n", ["q"], [source])
        return result, tracer

    monkeypatch.setattr(cli, "run_research", fake_run)
    out_dir = tmp_path / "out"
    result = runner.invoke(
        cli.app,
        [
            "My topic",
            "--depth",
            "2",
            "--max-sources",
            "4",
            "--lang",
            "tr",
            "--output",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured == {"topic": "My topic", "depth": 2, "max_sources": 4, "lang": "tr"}
    reports = list(out_dir.glob("*-my-topic.md"))
    assert len(reports) == 1
    assert "Claim [1]." in reports[0].read_text(encoding="utf-8")
    assert (tmp_path / "runs" / "cli-test.jsonl").exists()
    assert "Run summary" in plain(result.output)
