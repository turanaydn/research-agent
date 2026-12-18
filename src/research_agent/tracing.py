"""Run tracing: JSONL event log, token/cost accounting and a Rich summary table."""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import IO, Any

from rich.console import Console
from rich.table import Table

from research_agent.llm.base import Usage


@dataclass(frozen=True)
class RunSummary:
    """Aggregated statistics of one run."""

    steps: int
    llm_calls: int
    tool_calls: dict[str, int]
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    duration_s: float


def estimate_cost(
    usage: Usage, price_in_per_mtok: float, price_out_per_mtok: float
) -> float | None:
    """Estimated USD cost, or ``None`` when no prices are configured."""
    if price_in_per_mtok <= 0 and price_out_per_mtok <= 0:
        return None
    return (
        usage.input_tokens * price_in_per_mtok + usage.output_tokens * price_out_per_mtok
    ) / 1_000_000


@dataclass
class Tracer:
    """Collects events and metrics for one run and mirrors events to ``runs/<id>.jsonl``."""

    runs_dir: Path = Path("runs")
    price_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0
    on_event: Callable[[str], None] | None = None  # live, human-readable progress lines
    run_id: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

    steps: int = 0
    llm_calls: int = 0
    usage: Usage = field(default_factory=Usage)
    tool_counts: Counter[str] = field(default_factory=Counter)
    _started: float = field(default_factory=time.perf_counter, repr=False)
    _file: IO[str] | None = field(default=None, repr=False)

    @property
    def path(self) -> Path:
        return self.runs_dir / f"{self.run_id}.jsonl"

    # --- recording ----------------------------------------------------------------------------
    def event(self, kind: str, **data: Any) -> None:
        """Append one structured event to the JSONL trace."""
        if self._file is None:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", encoding="utf-8")
        record = {"ts": datetime.now().isoformat(timespec="milliseconds"), "event": kind, **data}
        self._file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._file.flush()

    def _say(self, message: str) -> None:
        if self.on_event is not None:
            self.on_event(message)

    def start_run(self, **data: Any) -> None:
        self.event("run_start", **data)

    def start_step(self, number: int) -> None:
        self.steps = number
        self.event("step", number=number)
        self._say(f"step {number}")

    def record_llm(self, label: str, usage: Usage, seconds: float, stop_reason: str) -> None:
        self.llm_calls += 1
        self.usage = self.usage + usage
        self.event(
            "llm_call",
            label=label,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            seconds=round(seconds, 3),
            stop_reason=stop_reason,
        )

    def record_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        seconds: float,
        is_error: bool,
        preview: str,
    ) -> None:
        self.tool_counts[name] += 1
        self.event(
            "tool_call",
            name=name,
            arguments=arguments,
            seconds=round(seconds, 3),
            is_error=is_error,
            result_preview=preview[:300],
        )
        brief = ", ".join(f"{v}"[:80] for v in arguments.values())
        self._say(f"{name}({brief}){' -> error' if is_error else ''}")

    # --- reporting ----------------------------------------------------------------------------
    @property
    def cost(self) -> float | None:
        return estimate_cost(self.usage, self.price_input_per_mtok, self.price_output_per_mtok)

    def summary(self) -> RunSummary:
        return RunSummary(
            steps=self.steps,
            llm_calls=self.llm_calls,
            tool_calls=dict(self.tool_counts),
            input_tokens=self.usage.input_tokens,
            output_tokens=self.usage.output_tokens,
            cost_usd=self.cost,
            duration_s=time.perf_counter() - self._started,
        )

    def close(self) -> RunSummary:
        """Write the closing ``run_end`` event, close the file and return the summary."""
        summary = self.summary()
        self.event("run_end", **{**summary.__dict__, "duration_s": round(summary.duration_s, 2)})
        if self._file is not None:
            self._file.close()
            self._file = None
        return summary


def render_summary(summary: RunSummary, console: Console | None = None) -> None:
    """Print the end-of-run statistics table."""
    console = console or Console()
    table = Table(title="Run summary", show_header=False, title_style="bold")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Research steps", str(summary.steps))
    table.add_row("LLM calls", str(summary.llm_calls))
    tools = ", ".join(f"{n} x{c}" for n, c in sorted(summary.tool_calls.items())) or "none"
    table.add_row("Tool calls", tools)
    table.add_row("Input tokens", f"{summary.input_tokens:,}")
    table.add_row("Output tokens", f"{summary.output_tokens:,}")
    cost = "n/a (set PRICE_* in .env)" if summary.cost_usd is None else f"${summary.cost_usd:.4f}"
    table.add_row("Estimated cost", cost)
    table.add_row("Duration", f"{summary.duration_s:.1f} s")
    console.print(table)
