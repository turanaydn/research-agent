"""Command-line interface: ``research-agent "topic" --depth 3 --max-sources 8 --lang tr``."""

from __future__ import annotations

import asyncio
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from research_agent import __version__
from research_agent.agent import ResearchAgent, ResearchResult
from research_agent.config import ConfigError, Settings
from research_agent.llm import create_provider
from research_agent.report import save_report
from research_agent.tools import PageFetcher
from research_agent.tools.search import create_search_backend
from research_agent.tracing import Tracer, render_summary

app = typer.Typer(add_completion=False, help="An AI research assistant: plan, search, read, cite.")
console = Console()
err_console = Console(stderr=True)


class Lang(StrEnum):
    """Supported report languages."""

    en = "en"
    tr = "tr"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"research-agent {__version__}")
        raise typer.Exit()


async def run_research(
    settings: Settings, topic: str, *, depth: int, max_sources: int, lang: str
) -> tuple[ResearchResult, Tracer]:
    """Wire up providers/tools and run the agent. Resources are always closed afterwards."""
    llm = create_provider(settings)
    search = create_search_backend(settings)
    fetcher = PageFetcher(
        timeout=settings.request_timeout,
        max_retries=settings.max_retries,
        retry_base_delay=settings.retry_base_delay,
        max_page_tokens=settings.max_page_tokens,
    )
    tracer = Tracer(
        runs_dir=settings.runs_dir,
        price_input_per_mtok=settings.price_input_per_mtok,
        price_output_per_mtok=settings.price_output_per_mtok,
        on_event=lambda msg: console.print(f"[dim]  {escape(msg)}[/dim]"),
    )
    agent = ResearchAgent(llm=llm, settings=settings, tracer=tracer, search=search, fetcher=fetcher)
    try:
        result = await agent.run(topic, depth=depth, max_sources=max_sources, lang=lang)
    except BaseException:
        tracer.close()  # keep the partial trace readable; success path closes in ``main``
        raise
    finally:
        await fetcher.aclose()
        aclose = getattr(search, "aclose", None)
        if aclose is not None:
            await aclose()
    return result, tracer


@app.command()
def main(
    topic: Annotated[str, typer.Argument(help="The research topic or question.")],
    depth: Annotated[
        int, typer.Option("--depth", "-d", min=1, max=10, help="Number of sub-questions.")
    ] = 3,
    max_sources: Annotated[
        int, typer.Option("--max-sources", "-s", min=1, max=50, help="Maximum pages to read.")
    ] = 8,
    lang: Annotated[Lang, typer.Option("--lang", "-l", help="Report language.")] = Lang.en,
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Directory for the Markdown report.")
    ] = Path("reports"),
    max_steps: Annotated[
        int | None, typer.Option("--max-steps", min=1, help="Override MAX_STEPS from .env.")
    ] = None,
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """Research TOPIC on the web and write a cited Markdown report."""
    settings = Settings()
    if max_steps is not None:
        settings = settings.model_copy(update={"max_steps": max_steps})
    try:
        settings.validate_for_run()
    except ConfigError as exc:
        err_console.print(f"[red]Configuration error:[/red] {exc}\nSee .env.example.")
        raise typer.Exit(code=2) from exc

    console.print(
        Panel.fit(
            f"[bold]{escape(topic)}[/bold]\n"
            f"provider={settings.llm_provider} model={settings.model_name} "
            f"depth={depth} max_sources={max_sources} lang={lang.value}",
            title="research-agent",
        )
    )
    try:
        result, tracer = asyncio.run(
            run_research(settings, topic, depth=depth, max_sources=max_sources, lang=lang.value)
        )
    except ConfigError as exc:
        err_console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        err_console.print(f"[red]Research failed:[/red] {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1) from exc

    path = save_report(result.report, output, topic)
    summary = tracer.close()
    console.print(f"\n[green]Report saved:[/green] {path}")
    console.print(f"[dim]Trace: {tracer.path}[/dim]")
    if result.stop_reason == "max_steps":
        console.print("[yellow]Stopped at the step limit; the report may be incomplete.[/yellow]")
    render_summary(summary, console)


if __name__ == "__main__":
    app()
