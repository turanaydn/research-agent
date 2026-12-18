# Changelog

All notable changes are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/), versioning follows [SemVer](https://semver.org/).

## [0.1.0] - 2026-12-18

### Added
- From-scratch agent loop: plan -> search/fetch/note tool loop -> synthesis.
- Provider-neutral `LLMProvider` with Anthropic and OpenAI implementations.
- Tools: `web_search` (ddgs, optional Tavily), `fetch_page` (httpx + trafilatura), `save_note`.
- Safety limits: max steps, max sources, request timeout, retry with exponential backoff,
  per-run URL cache, basic SSRF guard.
- Markdown reports with numbered citations renumbered in code, source list and access dates.
- Tracing to `runs/<timestamp>.jsonl` and an end-of-run summary table (steps, tools, tokens, cost).
- `typer` + `rich` CLI, `pydantic-settings` configuration, English and Turkish reports.
- Test-suite with mocked LLM and HTTP; CI on Python 3.11 and 3.12.
