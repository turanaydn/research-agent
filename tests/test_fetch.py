from __future__ import annotations

import httpx
import pytest
from helpers import html_page

from research_agent.llm.base import ToolCall
from research_agent.tools import ResearchState, build_registry
from research_agent.tools.fetch import (
    TRUNCATION_MARKER,
    FetchError,
    PageFetcher,
    check_url,
    extract_text,
    truncate_to_tokens,
)


def make_fetcher(handler: httpx.MockTransport | None = None, **kwargs: float) -> PageFetcher:
    transport = handler or httpx.MockTransport(
        lambda request: httpx.Response(200, html=html_page("T"))
    )
    client = httpx.AsyncClient(transport=transport, follow_redirects=True)
    return PageFetcher(client=client, retry_base_delay=0.0, **kwargs)  # type: ignore[arg-type]


# --- text extraction and truncation -----------------------------------------------------------
def test_extract_text_returns_title_and_main_text_without_boilerplate() -> None:
    title, text = extract_text(html_page("Solar Report"))
    assert title == "Solar Report"
    assert "photovoltaic" in text
    assert "menu menu menu" not in text


def test_truncate_short_text_unchanged() -> None:
    assert truncate_to_tokens("short text", 100) == "short text"


def test_truncate_long_text_respects_token_budget() -> None:
    text = ("word " * 5000).strip()
    out = truncate_to_tokens(text, 100)
    assert out.endswith(TRUNCATION_MARKER)
    assert len(out) <= 100 * 4 + len(TRUNCATION_MARKER)


# --- URL guard --------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/x",
        "file:///etc/passwd",
        "http://localhost/admin",
        "http://127.0.0.1/",
        "http://192.168.1.5/",
        "not a url",
    ],
)
def test_check_url_rejects_unsafe(url: str) -> None:
    with pytest.raises(FetchError):
        check_url(url)


def test_check_url_accepts_public_https() -> None:
    check_url("https://example.com/page")


# --- downloading ------------------------------------------------------------------------------
async def test_fetch_downloads_and_extracts() -> None:
    fetcher = make_fetcher()
    page = await fetcher.fetch("https://example.com/a")
    assert page.title == "T"
    assert "photovoltaic" in page.text


async def test_same_url_is_downloaded_once_even_in_parallel() -> None:
    import asyncio

    fetcher = make_fetcher()
    pages = await asyncio.gather(*(fetcher.fetch("https://example.com/a") for _ in range(5)))
    assert fetcher.network_requests == 1
    assert all(p is pages[0] for p in pages)


async def test_retries_server_errors_then_succeeds() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(503)
        return httpx.Response(200, html=html_page("Ok"))

    fetcher = make_fetcher(httpx.MockTransport(handler), max_retries=3)
    page = await fetcher.fetch("https://example.com/flaky")
    assert page.title == "Ok"
    assert attempts["n"] == 3


async def test_gives_up_after_max_retries() -> None:
    fetcher = make_fetcher(httpx.MockTransport(lambda r: httpx.Response(500)), max_retries=2)
    with pytest.raises(FetchError):
        await fetcher.fetch("https://example.com/down")
    assert fetcher.network_requests == 2


async def test_client_errors_are_not_retried() -> None:
    fetcher = make_fetcher(httpx.MockTransport(lambda r: httpx.Response(404)), max_retries=3)
    with pytest.raises(FetchError, match="404"):
        await fetcher.fetch("https://example.com/missing")
    assert fetcher.network_requests == 1


async def test_non_html_content_rejected() -> None:
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"})
    )
    with pytest.raises(FetchError, match="Unsupported"):
        await make_fetcher(transport).fetch("https://example.com/f.pdf")


async def test_long_pages_are_truncated() -> None:
    body = " ".join(f"sentence number {i} is here." for i in range(2000))
    transport = httpx.MockTransport(lambda r: httpx.Response(200, html=html_page("Long", body)))
    page = await make_fetcher(transport, max_page_tokens=200).fetch("https://example.com/long")
    assert page.text.endswith(TRUNCATION_MARKER)


# --- the fetch_page tool ----------------------------------------------------------------------
async def test_fetch_tool_registers_numbered_source_and_dedupes(tmp_path) -> None:
    from helpers import FakeSearch, make_settings

    state = ResearchState(max_sources=5)
    fetcher = make_fetcher()
    registry = build_registry(
        state=state, search=FakeSearch(), fetcher=fetcher, settings=make_settings(tmp_path)
    )
    first = await registry.execute(ToolCall("1", "fetch_page", {"url": "https://example.com/a"}))
    again = await registry.execute(ToolCall("2", "fetch_page", {"url": "https://example.com/a#x"}))
    assert first.text.startswith("[1]")
    assert "Already read as source [1]" in again.text
    assert len(state.sources) == 1
    assert fetcher.network_requests == 1


async def test_fetch_tool_enforces_source_limit(tmp_path) -> None:
    from helpers import FakeSearch, make_settings

    state = ResearchState(max_sources=1)
    registry = build_registry(
        state=state, search=FakeSearch(), fetcher=make_fetcher(), settings=make_settings(tmp_path)
    )
    await registry.execute(ToolCall("1", "fetch_page", {"url": "https://example.com/a"}))
    second = await registry.execute(ToolCall("2", "fetch_page", {"url": "https://example.com/b"}))
    assert second.is_error
    assert "limit" in second.text.lower()
    assert len(state.sources) == 1
