"""Page download (httpx), main-text extraction (trafilatura), truncation, caching, the tool."""

from __future__ import annotations

import asyncio
import ipaddress
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from research_agent.llm.base import ToolSpec
from research_agent.retry import retry_async
from research_agent.tools.registry import Tool, ToolError
from research_agent.tools.state import ResearchState, SourceLimitReached

CHARS_PER_TOKEN = 4  # rough heuristic; good enough for a safety cap
MAX_DOWNLOAD_BYTES = 2_000_000
USER_AGENT = "research-agent/0.1 (+https://github.com/)"
TRUNCATION_MARKER = "\n\n[... text truncated to fit the token budget ...]"


class FetchError(Exception):
    """A page could not be downloaded or contained no readable text."""


class _RetryableStatus(Exception):
    """Internal: HTTP 429/5xx, worth retrying."""


@dataclass(frozen=True)
class FetchedPage:
    """The readable content of one URL."""

    url: str
    title: str
    text: str


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Cut ``text`` to roughly ``max_tokens`` tokens, preferring paragraph/word boundaries."""
    limit = max(1, max_tokens) * CHARS_PER_TOKEN
    if len(text) <= limit:
        return text
    cut = text[:limit]
    boundary = max(cut.rfind("\n\n"), cut.rfind(". "), cut.rfind(" "))
    if boundary > limit * 0.6:
        cut = cut[:boundary]
    return cut.rstrip() + TRUNCATION_MARKER


def extract_text(html: str) -> tuple[str, str]:
    """Return ``(title, main_text)`` extracted from raw HTML. Either may be empty."""
    import trafilatura

    text = trafilatura.extract(html, include_comments=False, include_tables=True) or ""
    title = ""
    meta = trafilatura.extract_metadata(html)
    if meta is not None and getattr(meta, "title", None):
        title = str(meta.title).strip()
    return title, text.strip()


def check_url(url: str) -> None:
    """Reject non-HTTP(S) URLs and obviously local/private targets (basic SSRF guard)."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise FetchError("Only absolute http(s) URLs can be fetched.")
    host = parts.hostname.lower()
    if host == "localhost" or host.endswith(".localhost"):
        raise FetchError("Fetching local addresses is not allowed.")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
        raise FetchError("Fetching private network addresses is not allowed.")


class PageFetcher:
    """Downloads pages with timeout, retry/backoff, bounded concurrency and a per-run cache."""

    def __init__(
        self,
        *,
        timeout: float = 20.0,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        max_page_tokens: int = 3000,
        concurrency: int = 4,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._max_page_tokens = max_page_tokens
        self._client = client or httpx.AsyncClient(
            timeout=timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT}
        )
        self._semaphore = asyncio.Semaphore(concurrency)
        self._cache: dict[str, FetchedPage] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self.network_requests = 0  # observable by tests / tracing

    async def fetch(self, url: str) -> FetchedPage:
        """Return the page for ``url``; identical URLs are downloaded only once."""
        check_url(url)
        lock = self._locks.setdefault(url, asyncio.Lock())
        async with lock:
            cached = self._cache.get(url)
            if cached is not None:
                return cached
            async with self._semaphore:
                page = await self._download(url)
            self._cache[url] = page
            return page

    async def _download(self, url: str) -> FetchedPage:
        async def _call() -> httpx.Response:
            self.network_requests += 1
            resp = await self._client.get(url)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise _RetryableStatus(f"HTTP {resp.status_code}")
            return resp

        try:
            resp = await retry_async(
                _call,
                attempts=self._max_retries,
                base_delay=self._retry_base_delay,
                retry_on=(httpx.TransportError, _RetryableStatus),
            )
        except (httpx.HTTPError, _RetryableStatus) as exc:
            raise FetchError(f"Could not download {url}: {exc}") from exc

        if resp.status_code >= 400:
            raise FetchError(f"Could not download {url}: HTTP {resp.status_code}")
        content_type = resp.headers.get("content-type", "").lower()
        if content_type and not any(k in content_type for k in ("html", "xml", "text/plain")):
            raise FetchError(f"Unsupported content type '{content_type}' (only HTML/text).")

        html = resp.content[:MAX_DOWNLOAD_BYTES].decode(resp.encoding or "utf-8", errors="replace")
        title, text = extract_text(html)
        if not text:
            raise FetchError(f"No readable text could be extracted from {url}.")
        return FetchedPage(
            url=url, title=title or url, text=truncate_to_tokens(text, self._max_page_tokens)
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def make_fetch_tool(fetcher: PageFetcher, state: ResearchState) -> Tool:
    """Create the ``fetch_page`` tool. Pages become numbered, citable sources in ``state``."""

    async def handler(args: dict[str, Any]) -> str:
        url = str(args["url"]).strip()
        known = state.find(url)
        if known is not None:
            return (
                f"Already read as source [{known.number}] ({known.title}). "
                "Its content is in your earlier tool results; do not fetch it again."
            )
        if state.is_full:
            raise ToolError(
                f"Source limit of {state.max_sources} reached. Stop fetching and finish up."
            )
        try:
            page = await fetcher.fetch(url)
            source = state.add_source(page.url, page.title, page.text)
        except FetchError as exc:
            raise ToolError(str(exc)) from exc
        except SourceLimitReached as exc:
            raise ToolError(f"{exc} Stop fetching and finish up.") from exc
        return f"[{source.number}] {source.title}\nURL: {source.url}\n\n{source.text}"

    spec = ToolSpec(
        name="fetch_page",
        description=(
            "Download a web page and return its main text. The page becomes a numbered "
            "source [n] that you can cite. Long pages are truncated."
        ),
        parameters={
            "type": "object",
            "properties": {"url": {"type": "string", "description": "Absolute http(s) URL."}},
            "required": ["url"],
        },
    )
    return Tool(spec, handler)
