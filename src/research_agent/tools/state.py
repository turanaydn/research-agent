"""Shared, per-run research state: collected sources and the agent's notes."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from urllib.parse import urlsplit, urlunsplit


class SourceLimitReached(Exception):
    """Raised when the maximum number of sources has already been collected."""


def normalize_url(url: str) -> str:
    """Canonical form used for de-duplication (no fragment, lower-case host, no trailing /)."""
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


@dataclass(frozen=True)
class Source:
    """A page the agent has read. ``number`` is the citation number the model sees."""

    number: int
    url: str
    title: str
    text: str
    accessed: str = field(default_factory=lambda: date.today().isoformat())


@dataclass
class ResearchState:
    """Mutable bag of everything gathered during one run."""

    max_sources: int = 8
    notes: list[str] = field(default_factory=list)
    _sources: dict[str, Source] = field(default_factory=dict)

    @property
    def sources(self) -> list[Source]:
        """Sources in citation-number order."""
        return sorted(self._sources.values(), key=lambda s: s.number)

    @property
    def is_full(self) -> bool:
        return len(self._sources) >= self.max_sources

    def find(self, url: str) -> Source | None:
        """Return the source already stored for ``url``, if any."""
        return self._sources.get(normalize_url(url))

    def add_source(self, url: str, title: str, text: str) -> Source:
        """Store a page and return it. Re-adding a known URL returns the existing source."""
        key = normalize_url(url)
        existing = self._sources.get(key)
        if existing is not None:
            return existing
        if self.is_full:
            raise SourceLimitReached(f"Source limit of {self.max_sources} reached.")
        source = Source(number=len(self._sources) + 1, url=url, title=title or url, text=text)
        self._sources[key] = source
        return source

    def add_note(self, text: str) -> int:
        """Append a note and return its 1-based index."""
        self.notes.append(text.strip())
        return len(self.notes)
