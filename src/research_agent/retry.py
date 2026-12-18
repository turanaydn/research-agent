"""Async retry with exponential backoff and jitter."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")
RetryCallback = Callable[[int, BaseException, float], None]


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    on_retry: RetryCallback | None = None,
) -> T:
    """Call ``fn`` until it succeeds or ``attempts`` is exhausted.

    The delay before retry ``n`` is ``min(max_delay, base_delay * 2**(n-1))`` plus up to
    10% random jitter. The last exception is re-raised when all attempts fail.
    """
    attempts = max(1, attempts)
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except retry_on as exc:
            if attempt == attempts:
                raise
            delay = min(max_delay, base_delay * 2 ** (attempt - 1))
            delay += random.uniform(0, delay * 0.1)
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            await asyncio.sleep(delay)
    raise RuntimeError("unreachable")  # pragma: no cover
