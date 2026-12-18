from __future__ import annotations

import pytest

from research_agent.retry import retry_async


class Flaky:
    """Fails ``failures`` times, then returns ``"ok"``."""

    def __init__(self, failures: int, exc: type[Exception] = ConnectionError) -> None:
        self.failures = failures
        self.exc = exc
        self.calls = 0

    async def __call__(self) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc("transient")
        return "ok"


async def test_returns_immediately_on_success() -> None:
    fn = Flaky(0)
    assert await retry_async(fn, attempts=3, base_delay=0) == "ok"
    assert fn.calls == 1


async def test_retries_until_success() -> None:
    fn = Flaky(2)
    assert await retry_async(fn, attempts=3, base_delay=0) == "ok"
    assert fn.calls == 3


async def test_raises_last_error_when_attempts_exhausted() -> None:
    fn = Flaky(10)
    with pytest.raises(ConnectionError):
        await retry_async(fn, attempts=3, base_delay=0)
    assert fn.calls == 3


async def test_does_not_retry_unlisted_exceptions() -> None:
    fn = Flaky(1, exc=ValueError)
    with pytest.raises(ValueError):
        await retry_async(fn, attempts=3, base_delay=0, retry_on=(ConnectionError,))
    assert fn.calls == 1


async def test_backoff_doubles_and_callback_fires(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("research_agent.retry.asyncio.sleep", fake_sleep)
    seen: list[int] = []
    fn = Flaky(3)
    await retry_async(
        fn, attempts=4, base_delay=1.0, on_retry=lambda attempt, exc, delay: seen.append(attempt)
    )
    assert seen == [1, 2, 3]
    # 1s, 2s, 4s each plus at most 10% jitter
    for actual, base in zip(sleeps, (1.0, 2.0, 4.0), strict=True):
        assert base <= actual <= base * 1.1


async def test_attempts_below_one_still_runs_once() -> None:
    fn = Flaky(0)
    assert await retry_async(fn, attempts=0, base_delay=0) == "ok"
