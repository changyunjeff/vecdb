from __future__ import annotations

import asyncio
import time

import pytest

from vecdb.metrics import (
    async_with_retry,
    async_with_timeout,
    _reset_metrics_for_test,  # type: ignore[attr-defined]
    get_counter,
)
from vecdb.errors import RetryExhaustedError, TimeoutError, DimensionMismatchError


def test_async_with_retry_succeeds_after_transient_failures() -> None:
    calls = {"n": 0}

    class Transient(Exception):
        pass

    @async_with_retry(max_attempts=4, base_delay_ms=1, max_delay_ms=5)
    async def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise Transient("tmp")
        return "ok"

    assert asyncio.run(flaky()) == "ok"
    assert calls["n"] == 3


def test_async_with_retry_non_retriable_raises_immediately() -> None:
    calls = {"n": 0}

    @async_with_retry(max_attempts=5, base_delay_ms=1, max_delay_ms=2)
    async def invalid() -> None:
        calls["n"] += 1
        raise DimensionMismatchError("bad dims")

    with pytest.raises(DimensionMismatchError):
        asyncio.run(invalid())
    assert calls["n"] == 1


def test_async_with_retry_exhausts_and_raises() -> None:
    @async_with_retry(max_attempts=2, base_delay_ms=1, max_delay_ms=2)
    async def always_fail() -> None:
        raise RuntimeError("boom")

    with pytest.raises(RetryExhaustedError):
        asyncio.run(always_fail())


def test_async_with_timeout_times_out_and_increments_counter() -> None:
    _reset_metrics_for_test()  # type: ignore[attr-defined]

    @async_with_timeout(timeout_ms=30)
    async def slow() -> None:
        await asyncio.sleep(0.2)

    start = time.time()
    with pytest.raises(TimeoutError):
        asyncio.run(slow())
    elapsed = time.time() - start
    assert elapsed < 0.6
    assert get_counter("timeout_total") == 1.0


