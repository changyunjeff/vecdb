from __future__ import annotations

import time
from typing import List

import pytest

from vecdb.errors import (
    DimensionMismatchError,
    RateLimitError,
    RetryExhaustedError,
    TimeoutError,
)
from vecdb.metrics import with_rate_limit, with_retry, with_timeout


def test_with_retry_succeeds_after_transient_failures() -> None:
    calls: List[int] = []

    class Transient(Exception):
        pass

    @with_retry(max_attempts=3, base_delay_ms=1, max_delay_ms=5)
    def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            # first two attempts fail
            raise Transient("temporary")
        return "ok"

    assert flaky() == "ok"
    assert len(calls) == 3


def test_with_retry_non_retriable_raises_immediately() -> None:
    calls = 0

    @with_retry(max_attempts=5, base_delay_ms=1, max_delay_ms=2)
    def invalid() -> None:
        nonlocal calls
        calls += 1
        raise DimensionMismatchError("bad dims")

    with pytest.raises(DimensionMismatchError):
        invalid()
    assert calls == 1  # no retries


def test_with_retry_exhausts_and_raises() -> None:
    calls = 0

    @with_retry(max_attempts=3, base_delay_ms=1, max_delay_ms=2)
    def always_fail() -> None:
        nonlocal calls
        calls += 1
        raise RuntimeError("boom")

    with pytest.raises(RetryExhaustedError):
        always_fail()
    assert calls == 3


def test_with_timeout_times_out() -> None:
    @with_timeout(timeout_ms=50)
    def slow() -> None:
        time.sleep(0.2)

    start = time.time()
    with pytest.raises(TimeoutError):
        slow()
    elapsed = time.time() - start
    assert elapsed < 0.5  # should not hang excessively


def test_with_rate_limit_throttles() -> None:
    # qps=5 means ~0.2s per token; burst=1 allows first call immediately
    calls: List[float] = []

    @with_rate_limit(qps=5.0, burst=1.0)
    def touch() -> None:
        calls.append(time.monotonic())

    start = time.monotonic()
    touch()  # immediate
    touch()  # should wait ~0.2s
    touch()  # another ~0.2s
    total = time.monotonic() - start
    # Allow some slack on CI; expect at least ~0.35s for two waits
    assert total >= 0.3
    assert len(calls) == 3


