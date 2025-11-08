from __future__ import annotations

import time

import pytest

from vecdb.metrics import (
    _reset_metrics_for_test,  # type: ignore[attr-defined]
    get_counter,
    get_histogram_sum_count,
    with_rate_limit,
    with_retry,
    with_timeout,
)
from vecdb.errors import TimeoutError, RetryExhaustedError


def test_retry_counters_success_after_retries() -> None:
    _reset_metrics_for_test()  # type: ignore[attr-defined]
    calls = {"n": 0}

    class Transient(Exception):
        pass

    @with_retry(max_attempts=4, base_delay_ms=1, max_delay_ms=3)
    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise Transient("tmp")
        return "ok"

    assert flaky() == "ok"
    # two retries used
    assert get_counter("retry_attempts_total") >= 2.0
    assert get_counter("retry_exhausted_total") == 0.0


def test_retry_counters_exhausted() -> None:
    _reset_metrics_for_test()  # type: ignore[attr-defined]

    @with_retry(max_attempts=2, base_delay_ms=1, max_delay_ms=2)
    def always_fail() -> None:
        raise RuntimeError("boom")

    with pytest.raises(RetryExhaustedError):
        always_fail()
    assert get_counter("retry_exhausted_total") == 1.0
    # At least one retry attempt was made
    assert get_counter("retry_attempts_total") >= 1.0


def test_timeout_counter_increments() -> None:
    _reset_metrics_for_test()  # type: ignore[attr-defined]

    @with_timeout(timeout_ms=30)
    def slow() -> None:
        time.sleep(0.2)

    with pytest.raises(TimeoutError):
        slow()
    assert get_counter("timeout_total") == 1.0


def test_rate_limit_wait_histogram_observed() -> None:
    _reset_metrics_for_test()  # type: ignore[attr-defined]

    # qps=4 -> ~0.25s per token
    @with_rate_limit(qps=4.0, burst=1.0)
    def ping() -> None:
        return None

    start = time.monotonic()
    ping()  # immediate
    ping()  # should wait ~0.25s
    elapsed = time.monotonic() - start

    sum_wait, cnt = get_histogram_sum_count("rate_limit_wait_seconds")
    # We expect at least one wait recorded
    assert cnt >= 1
    # Sanity check: elapsed should roughly reflect at least ~0.2s (with slack for CI)
    assert elapsed >= 0.18
    # And histogram sum should be > 0
    assert sum_wait > 0.0


