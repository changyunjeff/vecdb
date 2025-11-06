from __future__ import annotations

import random
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeout
from typing import Any, Callable, Dict, Optional, Tuple, Type, TypeVar, cast, Awaitable
import asyncio

from .errors import (
    ConfigError,
    DimensionMismatchError,
    DuplicateIdError,
    NotFoundError,
    RateLimitError,
    RetryExhaustedError,
    TimeoutError,
)

F = TypeVar("F", bound=Callable[..., Any])


# --- Minimal in-memory metrics registry (thread-safe) ----------------------
_metrics_lock = threading.Lock()
_counters: Dict[str, float] = {}
_hist_sum: Dict[str, float] = {}
_hist_count: Dict[str, int] = {}


def increment_counter(name: str, value: float = 1.0) -> None:
    """Increase a named counter by value (default 1)."""
    if not name:
        return
    with _metrics_lock:
        _counters[name] = _counters.get(name, 0.0) + float(value)


def observe_histogram(name: str, value: float) -> None:
    """Record a value into a named histogram (tracks sum and count)."""
    if not name:
        return
    v = float(value)
    with _metrics_lock:
        _hist_sum[name] = _hist_sum.get(name, 0.0) + v
        _hist_count[name] = _hist_count.get(name, 0) + 1


def get_counter(name: str) -> float:
    """Return the current value of a counter (0.0 if missing)."""
    with _metrics_lock:
        return float(_counters.get(name, 0.0))


def get_histogram_sum_count(name: str) -> Tuple[float, int]:
    """Return (sum, count) for a histogram name (0.0, 0 if missing)."""
    with _metrics_lock:
        return (float(_hist_sum.get(name, 0.0)), int(_hist_count.get(name, 0)))


def _reset_metrics_for_test() -> None:
    """Testing helper to reset metric state (not part of public API)."""
    with _metrics_lock:
        _counters.clear()
        _hist_sum.clear()
        _hist_count.clear()


def with_retry(
    max_attempts: int = 3,
    base_delay_ms: int = 100,
    max_delay_ms: int = 2_000,
    non_retriable: Optional[Tuple[Type[BaseException], ...]] = None,
) -> Callable[[F], F]:
    """Retry decorator with exponential backoff (full-jitter).

    Parameters
    ----------
    max_attempts : int
        Maximum total attempts including the initial one (>=1).
    base_delay_ms : int
        Initial backoff base in milliseconds (before jitter).
    max_delay_ms : int
        Upper bound for a single backoff delay in milliseconds.
    non_retriable : Optional[Tuple[Type[BaseException], ...]]
        Exception classes that should NOT be retried. If None, defaults to a
        safe set of validation/configuration errors.

    Returns
    -------
    Callable[[F], F]
        A decorator that wraps the function with retry behavior.

    Raises
    ------
    RetryExhaustedError
        When all attempts are exhausted without success.

    Notes
    -----
    - Backoff schedule: delay_k = U(0, min(max_delay, base * 2^(k-1))).
    - Non-retriable errors are raised immediately without consuming remaining attempts.
    """
    if max_attempts <= 0:
        raise ConfigError("max_attempts must be positive")
    if base_delay_ms < 0 or max_delay_ms < 0:
        raise ConfigError("delay values must be non-negative")

    default_non_retriable: Tuple[Type[BaseException], ...] = (
        ConfigError,
        DimensionMismatchError,
        DuplicateIdError,
        NotFoundError,
    )
    non_retriable_set = non_retriable or default_non_retriable

    def decorator(fn: F) -> F:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            attempt = 1
            retries_used = 0
            last_exc: Optional[BaseException] = None
            while attempt <= max_attempts:
                try:
                    result = fn(*args, **kwargs)
                    # record retries actually used on success
                    if retries_used > 0:
                        increment_counter("retry_attempts_total", retries_used)
                    return result
                except non_retriable_set as e:
                    # Validation/config errors should not be retried
                    raise
                except BaseException as e:
                    last_exc = e
                    if attempt >= max_attempts:
                        # count all retries spent and an exhausted event
                        if retries_used > 0:
                            increment_counter("retry_attempts_total", retries_used)
                        increment_counter("retry_exhausted_total", 1.0)
                        raise RetryExhaustedError(
                            f"retry exhausted after {attempt} attempts"
                        ) from e
                    # exponential backoff with full-jitter
                    cap_ms = min(max_delay_ms, int(base_delay_ms * (2 ** (attempt - 1))))
                    sleep_ms = random.uniform(0, float(cap_ms))
                    time.sleep(sleep_ms / 1000.0)
                    retries_used += 1
                    attempt += 1
            # Should not reach here
            raise RetryExhaustedError("retry exhausted") from last_exc

        return cast(F, wrapped)

    return decorator


def with_timeout(timeout_ms: int = 10_000) -> Callable[[F], F]:
    """Timeout decorator using a worker thread and future timeout.

    Parameters
    ----------
    timeout_ms : int
        Maximum allowed time in milliseconds for function execution.

    Returns
    -------
    Callable[[F], F]
        A decorator enforcing a timeout per invocation.

    Raises
    ------
    TimeoutError
        If the function does not complete within ``timeout_ms``.

    Notes
    -----
    - Implemented with ThreadPoolExecutor to support Windows and non-main threads.
    - The worker thread cannot be forcefully terminated; long-running operations
      may continue in the background. Callers should design idempotent operations.
    """
    if timeout_ms <= 0:
        raise ConfigError("timeout_ms must be positive")

    # Reuse a small executor per decorated function to amortize thread creation cost.
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vecdb-timeout")

    def decorator(fn: F) -> F:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            future: Future[Any] = executor.submit(fn, *args, **kwargs)
            try:
                return future.result(timeout=timeout_ms / 1000.0)
            except FuturesTimeout as e:
                # Best-effort: cancel if still pending (no effect if already running)
                future.cancel()
                increment_counter("timeout_total", 1.0)
                raise TimeoutError(f"operation timed out after {timeout_ms} ms") from e

        return cast(F, wrapped)

    return decorator


def with_rate_limit(qps: float = 100.0, burst: float = 1.0) -> Callable[[F], F]:
    """Simple token-bucket rate-limiting decorator.

    Parameters
    ----------
    qps : float
        Allowed average queries per second (must be > 0).
    burst : float
        Maximum burst capacity in tokens (must be >= 1.0). Each call consumes 1 token.

    Returns
    -------
    Callable[[F], F]
        A decorator that throttles calls to respect the configured rate.

    Raises
    ------
    RateLimitError
        If the configuration is invalid.

    Notes
    -----
    - Blocking strategy: waits until at least 1 token is available, then proceeds.
    - Thread-safe via a per-wrapper lock.
    """
    if qps <= 0:
        raise RateLimitError("qps must be > 0")
    if burst < 1.0:
        raise RateLimitError("burst must be >= 1.0")

    capacity = float(burst)
    tokens = capacity  # start full
    last_refill = time.monotonic()
    lock = threading.Lock()

    def decorator(fn: F) -> F:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            nonlocal tokens, last_refill
            with lock:
                now = time.monotonic()
                elapsed = max(0.0, now - last_refill)
                # Refill tokens
                tokens = min(capacity, tokens + elapsed * qps)
                if tokens < 1.0:
                    # Compute required wait to accumulate one token
                    missing = 1.0 - tokens
                    wait_seconds = missing / qps
                    # Release lock while sleeping to allow parallel callers to progress
                    lock.release()
                    try:
                        time.sleep(wait_seconds)
                    finally:
                        lock.acquire()
                    observe_histogram("rate_limit_wait_seconds", wait_seconds)
                    now = time.monotonic()
                    elapsed = max(0.0, now - last_refill)
                    tokens = min(capacity, tokens + elapsed * qps)
                # Consume one token
                tokens -= 1.0
                last_refill = time.monotonic()
            return fn(*args, **kwargs)

        return cast(F, wrapped)

    return decorator


# --- Async variants -----------------------------------------------------------
AF = TypeVar("AF", bound=Callable[..., Awaitable[Any]])


def async_with_retry(
    max_attempts: int = 3,
    base_delay_ms: int = 100,
    max_delay_ms: int = 2_000,
    non_retriable: Optional[Tuple[Type[BaseException], ...]] = None,
) -> Callable[[AF], AF]:
    """Async retry decorator with exponential backoff (full-jitter).

    Parameters
    ----------
    max_attempts : int
        Maximum total attempts including the initial one (>=1).
    base_delay_ms : int
        Initial backoff base in milliseconds (before jitter).
    max_delay_ms : int
        Upper bound for a single backoff delay in milliseconds.
    non_retriable : Optional[Tuple[Type[BaseException], ...]]
        Exception classes that should NOT be retried. If None, defaults to a
        safe set of validation/configuration errors.

    Returns
    -------
    Callable[[AF], AF]
        A decorator that wraps the async function with retry behavior.

    Raises
    ------
    RetryExhaustedError
        When all attempts are exhausted without success.
    """
    if max_attempts <= 0:
        raise ConfigError("max_attempts must be positive")
    if base_delay_ms < 0 or max_delay_ms < 0:
        raise ConfigError("delay values must be non-negative")

    default_non_retriable: Tuple[Type[BaseException], ...] = (
        ConfigError,
        DimensionMismatchError,
        DuplicateIdError,
        NotFoundError,
    )
    non_retriable_set = non_retriable or default_non_retriable

    def decorator(fn: AF) -> AF:
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            attempt = 1
            retries_used = 0
            last_exc: Optional[BaseException] = None
            while attempt <= max_attempts:
                try:
                    result = await fn(*args, **kwargs)
                    if retries_used > 0:
                        increment_counter("retry_attempts_total", retries_used)
                    return result
                except non_retriable_set:
                    raise
                except BaseException as e:
                    last_exc = e
                    if attempt >= max_attempts:
                        if retries_used > 0:
                            increment_counter("retry_attempts_total", retries_used)
                        increment_counter("retry_exhausted_total", 1.0)
                        raise RetryExhaustedError(
                            f"retry exhausted after {attempt} attempts"
                        ) from e
                    cap_ms = min(max_delay_ms, int(base_delay_ms * (2 ** (attempt - 1))))
                    sleep_ms = random.uniform(0, float(cap_ms))
                    await asyncio.sleep(sleep_ms / 1000.0)
                    retries_used += 1
                    attempt += 1
            raise RetryExhaustedError("retry exhausted") from last_exc

        return cast(AF, wrapped)

    return decorator


def async_with_timeout(timeout_ms: int = 10_000) -> Callable[[AF], AF]:
    """Async timeout decorator using asyncio.wait_for.

    Parameters
    ----------
    timeout_ms : int
        Maximum allowed time in milliseconds for function execution.

    Returns
    -------
    Callable[[AF], AF]
        A decorator enforcing a timeout per invocation for async functions.

    Raises
    ------
    TimeoutError
        If the function does not complete within ``timeout_ms``.
    """
    if timeout_ms <= 0:
        raise ConfigError("timeout_ms must be positive")

    def decorator(fn: AF) -> AF:
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            try:
                return await asyncio.wait_for(fn(*args, **kwargs), timeout=timeout_ms / 1000.0)
            except asyncio.TimeoutError as e:
                increment_counter("timeout_total", 1.0)
                raise TimeoutError(f"operation timed out after {timeout_ms} ms") from e

        return cast(AF, wrapped)

    return decorator


__all__ = [
    "with_retry",
    "with_timeout",
    "with_rate_limit",
    "async_with_retry",
    "async_with_timeout",
    "increment_counter",
    "observe_histogram",
    "get_counter",
    "get_histogram_sum_count",
]
