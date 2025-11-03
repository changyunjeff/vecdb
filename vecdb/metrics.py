from __future__ import annotations

from typing import Any, Callable, TypeVar, cast

F = TypeVar("F", bound=Callable[..., Any])


def with_retry(max_attempts: int = 3) -> Callable[[F], F]:
    """Placeholder retry decorator.

    In this skeleton, the decorator returns the original function unchanged.
    """

    def decorator(fn: F) -> F:
        return cast(F, fn)

    return decorator


def with_timeout(timeout_ms: int = 10_000) -> Callable[[F], F]:
    """Placeholder timeout decorator.

    In this skeleton, the decorator returns the original function unchanged.
    """

    def decorator(fn: F) -> F:
        return cast(F, fn)

    return decorator


def with_rate_limit(qps: float = 100.0) -> Callable[[F], F]:
    """Placeholder rate-limiting decorator.

    In this skeleton, the decorator returns the original function unchanged.
    """

    def decorator(fn: F) -> F:
        return cast(F, fn)

    return decorator


__all__ = ["with_retry", "with_timeout", "with_rate_limit"]


