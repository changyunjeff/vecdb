from __future__ import annotations

from typing import Iterable, Mapping, Optional


def write_failed_batch(record_ids: Iterable[str], reason: Optional[str] = None) -> None:
    """Placeholder for writing failed operations to a durable store.

    Naming convention (to be documented): logical shards and timestamps should
    be used for file naming if a file-based strategy is adopted. This skeleton
    does not perform any disk or network I/O.
    """
    raise NotImplementedError("write_failed_batch is not implemented in the skeleton")


def replay_failed_batches(hints: Optional[Mapping[str, str]] = None) -> int:
    """Placeholder for replaying failed batches.

    Returns the number of replayed items. This skeleton performs no I/O and
    raises NotImplementedError.
    """
    raise NotImplementedError("replay_failed_batches is not implemented in the skeleton")


__all__ = ["write_failed_batch", "replay_failed_batches"]


