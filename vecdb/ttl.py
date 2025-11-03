from __future__ import annotations

from .interfaces import VectorDBClient


def ttl_cleanup(client: VectorDBClient) -> int:
    """Placeholder for TTL cleanup routine.

    This function is reserved for future implementation. It should delete
    expired records according to TTL policy and return the number of deleted
    items. In this skeleton, it performs no I/O and raises NotImplementedError.
    """
    raise NotImplementedError("ttl_cleanup is not implemented in the skeleton")


__all__ = ["ttl_cleanup"]


