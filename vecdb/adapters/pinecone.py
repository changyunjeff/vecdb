from __future__ import annotations

from .base import BaseAdapter


class PineconeAdapter(BaseAdapter):
    """Placeholder adapter for Pinecone.

    Inherits validation and minimal `stats()` behavior from `BaseAdapter`.
    All mutating/query methods intentionally raise NotImplementedError at this stage.
    """

    pass


__all__ = ["PineconeAdapter"]


