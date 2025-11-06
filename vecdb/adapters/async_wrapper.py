from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from ..interfaces import (
    AsyncVectorDBClient,
    SearchQuery,
    SearchResult,
    Stats,
    UpsertResult,
    VectorRecord,
)
from .base import BaseAdapter


class AsyncWrapperAdapter(AsyncVectorDBClient):
    """Async adapter that delegates to a synchronous `BaseAdapter`.

    This wrapper enables the async factory to provide an `AsyncVectorDBClient`
    without introducing provider-specific async SDKs. Each method is executed
    in a worker thread using `asyncio.to_thread` to avoid blocking the event
    loop.
    """

    def __init__(self, sync_adapter: BaseAdapter) -> None:
        self._sync = sync_adapter

    async def initialize(self) -> None:
        await asyncio.to_thread(self._sync.initialize)

    async def create_or_open_index(self) -> None:
        await asyncio.to_thread(self._sync.create_or_open_index)

    async def drop_index(self) -> None:
        await asyncio.to_thread(self._sync.drop_index)

    async def optimize_index(self) -> None:
        await asyncio.to_thread(self._sync.optimize_index)

    async def upsert(self, records: List[VectorRecord]) -> UpsertResult:
        return await asyncio.to_thread(self._sync.upsert, records)

    async def upsert_texts(
        self,
        ids: List[str],
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        version: Optional[int] = None,
    ) -> UpsertResult:
        return await asyncio.to_thread(self._sync.upsert_texts, ids, texts, metadata, version)

    async def delete(self, ids: List[str]) -> int:
        return await asyncio.to_thread(self._sync.delete, ids)

    async def delete_by_filter(self, metadata_filter: Dict[str, Any]) -> int:
        return await asyncio.to_thread(self._sync.delete_by_filter, metadata_filter)

    async def search(self, query: SearchQuery) -> List[SearchResult]:
        return await asyncio.to_thread(self._sync.search, query)

    async def ttl_cleanup(self) -> int:
        return await asyncio.to_thread(self._sync.ttl_cleanup)

    async def stats(self) -> Stats:
        return await asyncio.to_thread(self._sync.stats)

    async def close(self) -> None:
        await asyncio.to_thread(self._sync.close)


