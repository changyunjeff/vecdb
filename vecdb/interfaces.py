from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol

from pydantic import BaseModel


class VectorRecord(BaseModel):
    id: str
    text: Optional[str] = None
    vector: Optional[List[float]] = None
    metadata: Optional[Dict[str, Any]] = None
    version: Optional[int] = None
    timestamp_ms: Optional[int] = None


class SearchQuery(BaseModel):
    query_text: Optional[str] = None
    query_vector: Optional[List[float]] = None
    top_k: int = 10
    metadata_filter: Optional[Dict[str, Any]] = None
    keyword_filter: Optional[str] = None
    search_params: Optional[Dict[str, Any]] = None


class SearchResult(BaseModel):
    id: str
    similarity_score: float
    metadata: Dict[str, Any] = {}
    raw_content: Optional[str] = None


class UpsertResult(BaseModel):
    inserted: int
    updated: int
    failed: int
    elapsed_ms: int


class Stats(BaseModel):
    vectors: int
    index_size_bytes: Optional[int] = None
    elapsed_ms: int
    provider: str


class VectorDBClient(Protocol):
    def initialize(self) -> None:
        ...

    def create_or_open_index(self) -> None:
        ...

    def drop_index(self) -> None:
        ...

    def optimize_index(self) -> None:
        ...

    def upsert(self, records: List[VectorRecord]) -> UpsertResult:
        ...

    def upsert_texts(
        self,
        ids: List[str],
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        version: Optional[int] = None,
    ) -> UpsertResult:
        ...

    def delete(self, ids: List[str]) -> int:
        ...

    def delete_by_filter(self, metadata_filter: Dict[str, Any]) -> int:
        ...

    def search(self, query: SearchQuery) -> List[SearchResult]:
        ...

    def ttl_cleanup(self) -> int:
        ...

    def stats(self) -> Stats:
        ...

    def close(self) -> None:
        ...


class AsyncVectorDBClient(Protocol):
    async def initialize(self) -> None:
        ...

    async def create_or_open_index(self) -> None:
        ...

    async def drop_index(self) -> None:
        ...

    async def optimize_index(self) -> None:
        ...

    async def upsert(self, records: List[VectorRecord]) -> UpsertResult:
        ...

    async def upsert_texts(
        self,
        ids: List[str],
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        version: Optional[int] = None,
    ) -> UpsertResult:
        ...

    async def delete(self, ids: List[str]) -> int:
        ...

    async def delete_by_filter(self, metadata_filter: Dict[str, Any]) -> int:
        ...

    async def search(self, query: SearchQuery) -> List[SearchResult]:
        ...

    async def ttl_cleanup(self) -> int:
        ...

    async def stats(self) -> Stats:
        ...

    async def close(self) -> None:
        ...


__all__ = [
    "VectorDBClient",
    "AsyncVectorDBClient",
    "VectorRecord",
    "SearchQuery",
    "SearchResult",
    "UpsertResult",
    "Stats",
]


