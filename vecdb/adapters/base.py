from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..config import VectorDBConfig
from ..interfaces import (
    VectorRecord,
    SearchQuery,
    SearchResult,
    UpsertResult,
    Stats,
)


class BaseAdapter:
    """Adapter base class defining lifecycle and contract.

    This class provides minimal argument validation hooks and defines the
    synchronous client contract. Subclasses should implement provider-specific
    details. In this stage, all methods intentionally raise NotImplementedError.
    """

    def __init__(self, config: VectorDBConfig) -> None:
        self._config = config
        self._validate_basic_config()

    # ---- Validation hooks -------------------------------------------------
    def _validate_basic_config(self) -> None:
        provider = (self._config.provider or "").lower()
        if provider not in {"chroma", "pinecone", "weaviate"}:
            raise ValueError(f"Unsupported provider: {self._config.provider}")
        if self._config.timeout_ms is not None and int(self._config.timeout_ms) <= 0:
            raise ValueError("timeout_ms must be positive")
        if self._config.retries is not None and int(self._config.retries) < 0:
            raise ValueError("retries must be >= 0")

    # ---- Contract methods -------------------------------------------------
    def initialize(self) -> None:
        raise NotImplementedError("initialize() is not implemented in the skeleton")

    def create_or_open_index(self) -> None:
        raise NotImplementedError("create_or_open_index() is not implemented in the skeleton")

    def drop_index(self) -> None:
        raise NotImplementedError("drop_index() is not implemented in the skeleton")

    def optimize_index(self) -> None:
        raise NotImplementedError("optimize_index() is not implemented in the skeleton")

    def upsert(self, records: List[VectorRecord]) -> UpsertResult:
        self._validate_upsert_records(records)
        raise NotImplementedError("upsert() is not implemented in the skeleton")

    def upsert_texts(
        self,
        ids: List[str],
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        version: Optional[int] = None,
    ) -> UpsertResult:
        self._validate_upsert_texts(ids, texts)
        raise NotImplementedError("upsert_texts() is not implemented in the skeleton")

    def delete(self, ids: List[str]) -> int:
        if not isinstance(ids, list) or not all(isinstance(x, str) and x for x in ids):
            raise ValueError("ids must be a list of non-empty strings")
        raise NotImplementedError("delete() is not implemented in the skeleton")

    def delete_by_filter(self, metadata_filter: Dict[str, Any]) -> int:
        if not isinstance(metadata_filter, dict):
            raise ValueError("metadata_filter must be a dict")
        raise NotImplementedError("delete_by_filter() is not implemented in the skeleton")

    def search(self, query: SearchQuery) -> List[SearchResult]:
        if not isinstance(query, SearchQuery):
            raise ValueError("query must be a SearchQuery instance")
        raise NotImplementedError("search() is not implemented in the skeleton")

    def ttl_cleanup(self) -> int:
        raise NotImplementedError("ttl_cleanup() is not implemented in the skeleton")

    def stats(self) -> Stats:
        raise NotImplementedError("stats() is not implemented in the skeleton")

    def close(self) -> None:
        # No-op in skeleton
        return None

    # ---- Internal validators ---------------------------------------------
    def _validate_upsert_records(self, records: List[VectorRecord]) -> None:
        if not isinstance(records, list) or not records:
            raise ValueError("records must be a non-empty list of VectorRecord")
        for r in records:
            if not isinstance(r.id, str) or not r.id:
                raise ValueError("record.id must be a non-empty string")

    def _validate_upsert_texts(self, ids: List[str], texts: List[str]) -> None:
        if not isinstance(ids, list) or not isinstance(texts, list):
            raise ValueError("ids and texts must be lists")
        if len(ids) != len(texts):
            raise ValueError("ids and texts must be of the same length")
        if not ids:
            raise ValueError("ids/texts must not be empty")
        for _id, _txt in zip(ids, texts):
            if not isinstance(_id, str) or not _id:
                raise ValueError("each id must be a non-empty string")
            if not isinstance(_txt, str) or not _txt:
                raise ValueError("each text must be a non-empty string")


__all__ = ["BaseAdapter"]


