from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..config import VectorDBConfig
from ..errors import ConfigError, DimensionMismatchError
from ..interfaces import (
    VectorRecord,
    SearchQuery,
    SearchResult,
    UpsertResult,
    Stats,
)
from ..utils import get_logger


class BaseAdapter:
    """Adapter base class defining lifecycle and contract.

    This class provides minimal argument validation hooks and defines the
    synchronous client contract. Subclasses should implement provider-specific
    details. In this stage, all methods intentionally raise NotImplementedError.
    """

    def __init__(self, config: VectorDBConfig) -> None:
        self._config = config
        self._validate_basic_config()

    # ---- Capability flags --------------------------------------------------
    def supports_text_search(self) -> bool:
        """Return whether the adapter natively supports text-only search.

        Notes
        -----
        - Default returns False. Adapters may override when the backend
          implements near-text or keyword text search without requiring
          client-side embeddings.
        - Service layer may use this to prefer server-side text search paths
          when available.

        Returns
        -------
        bool
            True if native text search is supported; otherwise False.
        """
        return False

    def supports_server_embedding(self) -> bool:
        """Return whether the adapter/back-end performs server-side embeddings.

        Notes
        -----
        - Default returns False. Adapters may override when the backend is
          configured with server vectorizers (e.g., Weaviate with modules).
        - Service layer may use this to decide whether to generate vectors
          client-side or rely on the backend during write/search.

        Returns
        -------
        bool
            True if server-side embedding is supported; otherwise False.
        """
        return False

    # ---- Validation hooks -------------------------------------------------
    def _validate_basic_config(self) -> None:
        provider = (self._config.provider or "").lower()
        if provider not in {"chroma", "pinecone", "weaviate"}:
            raise ConfigError(f"Unsupported provider: {self._config.provider}")
        if self._config.timeout_ms is not None and int(self._config.timeout_ms) <= 0:
            raise ConfigError("timeout_ms must be positive")
        if self._config.retries is not None and int(self._config.retries) < 0:
            raise ConfigError("retries must be >= 0")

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
        self._validate_upsert_texts(ids, texts, metadata)
        raise NotImplementedError("upsert_texts() is not implemented in the skeleton")

    def delete(self, ids: List[str]) -> int:
        """Delete records by ids and return the number of deleted records.

        Skeleton implementation validates input and returns 0 without
        contacting any backend. This enables upstream wiring without
        raising NotImplementedError.

        Parameters
        ----------
        ids: List[str]
            List of non-empty id strings to delete.

        Returns
        -------
        int
            The number of deleted records (always 0 in the skeleton).
        """
        if not isinstance(ids, list) or not all(isinstance(x, str) and x for x in ids):
            raise ValueError("ids must be a list of non-empty strings")
        return 0

    def delete_by_filter(self, metadata_filter: Dict[str, Any]) -> int:
        """Delete records by metadata filter and return the number deleted.

        Skeleton implementation validates input and returns 0 as a no-op.

        Parameters
        ----------
        metadata_filter: Dict[str, Any]
            Unified filter DSL (skeleton accepts any dict).

        Returns
        -------
        int
            The number of deleted records (always 0 in the skeleton).
        """
        if not isinstance(metadata_filter, dict):
            raise ValueError("metadata_filter must be a dict")
        return 0

    def search(self, query: SearchQuery) -> List[SearchResult]:
        if not isinstance(query, SearchQuery):
            raise ValueError("query must be a SearchQuery instance")
        raise NotImplementedError("search() is not implemented in the skeleton")

    def ttl_cleanup(self) -> int:
        """Perform TTL-based cleanup and return number of deleted records.

        This skeleton implementation does not contact any backend and simply
        returns 0 as a no-op placeholder so that upstream service and CLI can
        be wired incrementally without raising NotImplementedError.

        Returns
        -------
        int
            The number of deleted records (always 0 in the skeleton).
        """
        return 0

    def stats(self) -> Stats:
        """Return minimal statistics for the current index.

        This skeleton implementation does not contact any backend; it returns a
        placeholder structure that complies with the public `Stats` schema so
        that upstream service and CLI layers can be wired incrementally.

        Returns
        -------
        Stats
            Minimal stats including provider, zero vectors, and no size.
        """
        from time import time

        logger = get_logger(__name__)

        start = time()
        # Minimal, backend-agnostic stats
        result = Stats(
            vectors=0,
            index_size_bytes=None,
            elapsed_ms=int((time() - start) * 1000),
            provider=str(self._config.provider),
        )
        try:
            logger.info(
                "stats",
                extra={
                    "event": "stats",
                    "provider": str(self._config.provider),
                    "index": getattr(self._config, "index_name", None),
                    "elapsed_ms": result.elapsed_ms,
                    "vectors": result.vectors,
                },
            )
        except Exception:
            # Logging must never break the path
            pass
        return result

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
            if r.metadata is not None and not isinstance(r.metadata, dict):
                raise ValueError("record.metadata must be a dict if provided")
        expected_dim = self._get_expected_dimension()
        if expected_dim is None:
            return
        for r in records:
            if r.vector is not None and len(r.vector) != int(expected_dim):
                raise DimensionMismatchError(
                    f"vector dimension {len(r.vector)} != expected {expected_dim}"
                )

    def _validate_upsert_texts(
        self,
        ids: List[str],
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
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
        # metadata consistency validation (length and item types)
        if metadata is not None:
            if not isinstance(metadata, list):
                raise ValueError("metadata must be a list of dicts if provided")
            if len(metadata) != len(ids):
                raise ValueError("metadata length must match ids/texts length")
            for item in metadata:
                if not isinstance(item, dict):
                    raise ValueError("each metadata item must be a dict")

    def _get_expected_dimension(self) -> Optional[int]:
        """Resolve expected vector dimension from configuration.

        Preference order: embedding.dimension > dimension; returns None if absent.

        Returns
        -------
        Optional[int]
            The expected vector dimension, or None if not configured.
        """
        embedding = getattr(self._config, "embedding", None)
        if embedding is not None and getattr(embedding, "dimension", None) is not None:
            return int(embedding.dimension)  # type: ignore[arg-type]
        if getattr(self._config, "dimension", None) is not None:
            return int(self._config.dimension)  # type: ignore[arg-type]
        return None


__all__ = ["BaseAdapter"]


