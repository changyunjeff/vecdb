from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import BaseAdapter
from ..config import VectorDBConfig
from .. import utils
from ..interfaces import VectorRecord, UpsertResult, SearchQuery, SearchResult, Stats


class WeaviateAdapter(BaseAdapter):
    """Minimal Weaviate adapter (no external dependency required yet).

    Notes
    -----
    - No SDK import at this stage to respect dependency whitelist.
    - Provides config resolution helpers and wires the unified filter DSL
      mapping for delete-by-filter flows so upper layers can validate
      mapping behavior without contacting a backend.
    - Other contract methods intentionally remain no-op or inherited skeletons.
    """

    def __init__(self, config: VectorDBConfig) -> None:  # type: ignore[override]
        super().__init__(config)
        self._class_name: str = self._resolve_class_name()

    # ---- Config helpers ---------------------------------------------------
    def _resolve_class_name(self) -> str:
        extras = self._config.extras or {}
        if isinstance(extras, dict):
            weaviate_cfg = extras.get("weaviate", {}) if isinstance(extras.get("weaviate", {}), dict) else {}
            # Prefer explicit extras.class_name, then extras.weaviate.class_name, else index_name
            if isinstance(extras.get("class_name"), str) and extras.get("class_name"):
                return str(extras["class_name"])
            if isinstance(weaviate_cfg.get("class_name"), str) and weaviate_cfg.get("class_name"):
                return str(weaviate_cfg["class_name"])
        return str(self._config.index_name)

    # ---- Contract method (selective override) -----------------------------
    def delete_by_filter(self, metadata_filter: Dict[str, Any]) -> int:  # type: ignore[override]
        """Map unified DSL to Weaviate GraphQL where and perform no-op delete.

        This override exists to ensure the DSL→Weaviate mapping is exercised
        in unit tests. No backend call is performed at this stage; 0 is
        returned to indicate unknown affected count.

        Parameters
        ----------
        metadata_filter: Dict[str, Any]
            Unified filter DSL to convert into Weaviate GraphQL ``where``.

        Returns
        -------
        int
            Always 0 in this minimal implementation.
        """
        if not isinstance(metadata_filter, dict):
            raise ValueError("metadata_filter must be a dict")
        # Exercise mapping for validation and parity with other adapters
        _ = utils.map_filter_dsl(str(self._config.provider), metadata_filter)
        return 0

    # ---- Lifecycle (minimal no-op overrides) -----------------------------
    def initialize(self) -> None:  # type: ignore[override]
        """Initialize client resources.

        Minimal implementation performs no I/O to respect dependency whitelist.
        """
        return None

    def create_or_open_index(self) -> None:  # type: ignore[override]
        """Create or open the target class/index.

        Minimal implementation is a no-op until SDK integration is introduced.
        """
        return None

    def drop_index(self) -> None:  # type: ignore[override]
        """Drop the target class/index if exists.

        Minimal implementation is a no-op at this stage.
        """
        return None

    def optimize_index(self) -> None:  # type: ignore[override]
        """Optimize the index (no-op for Weaviate minimal)."""
        return None

    # ---- Write APIs (minimal no-op) ---------------------------------------
    def upsert(self, records: List[VectorRecord]) -> UpsertResult:  # type: ignore[override]
        """Validate inputs and return a no-op upsert result.

        This minimal implementation performs no backend I/O and simply returns
        counts suitable for upstream wiring and tests.
        """
        super()._validate_upsert_records(records)
        from time import time

        start = time()
        elapsed_ms = int((time() - start) * 1000)
        return UpsertResult(inserted=len(records), updated=0, failed=0, elapsed_ms=elapsed_ms)

    def upsert_texts(
        self,
        ids: List[str],
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        version: Optional[int] = None,
    ) -> UpsertResult:  # type: ignore[override]
        """Validate inputs and return a no-op upsert_texts result.

        No backend I/O is performed in this minimal implementation.
        """
        super()._validate_upsert_texts(ids, texts, metadata)
        from time import time

        start = time()
        elapsed_ms = int((time() - start) * 1000)
        return UpsertResult(inserted=len(ids), updated=0, failed=0, elapsed_ms=elapsed_ms)

    # ---- Read APIs (minimal no-op) ----------------------------------------
    def search(self, query: SearchQuery) -> List[SearchResult]:  # type: ignore[override]
        """Perform a minimal no-op search that returns zero results.

        Parameters
        ----------
        query: SearchQuery
            Unified search query. This minimal implementation accepts either
            ``query_text`` or ``query_vector`` (or both) along with optional
            ``metadata_filter`` and ``search_params``. No backend request is
            performed at this stage.

        Returns
        -------
        List[SearchResult]
            Always an empty list in this minimal implementation.
        """
        if not isinstance(query, SearchQuery):
            raise ValueError("query must be a SearchQuery instance")
        # Exercise filter mapping if provided to keep parity with other adapters
        if isinstance(query.metadata_filter, dict):
            _ = utils.map_filter_dsl(str(self._config.provider), query.metadata_filter)
        # Intentionally do not enforce additional constraints here; service
        # and higher layers perform request/ENV/config resolution and bounds.
        return []


__all__ = ["WeaviateAdapter"]

