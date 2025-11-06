from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import BaseAdapter
from .. import utils
from ..config import VectorDBConfig
from ..errors import ConfigError, VectorDBError
from ..interfaces import (
    VectorRecord,
    SearchQuery,
    SearchResult,
    UpsertResult,
    Stats,
)


class PineconeAdapter(BaseAdapter):
    """Minimal Pinecone adapter with lazy import and graceful fallbacks.

    This implementation targets pinecone-client>=5.x and provides:
    - stats(): describe_index_stats() best-effort
    - ttl_cleanup(): delete(filter={expire_at_ts <= now}) best-effort
    - upsert()/search()/delete() parity for core operations
    """

    def __init__(self, config: VectorDBConfig) -> None:  # type: ignore[override]
        super().__init__(config)
        self._pc = None
        self._index = None

    # ---- Lazy backend helpers --------------------------------------------
    def _import_pinecone(self):
        try:
            import pinecone  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise ConfigError("pinecone-client is required for PineconeAdapter. Please install 'pinecone-client'.") from exc
        return pinecone

    def _ensure_client(self):
        if self._pc is not None:
            return self._pc
        pinecone = self._import_pinecone()
        import os

        api_key = self._config.api_key or os.getenv("PINECONE_API_KEY") or os.getenv("pinecone_api_key")
        try:
            self._pc = pinecone.Pinecone(api_key=api_key) if api_key else pinecone.Pinecone()
        except Exception as exc:  # noqa: BLE001
            raise ConfigError(f"Failed to initialize Pinecone client: {exc}") from exc
        return self._pc

    def _ensure_index(self):
        if self._index is not None:
            return self._index
        pc = self._ensure_client()
        try:
            self._index = pc.Index(self._config.index_name)
        except Exception as exc:  # noqa: BLE001
            # Keep error class consistent with provider errors
            raise VectorDBError(str(exc)) from exc
        return self._index

    # ---- Contract methods -------------------------------------------------
    def initialize(self) -> None:  # type: ignore[override]
        _ = self._ensure_client()

    def create_or_open_index(self) -> None:  # type: ignore[override]
        # Minimal: assume index exists; creation requires spec/dimension and is out-of-scope here
        _ = self._ensure_index()

    def drop_index(self) -> None:  # type: ignore[override]
        pc = self._ensure_client()
        try:
            pc.delete_index(self._config.index_name)
        except Exception:
            # Best-effort: ignore errors to keep parity with minimal flow
            pass
        finally:
            self._index = None

    def optimize_index(self) -> None:  # type: ignore[override]
        return None

    def upsert(self, records: List[VectorRecord]) -> UpsertResult:  # type: ignore[override]
        super()._validate_upsert_records(records)
        index = self._ensure_index()
        namespace = self._config.namespace
        vectors: List[Dict[str, Any]] = []
        for r in records:
            vec = None if r.vector is None else list(r.vector)
            item: Dict[str, Any] = {"id": r.id}
            if vec is not None:
                item["values"] = vec
            if r.metadata is not None:
                item["metadata"] = r.metadata
            vectors.append(item)
        from time import time

        start = time()
        index.upsert(vectors=vectors, namespace=namespace)
        elapsed_ms = int((time() - start) * 1000)
        return UpsertResult(inserted=len(records), updated=0, failed=0, elapsed_ms=elapsed_ms)

    def upsert_texts(
        self,
        ids: List[str],
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        version: Optional[int] = None,
    ) -> UpsertResult:  # type: ignore[override]
        # Pinecone doesn't embed; caller should provide vectors upstream. Here we store metadata+text if needed
        super()._validate_upsert_texts(ids, texts, metadata)
        index = self._ensure_index()
        namespace = self._config.namespace
        metas = metadata if metadata is not None else [{} for _ in ids]
        vectors = []
        for i, t in zip(ids, texts):
            md = metas.pop(0) if metas else {}
            # Optionally include raw text into metadata for downstream rerank; keep field name conservative
            md = dict(md)
            if "text" not in md:
                md["text"] = t
            vectors.append({"id": i, "metadata": md})
        from time import time

        start = time()
        index.upsert(vectors=vectors, namespace=namespace)
        elapsed_ms = int((time() - start) * 1000)
        return UpsertResult(inserted=len(ids), updated=0, failed=0, elapsed_ms=elapsed_ms)

    def delete(self, ids: List[str]) -> int:  # type: ignore[override]
        if not isinstance(ids, list) or not all(isinstance(x, str) and x for x in ids):
            raise ValueError("ids must be a list of non-empty strings")
        index = self._ensure_index()
        try:
            index.delete(ids=ids, namespace=self._config.namespace)
            return len(ids)
        except Exception as exc:  # noqa: BLE001
            raise VectorDBError(str(exc)) from exc

    def delete_by_filter(self, metadata_filter: Dict[str, Any]) -> int:  # type: ignore[override]
        if not isinstance(metadata_filter, dict):
            raise ValueError("metadata_filter must be a dict")
        index = self._ensure_index()
        try:
            mapped = utils.map_filter_dsl(str(self._config.provider), metadata_filter)
            index.delete(filter=mapped, namespace=self._config.namespace)
            # Pinecone delete(filter=...) does not return count; return 0 conservatively
            return 0
        except Exception as exc:  # noqa: BLE001
            raise VectorDBError(str(exc)) from exc

    def search(self, query: SearchQuery) -> List[SearchResult]:  # type: ignore[override]
        if not isinstance(query, SearchQuery):
            raise ValueError("query must be a SearchQuery instance")
        if query.query_vector is None and query.query_text is not None:
            raise NotImplementedError("text search requires an embedding provider (not wired yet)")
        if query.query_vector is None:
            return []
        index = self._ensure_index()
        include_metadata = True
        flt = None
        if isinstance(query.metadata_filter, dict):
            flt = utils.map_filter_dsl(str(self._config.provider), query.metadata_filter)
        res = index.query(
            vector=list(query.query_vector),
            top_k=int(query.top_k),
            namespace=self._config.namespace,
            filter=flt,
            include_metadata=include_metadata,
        )
        matches = res.get("matches", []) if isinstance(res, dict) else []
        hits: List[SearchResult] = []
        for m in matches:
            mid = str(m.get("id"))
            score = float(m.get("score", 0.0))
            meta = m.get("metadata") or {}
            # Pinecone cosine score is similarity (higher is better)
            hits.append(SearchResult(id=mid, similarity_score=score, metadata=meta, raw_content=(meta or {}).get("text")))
        return hits

    def ttl_cleanup(self) -> int:  # type: ignore[override]
        ttl_cfg = getattr(self._config, "ttl", None)
        if ttl_cfg is None or not getattr(ttl_cfg, "enabled", False):
            return 0
        field = getattr(ttl_cfg, "field", None) or "expire_at_ts"
        index = self._ensure_index()
        try:
            import time as _t

            now_ms = int(_t.time() * 1000)
            index.delete(filter={str(field): {"$lte": now_ms}}, namespace=self._config.namespace)
            # Pinecone SDK does not return affected count for filter deletions
            return 0
        except Exception as exc:  # noqa: BLE001
            raise VectorDBError(str(exc)) from exc

    def stats(self) -> Stats:  # type: ignore[override]
        try:
            index = self._ensure_index()
            from time import time

            start = time()
            data = index.describe_index_stats()
            total = 0
            if isinstance(data, dict):
                total = int(data.get("total_vector_count") or 0)
                if total == 0:
                    # Try namespaces aggregation shape
                    ns = data.get("namespaces") or {}
                    if isinstance(ns, dict):
                        try:
                            total = sum(int(v.get("vector_count") or 0) for v in ns.values() if isinstance(v, dict))
                        except Exception:
                            total = 0
            elapsed_ms = int((time() - start) * 1000)
            return Stats(vectors=total, index_size_bytes=None, elapsed_ms=elapsed_ms, provider=str(self._config.provider))
        except ConfigError:
            return super().stats()
        except Exception:
            return super().stats()


__all__ = ["PineconeAdapter"]


