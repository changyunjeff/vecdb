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


class ChromaAdapter(BaseAdapter):
    """Chroma adapter with lazy, best-effort implementation.

    Notes
    -----
    - Imports the Chroma SDK lazily. If unavailable at runtime, methods raise
      ``ConfigError`` (a subclass of ``VectorDBError``) so callers can fall back
      to skeleton behavior without crashing.
    - Only vector-based search path is wired at this stage. Text-to-vector is
      expected to be handled by an embedding provider upstream in later phases.
    """

    def __init__(self, config: VectorDBConfig) -> None:
        super().__init__(config)
        self._collection_name: str = self._resolve_collection_name()
        self._client = None
        self._collection = None

    def _resolve_collection_name(self) -> str:
        extras = self._config.extras or {}
        if isinstance(extras, dict):
            chroma_cfg = extras.get("chroma", {}) if isinstance(extras.get("chroma", {}), dict) else {}
            if isinstance(extras.get("collection"), str) and extras.get("collection"):
                return extras["collection"]
            if isinstance(chroma_cfg.get("collection"), str) and chroma_cfg.get("collection"):
                return chroma_cfg["collection"]
        return self._config.index_name

    # ---- Lazy backend helpers --------------------------------------------
    def _import_chromadb(self):
        try:
            import chromadb  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise ConfigError("chromadb is required for ChromaAdapter. Please install 'chromadb'.") from exc
        return chromadb

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        chromadb = self._import_chromadb()
        # Resolve configuration from extras and ENV fallbacks
        import os

        extras = self._config.extras or {}
        chroma_cfg = extras.get("chroma", {}) if isinstance(extras.get("chroma", {}), dict) else {}
        host = chroma_cfg.get("host") or os.getenv("CHROMA_HOST") or os.getenv("chroma_host")
        port = chroma_cfg.get("port") or os.getenv("CHROMA_PORT") or os.getenv("chroma_port")
        ssl = chroma_cfg.get("ssl")
        if ssl is None:
            env_ssl = os.getenv("CHROMA_SSL") or os.getenv("chroma_ssl")
            if env_ssl is not None:
                ssl = str(env_ssl).lower() in {"1", "true", "yes"}
        persist_path = chroma_cfg.get("persist_path") or os.getenv("CHROMA_PERSIST_PATH") or os.getenv("chroma_persist_path")

        try:
            if host:
                self._client = chromadb.HttpClient(host=str(host), port=int(port or 8000), ssl=bool(ssl or False))
                # Best-effort connectivity check (HttpClient provides heartbeat in many versions)
                try:
                    hb = getattr(self._client, "heartbeat", None)
                    if callable(hb):
                        _ = hb()
                except Exception:
                    # Don't fail hard here; network hiccups may be transient
                    pass
            elif persist_path:
                self._client = chromadb.PersistentClient(path=str(persist_path))
            else:
                # Ephemeral/in-memory client (best effort across versions)
                try:
                    self._client = chromadb.Client()  # type: ignore[attr-defined]
                except Exception:
                    # Fallback to persistent client in current working directory
                    self._client = chromadb.PersistentClient(path="./chroma-data")
        except Exception as exc:  # noqa: BLE001
            raise ConfigError(f"Failed to initialize Chroma client: {exc}") from exc
        return self._client

    def _ensure_collection(self) -> Any:
        if self._collection is not None:
            return self._collection
        client = self._ensure_client()
        name = self._collection_name
        # embedding_function is None because embeddings are expected to be provided by caller
        self._collection = client.get_or_create_collection(name=name, embedding_function=None)
        return self._collection

    # ---- Contract methods -------------------------------------------------
    def initialize(self) -> None:  # type: ignore[override]
        # Best-effort: ensure client constructed; let import errors surface as ConfigError
        _ = self._ensure_client()

    def create_or_open_index(self) -> None:  # type: ignore[override]
        _ = self._ensure_collection()

    def drop_index(self) -> None:  # type: ignore[override]
        chromadb = self._import_chromadb()
        client = self._ensure_client()
        try:
            client.delete_collection(self._collection_name)
        finally:
            # Reset local handle regardless of outcome
            self._collection = None

    def optimize_index(self) -> None:  # type: ignore[override]
        # Chroma has no explicit optimize operation in common flows; no-op.
        return None

    def upsert(self, records: List[VectorRecord]) -> UpsertResult:  # type: ignore[override]
        super()._validate_upsert_records(records)
        col = self._ensure_collection()
        from time import time
        start = time()
        ids: List[str] = []
        documents: List[str] = []
        embeddings: List[List[float]] = []
        metadatas: List[Dict[str, Any]] = []

        # Collect parallel lists. Chroma accepts None for documents/embeddings if not provided.
        for r in records:
            ids.append(r.id)
            if r.text is not None:
                documents.append(r.text)
            if r.vector is not None:
                embeddings.append(list(r.vector))
            metadatas.append(r.metadata or {})

        # Normalize empty lists to None to avoid SDK argument mismatch
        docs_arg = documents if any(documents) else None
        embeds_arg = embeddings if any(embeddings) else None
        metas_arg = metadatas if any(metadatas) else None

        col.upsert(ids=ids, documents=docs_arg, embeddings=embeds_arg, metadatas=metas_arg)
        elapsed_ms = int((time() - start) * 1000)
        return UpsertResult(inserted=len(records), updated=0, failed=0, elapsed_ms=elapsed_ms)

    def upsert_texts(
        self,
        ids: List[str],
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        version: Optional[int] = None,
    ) -> UpsertResult:  # type: ignore[override]
        super()._validate_upsert_texts(ids, texts, metadata)
        col = self._ensure_collection()
        from time import time
        start = time()
        metas_arg = metadata if metadata is not None else None
        col.upsert(ids=ids, documents=texts, metadatas=metas_arg)
        elapsed_ms = int((time() - start) * 1000)
        return UpsertResult(inserted=len(ids), updated=0, failed=0, elapsed_ms=elapsed_ms)

    def delete(self, ids: List[str]) -> int:  # type: ignore[override]
        if not isinstance(ids, list) or not all(isinstance(x, str) and x for x in ids):
            raise ValueError("ids must be a list of non-empty strings")
        col = self._ensure_collection()
        try:
            res = col.delete(ids=ids)
            # Common SDK shapes: {"ids": [..]} or None; fall back to len(ids)
            if isinstance(res, dict) and isinstance(res.get("ids"), list):
                return len(res.get("ids", []))
            return len(ids)
        except Exception as exc:  # noqa: BLE001
            # Surface as VectorDBError subclass to match service expectations
            raise VectorDBError(str(exc)) from exc

    def delete_by_filter(self, metadata_filter: Dict[str, Any]) -> int:  # type: ignore[override]
        if not isinstance(metadata_filter, dict):
            raise ValueError("metadata_filter must be a dict")
        col = self._ensure_collection()
        try:
            mapped = utils.map_filter_dsl(str(self._config.provider), metadata_filter)
            res = col.delete(where=mapped)
            if isinstance(res, dict) and isinstance(res.get("ids"), list):
                return len(res.get("ids", []))
            # If backend doesn't return details, we can't know count cheaply; return 0 as conservative
            return 0
        except Exception as exc:  # noqa: BLE001
            raise VectorDBError(str(exc)) from exc

    def search(self, query: SearchQuery) -> List[SearchResult]:  # type: ignore[override]
        if not isinstance(query, SearchQuery):
            raise ValueError("query must be a SearchQuery instance")
        # At this stage, support only vector-based queries to avoid coupling an embedder here.
        if query.query_vector is None and query.query_text is not None:
            raise NotImplementedError("text search requires an embedding provider (not wired yet)")
        if query.query_vector is None:
            return []
        col = self._ensure_collection()
        include = ["distances", "metadatas", "documents"]
        where = None
        if isinstance(query.metadata_filter, dict):
            where = utils.map_filter_dsl(str(self._config.provider), query.metadata_filter)
        res = col.query(query_embeddings=[list(query.query_vector)], n_results=int(query.top_k), where=where, include=include)
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]

        hits: List[SearchResult] = []
        for i, id_ in enumerate(ids):
            try:
                dist = float(dists[i]) if i < len(dists) else 0.0
                # Convert distance to similarity (approx) for cosine
                sim = 1.0 - dist
            except Exception:
                sim = 0.0
            meta = metas[i] if i < len(metas) and isinstance(metas[i], dict) else {}
            doc = docs[i] if i < len(docs) and isinstance(docs[i], str) else None
            hits.append(SearchResult(id=str(id_), similarity_score=float(sim), metadata=meta, raw_content=doc))
        return hits

    def ttl_cleanup(self) -> int:  # type: ignore[override]
        # Perform TTL cleanup based on config.ttl settings. Best-effort: if no TTL
        # configured, return 0. When configured, delete where {field: {"$lte": now_ms}}.
        ttl_cfg = getattr(self._config, "ttl", None)
        if ttl_cfg is None or not getattr(ttl_cfg, "enabled", False):
            return 0
        field = getattr(ttl_cfg, "field", None) or "expire_at_ts"
        col = self._ensure_collection()
        try:
            import time as _t

            now_ms = int(_t.time() * 1000)
            res = col.delete(where={str(field): {"$lte": now_ms}})
            if isinstance(res, dict) and isinstance(res.get("ids"), list):
                return len(res.get("ids", []))
            # SDK may return None or summary; return 0 when unknown
            return 0
        except Exception as exc:  # noqa: BLE001
            # Surface as provider error so callers can decide fallback behavior
            raise VectorDBError(str(exc)) from exc

    def stats(self) -> Stats:  # type: ignore[override]
        try:
            col = self._ensure_collection()
            from time import time

            start = time()
            count = int(col.count())
            elapsed_ms = int((time() - start) * 1000)
            return Stats(vectors=count, index_size_bytes=None, elapsed_ms=elapsed_ms, provider=str(self._config.provider))
        except ConfigError:
            # SDK not installed → fall back to base minimal stats
            return super().stats()
        except Exception:
            # Any backend error → minimal stats
            return super().stats()


__all__ = ["ChromaAdapter"]


