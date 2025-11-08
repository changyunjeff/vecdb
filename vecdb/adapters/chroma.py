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
from ..embeddings.provider import create_embedding_provider
from ..utils import get_logger, chunk_texts_for_upsert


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
        import inspect
        start = time()
        ids: List[str] = []
        documents: List[str] = []
        embeddings_from_records: List[Optional[List[float]]] = []
        metadatas: List[Dict[str, Any]] = []

        # Collect parallel lists. Chroma accepts None for documents/embeddings if not provided.
        for r in records:
            ids.append(r.id)
            if r.text is not None:
                documents.append(r.text)
            # Keep place-aligned embeddings; may be filled by record vector or later by provider
            if r.vector is not None:
                embeddings_from_records.append(list(r.vector))
            else:
                embeddings_from_records.append(None)
            md: Dict[str, Any] = dict(r.metadata or {})
            if r.version is not None:
                try:
                    md.setdefault("vector_version", int(r.version))
                except Exception:
                    md["vector_version"] = r.version
            metadatas.append(md)

        # Attempt auto-embedding for records that have text but no vector when provider is configured
        provider = create_embedding_provider(self._config)
        if provider is not None:
            # Determine indices needing embeddings
            texts_to_embed: List[str] = []
            embed_indices: List[int] = []
            for idx, r in enumerate(records):
                if embeddings_from_records[idx] is None and r.text is not None:
                    texts_to_embed.append(r.text)
                    embed_indices.append(idx)
            if texts_to_embed:
                embeds = provider.encode_texts(texts_to_embed)
                # Dimension enforcement when configured
                expected = self._get_expected_dimension()
                if expected is not None and embeds and len(embeds[0]) != int(expected):
                    from ..errors import DimensionMismatchError
                    raise DimensionMismatchError(
                        f"embedding dimension {len(embeds[0])} != expected {expected}"
                    )
                # Fill embeddings for corresponding indices
                for local_i, global_i in enumerate(embed_indices):
                    embeddings_from_records[global_i] = list(embeds[local_i])

        # Prepare final call args: pass embeddings only if we have a full list (no Nones)
        have_full_embeddings = all(e is not None for e in embeddings_from_records) and len(embeddings_from_records) == len(ids)
        final_embeddings: Optional[List[List[float]]] = None
        if have_full_embeddings:
            # type: ignore[assignment]
            final_embeddings = [list(e) for e in embeddings_from_records if e is not None]

        # Normalize empty lists to None to avoid SDK argument mismatch
        docs_arg = documents if any(documents) else None
        embeds_arg = final_embeddings if final_embeddings is not None else None
        metas_arg = metadatas if any(metadatas) else None

        # Some Chroma versions require explicit 'embeddings' kw; detect safely and fallback
        upsert_fn = getattr(col, "upsert")
        sig = None
        try:
            sig = inspect.signature(upsert_fn)
        except Exception:
            sig = None
        if embeds_arg is not None and sig is not None and any(p.name == "embeddings" for p in sig.parameters.values()):
            col.upsert(ids=ids, documents=docs_arg, embeddings=embeds_arg, metadatas=metas_arg)
        else:
            # Best-effort: attempt with embeddings; if it fails (due to version), retry without embeddings
            if embeds_arg is not None:
                try:
                    col.upsert(ids=ids, documents=docs_arg, embeddings=embeds_arg, metadatas=metas_arg)  # type: ignore[call-arg]
                except Exception:
                    col.upsert(ids=ids, documents=docs_arg, metadatas=metas_arg)
            else:
                col.upsert(ids=ids, documents=docs_arg, metadatas=metas_arg)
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
        # Apply chunking expansion before proceeding
        try:
            ids, texts, metadata = chunk_texts_for_upsert(ids, texts, metadata, self._config)
        except Exception:
            # Do not fail hard on chunking errors; fall back to original
            pass
        # Inject vector_version into metadata when provided
        if version is not None:
            metas = metadata if metadata is not None else [{} for _ in ids]
            for m in metas:
                try:
                    m.setdefault("vector_version", int(version))
                except Exception:
                    m["vector_version"] = version
            metadata = metas
        col = self._ensure_collection()
        from time import time
        import inspect

        start = time()
        provider = create_embedding_provider(self._config)
        metas_arg = metadata if metadata is not None else None
        if provider is not None:
            embeds = provider.encode_texts(texts)
            expected = self._get_expected_dimension()
            if expected is not None and embeds and len(embeds[0]) != int(expected):
                from ..errors import DimensionMismatchError

                raise DimensionMismatchError(
                    f"embedding dimension {len(embeds[0])} != expected {expected}"
                )
            # Some Chroma versions require explicit 'embeddings' kw, others accept it; detect safely.
            upsert_fn = getattr(col, "upsert")
            sig = None
            try:
                sig = inspect.signature(upsert_fn)
            except Exception:
                sig = None
            if sig is not None and any(p.name == "embeddings" for p in sig.parameters.values()):
                col.upsert(ids=ids, documents=texts, embeddings=embeds, metadatas=metas_arg)
            else:
                # Best-effort: attempt with embeddings; if it fails, fall back without embeddings
                try:
                    col.upsert(ids=ids, documents=texts, embeddings=embeds, metadatas=metas_arg)  # type: ignore[call-arg]
                except Exception:
                    col.upsert(ids=ids, documents=texts, metadatas=metas_arg)
        else:
            # No embedding configured: store documents only (vector search requires embeddings)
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
        # Vector-first, with optional local embedding when only text is provided.
        logger = get_logger(__name__)
        from time import time

        start = time()
        has_vec = query.query_vector is not None
        has_text = isinstance(query.query_text, str) and bool((query.query_text or "").strip())

        # If no query_vector but we have text, attempt to obtain a local embedding via provider.
        final_vector: Optional[List[float]] = None
        if query.query_vector is not None:
            final_vector = list(query.query_vector)
        elif has_text:
            try:
                provider = create_embedding_provider(self._config)
            except Exception:
                provider = None
            if provider is not None:
                try:
                    embeds = provider.encode_texts([str(query.query_text)])
                    if embeds and isinstance(embeds[0], list):
                        expected = self._get_expected_dimension()
                        if expected is not None and len(embeds[0]) != int(expected):
                            from ..errors import DimensionMismatchError

                            raise DimensionMismatchError(
                                f"embedding dimension {len(embeds[0])} != expected {expected}"
                            )
                        final_vector = list(embeds[0])
                except Exception:
                    final_vector = None

        if final_vector is None:
            # early return with structured log
            elapsed_ms = int((time() - start) * 1000)
            try:
                logger.info(
                    "search",
                    extra={
                        "event": "search",
                        "provider": "chroma",
                        "index": self._collection_name,
                        "has_vector": has_vec,
                        "has_text": has_text,
                        "top_k": int(query.top_k),
                        "filter_present": isinstance(query.metadata_filter, dict),
                        "elapsed_ms": elapsed_ms,
                        "result_count": 0,
                    },
                )
            except Exception:
                pass
            return []
        col = self._ensure_collection()
        include = ["distances", "metadatas", "documents"]
        where = None
        if isinstance(query.metadata_filter, dict):
            where = utils.map_filter_dsl(str(self._config.provider), query.metadata_filter)
        res = col.query(query_embeddings=[list(final_vector)], n_results=int(query.top_k), where=where, include=include)
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]

        hits: List[SearchResult] = []
        for i, id_ in enumerate(ids):
            try:
                dist = float(dists[i]) if i < len(dists) else 0.0
                # Inverse mapping: monotonic decreasing, bounded (0,1]
                if dist < 0.0:
                    dist = 0.0
                sim = 1.0 / (1.0 + dist)
            except Exception:
                sim = 0.0
            meta = metas[i] if i < len(metas) and isinstance(metas[i], dict) else {}
            doc = docs[i] if i < len(docs) and isinstance(docs[i], str) else None
            hits.append(SearchResult(id=str(id_), similarity_score=float(sim), metadata=meta, raw_content=doc))
        try:
            elapsed_ms = int((time() - start) * 1000)
            logger.info(
                "search",
                extra={
                    "event": "search",
                    "provider": "chroma",
                    "index": self._collection_name,
                    "has_vector": has_vec,
                    "has_text": has_text,
                    "top_k": int(query.top_k),
                    "filter_present": isinstance(query.metadata_filter, dict),
                    "elapsed_ms": elapsed_ms,
                    "result_count": len(hits),
                },
            )
        except Exception:
            pass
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


