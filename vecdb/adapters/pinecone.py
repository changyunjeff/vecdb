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
            raise ConfigError("pinecone client is required for PineconeAdapter. Please install 'pinecone' package.") from exc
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
        pc = self._ensure_client()
        name = self._config.index_name
        # 1) Determine whether index exists
        exists = False
        try:
            listing = pc.list_indexes()
            # Support multiple return shapes across SDK versions
            if hasattr(listing, "names") and callable(getattr(listing, "names")):
                exists = name in set(listing.names())
            elif isinstance(listing, list):
                # list of str or list of dict-like
                try:
                    exists = name in set(str(x) for x in listing)
                except Exception:
                    try:
                        exists = any((getattr(x, "name", None) or getattr(x, "id", None) or getattr(x, "index", None)) == name for x in listing)  # type: ignore[attr-defined]
                    except Exception:
                        exists = False
        except Exception as exc:  # noqa: BLE001
            # Fall back to probing Index handle
            try:
                _ = pc.Index(name)
                exists = True
            except Exception:
                exists = False

        if not exists:
            # 2) Create index via SDK
            dim = self._get_expected_dimension()
            if dim is None or int(dim) <= 0:
                raise ConfigError("dimension is required to create a Pinecone index")
            metric = (self._config.metric or "cosine")

            # Try to build ServerlessSpec from extras.pinecone first, fallback to environment parsing
            spec_obj = None
            try:
                pinecone = self._import_pinecone()
                ServerlessSpec = getattr(pinecone, "ServerlessSpec", None)
                if ServerlessSpec is not None:
                    # 1) extras.pinecone support
                    extras = getattr(self._config, "extras", {}) or {}
                    cloud: Optional[str] = None
                    region: Optional[str] = None
                    if isinstance(extras, dict):
                        pinecone_extras = extras.get("pinecone", {}) or {}
                        if isinstance(pinecone_extras, dict):
                            cloud = pinecone_extras.get("cloud") or cloud
                            region = pinecone_extras.get("region") or region
                    if cloud and region:
                        spec_obj = ServerlessSpec(cloud=str(cloud), region=str(region))
                    else:
                        # 2) fallback: parse environment string like "aws-us-east-1" or "us-east-1-aws"
                        import os as _os

                        env_value = (
                            self._config.environment
                            or _os.getenv("PINECONE_ENVIRONMENT")
                            or _os.getenv("pinecone_environment")
                            or ""
                        )
                        token = env_value.replace("/", "-").replace("_", "-").strip("-")
                        parts = [p for p in token.split("-") if p]
                        if len(parts) >= 3:
                            if parts[0] in {"aws", "gcp", "azure"}:
                                cloud = parts[0]
                                region = "-".join(parts[1:])
                            else:
                                cloud = parts[-1]
                                region = "-".join(parts[:-1])
                        elif len(parts) == 2 and parts[0] in {"aws", "gcp", "azure"}:
                            cloud, region = parts[0], parts[1]
                        if cloud and region:
                            spec_obj = ServerlessSpec(cloud=str(cloud), region=str(region))
            except Exception:
                spec_obj = None

            try:
                if spec_obj is not None:
                    pc.create_index(name=name, dimension=int(dim), metric=str(metric), spec=spec_obj)
                else:
                    # Some deployments may allow default project-level spec; attempt and surface errors clearly.
                    pc.create_index(name=name, dimension=int(dim), metric=str(metric))
            except Exception as exc:  # noqa: BLE001
                hint = (
                    " (provide cloud/region via config.extras.pinecone or environment like "
                    "'aws-us-east-1' via config.environment / ENV PINECONE_ENVIRONMENT)"
                )
                raise VectorDBError(f"Failed to create Pinecone index '{name}': {exc}{hint}") from exc

        # 3) Open handle after ensuring existence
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
        # Auto-embedding support: if a record provides text but not vector and we have a provider,
        # generate vectors; always preserve original text into metadata.text.
        provider = create_embedding_provider(self._config)
        # Prepare to batch-embed texts that need vectors
        texts_to_embed: List[str] = []
        embed_indices: List[int] = []
        existing_vectors: List[Optional[List[float]]] = []
        for idx, r in enumerate(records):
            if r.vector is not None:
                existing_vectors.append(list(r.vector))
            else:
                existing_vectors.append(None)
                if provider is not None and r.text is not None:
                    texts_to_embed.append(r.text)
                    embed_indices.append(idx)
        if provider is not None and texts_to_embed:
            embeds = provider.encode_texts(texts_to_embed)
            expected = self._get_expected_dimension()
            if expected is not None and embeds and len(embeds[0]) != int(expected):
                from ..errors import DimensionMismatchError
                raise DimensionMismatchError(
                    f"embedding dimension {len(embeds[0])} != expected {expected}"
                )
            for local_i, global_i in enumerate(embed_indices):
                existing_vectors[global_i] = list(embeds[local_i])
        # Build vectors payload
        vectors: List[Dict[str, Any]] = []
        for idx, r in enumerate(records):
            item: Dict[str, Any] = {"id": r.id}
            vec = existing_vectors[idx]
            if vec is not None:
                item["values"] = vec
            md = dict(r.metadata or {})
            # Respect metadata nesting policy (flatten when disallowed to fit Pinecone constraints)
            try:
                allow_nested = bool((getattr(self._config, "extras", {}) or {}).get("metadata", {}).get("allow_nested", False))
            except Exception:
                allow_nested = False
            if md and not allow_nested:
                try:
                    from .. import utils as _utils

                    md = _utils.flatten_metadata(md)
                except Exception:
                    # Best-effort: keep original metadata on flattening failure
                    md = dict(md)
            if r.version is not None:
                try:
                    md.setdefault("vector_version", int(r.version))
                except Exception:
                    md["vector_version"] = r.version
            if r.text is not None:
                md.setdefault("text", r.text)
            if md:
                item["metadata"] = md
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
        super()._validate_upsert_texts(ids, texts, metadata)
        # Apply chunking expansion before proceeding
        try:
            ids, texts, metadata = chunk_texts_for_upsert(ids, texts, metadata, self._config)
        except Exception:
            # Best-effort: ignore chunking errors
            pass
        index = self._ensure_index()
        namespace = self._config.namespace
        # Prefer local embedding when configured; otherwise fall back to metadata-only
        provider = create_embedding_provider(self._config)
        vectors: List[Dict[str, Any]] = []
        if provider is not None:
            embeds = provider.encode_texts(texts)
            expected = self._get_expected_dimension()
            # If expected dimension is configured, enforce consistency
            if expected is not None and embeds and len(embeds[0]) != int(expected):
                from ..errors import DimensionMismatchError

                raise DimensionMismatchError(
                    f"embedding dimension {len(embeds[0])} != expected {expected}"
                )
            metas = metadata if metadata is not None else [{} for _ in ids]
            try:
                allow_nested = bool((getattr(self._config, "extras", {}) or {}).get("metadata", {}).get("allow_nested", False))
            except Exception:
                allow_nested = False
            if version is not None:
                for m in metas:
                    try:
                        m.setdefault("vector_version", int(version))
                    except Exception:
                        m["vector_version"] = version
            for i, t, vec in zip(ids, texts, embeds):
                md = dict(metas.pop(0) if metas else {})
                if md and not allow_nested:
                    try:
                        from .. import utils as _utils

                        md = _utils.flatten_metadata(md)
                    except Exception:
                        md = dict(md)
                md.setdefault("text", t)
                vectors.append({"id": i, "values": list(vec), "metadata": md})
        else:
            # No embedding configured: store metadata+text only (search will not work without vectors)
            metas = metadata if metadata is not None else [{} for _ in ids]
            try:
                allow_nested = bool((getattr(self._config, "extras", {}) or {}).get("metadata", {}).get("allow_nested", False))
            except Exception:
                allow_nested = False
            if version is not None:
                for m in metas:
                    try:
                        m.setdefault("vector_version", int(version))
                    except Exception:
                        m["vector_version"] = version
            for i, t in zip(ids, texts):
                md = dict(metas.pop(0) if metas else {})
                if md and not allow_nested:
                    try:
                        from .. import utils as _utils

                        md = _utils.flatten_metadata(md)
                    except Exception:
                        md = dict(md)
                md.setdefault("text", t)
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
        logger = get_logger(__name__)
        from time import time

        start = time()
        has_vec = query.query_vector is not None
        has_text = isinstance(query.query_text, str) and bool((query.query_text or "").strip())
        # If no query_vector is provided but we have query_text, attempt local embedding to obtain a vector.
        local_vector = None
        if query.query_vector is None and has_text:
            provider = create_embedding_provider(self._config)
            if provider is not None:
                embeds = provider.encode_texts([str(query.query_text)])
                if embeds and isinstance(embeds[0], list):
                    expected = self._get_expected_dimension()
                    if expected is not None and len(embeds[0]) != int(expected):
                        from ..errors import DimensionMismatchError

                        raise DimensionMismatchError(
                            f"embedding dimension {len(embeds[0])} != expected {expected}"
                        )
                    local_vector = list(embeds[0])
            # If provider is unavailable, keep local_vector as None and fall through to early return.
        # Decide final vector to use
        final_vector = list(query.query_vector) if query.query_vector is not None else local_vector
        if final_vector is None:
            # early return with structured log
            elapsed_ms = int((time() - start) * 1000)
            try:
                logger.info(
                    "search",
                    extra={
                        "event": "search",
                        "provider": "pinecone",
                        "index": self._config.index_name,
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
        index = self._ensure_index()
        include_metadata = True
        flt = None
        if isinstance(query.metadata_filter, dict):
            flt = utils.map_filter_dsl(str(self._config.provider), query.metadata_filter)
        res = index.query(
            vector=final_vector,
            top_k=int(query.top_k),
            namespace=self._config.namespace,
            filter=flt,
            include_metadata=include_metadata,
        )
        # Normalize SDK responses across versions (dict vs. object)
        matches = []
        if isinstance(res, dict):
            matches = res.get("matches", [])  # type: ignore[assignment]
        else:
            obj_matches = getattr(res, "matches", None)
            if obj_matches is None:
                getter = getattr(res, "get", None)
                if callable(getter):
                    try:
                        obj_matches = getter("matches")  # type: ignore[misc]
                    except Exception:
                        obj_matches = None
            if obj_matches is None:
                to_dict = getattr(res, "to_dict", None)
                if callable(to_dict):
                    try:
                        d = to_dict()
                        if isinstance(d, dict):
                            obj_matches = d.get("matches")
                    except Exception:
                        obj_matches = None
            if obj_matches is None and hasattr(res, "__getitem__"):
                try:
                    obj_matches = res["matches"]  # type: ignore[index]
                except Exception:
                    obj_matches = None
            if obj_matches is not None:
                matches = obj_matches  # type: ignore[assignment]
        hits: List[SearchResult] = []
        for m in matches:  # type: ignore[assignment]
            # Support both dict and object-shaped match items
            if isinstance(m, dict):
                mid = str(m.get("id"))
                score_raw = m.get("score", 0.0)
                meta = m.get("metadata") or {}
            else:
                mid = str(getattr(m, "id", ""))
                score_raw = getattr(m, "score", 0.0)
                meta = getattr(m, "metadata", {}) or {}
            score = float(score_raw) if isinstance(score_raw, (int, float)) else 0.0
            # ReLU: ensure non-negative, preserve upper tail
            if score < 0.0:
                score = 0.0
            # Pinecone cosine score is similarity (higher is better)
            hits.append(SearchResult(id=mid, similarity_score=score, metadata=meta, raw_content=(meta or {}).get("text")))
        # 保持后端返回顺序，避免人为重排影响测试与期望行为
        try:
            elapsed_ms = int((time() - start) * 1000)
            logger.info(
                "search",
                extra={
                    "event": "search",
                    "provider": "pinecone",
                    "index": self._config.index_name,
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
            # Normalize dict vs. object-shaped stats
            if isinstance(data, dict):
                total = int(data.get("total_vector_count") or 0)
                if total == 0:
                    ns = data.get("namespaces") or {}
                    if isinstance(ns, dict):
                        try:
                            total = sum(int(v.get("vector_count") or 0) for v in ns.values() if isinstance(v, dict))
                        except Exception:
                            total = 0
            else:
                # Object path
                try:
                    tvc = getattr(data, "total_vector_count", None)
                    if tvc is not None:
                        total = int(tvc)
                    if total == 0:
                        ns = getattr(data, "namespaces", None)
                        if isinstance(ns, dict):
                            try:
                                agg = 0
                                for v in ns.values():
                                    if isinstance(v, dict):
                                        agg += int(v.get("vector_count") or 0)
                                    else:
                                        agg += int(getattr(v, "vector_count", 0))
                                total = agg
                            except Exception:
                                total = 0
                    if total == 0:
                        to_dict = getattr(data, "to_dict", None)
                        if callable(to_dict):
                            try:
                                d = to_dict()
                                if isinstance(d, dict):
                                    total = int(d.get("total_vector_count") or 0)
                                    if total == 0:
                                        ns = d.get("namespaces") or {}
                                        if isinstance(ns, dict):
                                            total = sum(
                                                int(v.get("vector_count") or 0) for v in ns.values() if isinstance(v, dict)
                                            )
                            except Exception:
                                total = total
                except Exception:
                    total = 0
            elapsed_ms = int((time() - start) * 1000)
            return Stats(vectors=total, index_size_bytes=None, elapsed_ms=elapsed_ms, provider=str(self._config.provider))
        except ConfigError:
            return super().stats()
        except Exception:
            return super().stats()


__all__ = ["PineconeAdapter"]


