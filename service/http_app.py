from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List
import os

from fastapi import FastAPI

from vecdb import __version__
from vecdb import load_config_from_file, create_client
from vecdb.factory import create_async_client, _resolve_candidate_k, _resolve_alpha_beta_gamma
from vecdb.embeddings.provider import create_text_embedder
from vecdb.hybrid_search import Scorer, CandidateCache, make_query_key, KeywordIndex
from vecdb.metrics import with_retry, with_timeout, async_with_retry, async_with_timeout
from vecdb.errors import VectorDBError, DimensionMismatchError
from vecdb.interfaces import VectorRecord
from vecdb.utils import get_logger
from .schemas import (
    InitializeRequest,
    InitializeResponse,
    DeleteRequest,
    DeleteResponse,
    UpsertRequest,
    UpsertResponse,
    SearchRequest,
    SearchResponse,
    SearchHit,
    StatsResponse,
    IndexOpResponse,
)


app = FastAPI(title="vecdb service", version=__version__)
logger = get_logger(__name__)


def _default_config_path() -> str:
    env = os.getenv("VECDB_CONFIG")
    if env:
        return env
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "config.yaml")


# ---- Candidate cache (process-local) -------------------------------------
def _env_int(name: str, default: int) -> int:
    try:
        v = os.getenv(name) or os.getenv(name.lower())
        return int(v) if v is not None else int(default)
    except Exception:
        return int(default)


def _env_float(name: str, default: float) -> float:
    try:
        v = os.getenv(name) or os.getenv(name.lower())
        return float(v) if v is not None else float(default)
    except Exception:
        return float(default)


_CAND_CACHE = CandidateCache(
    max_entries=_env_int("VECDB_CAND_CACHE_MAX", 1024),
    ttl_seconds=_env_float("VECDB_CAND_CACHE_TTL", 30.0),
)

# ---- Keyword inverted index (process-local, optional) ----------------------
def _env_enabled(name: str, default: bool = False) -> bool:
    v = os.getenv(name) or os.getenv(name.lower())
    if v is None:
        return bool(default)
    return str(v).strip() in {"1", "true", "yes", "on"}

_KW_INDEX_ENABLED: bool = _env_enabled("VECDB_KEYWORD_INDEX", False)

def _env_stopwords(name: str) -> set[str]:
    """Parse comma/space separated stopwords list from ENV.

    Returns a lowercase set; empty if unset/invalid.
    """
    v = os.getenv(name) or os.getenv(name.lower())
    if not v:
        return set()
    parts = [p.strip().lower() for p in v.replace("\n", ",").replace("\t", ",").replace(" ", ",").split(",")]
    return {p for p in parts if p}


def _env_optional_int(name: str) -> int | None:
    v = os.getenv(name) or os.getenv(name.lower())
    if v is None:
        return None
    try:
        val = int(v)
        return val if val >= 0 else None
    except Exception:
        return None


_KW_INDEX: KeywordIndex = KeywordIndex(
    k1=_env_float("VECDB_KW_K1", 1.2),
    b=_env_float("VECDB_KW_B", 0.75),
    stopwords=_env_stopwords("VECDB_KW_STOPWORDS") or None,
    max_docs=_env_optional_int("VECDB_KW_MAX_DOCS"),
)

# ---- Write path process-local counters ------------------------------------
_INSERTS_SINCE_OPTIMIZE: int = 0


@app.get("/healthz")
def healthz() -> Dict[str, Any]:
    trace_id = str(uuid.uuid4())
    start = time.time()
    elapsed_ms = int((time.time() - start) * 1000)
    payload = {
        "code": 0,
        "message": "ok",
        "data": {"status": "ok"},
        "trace_id": trace_id,
        "elapsed_ms": elapsed_ms,
        "attempts": 1,
    }
    logger.info(
        "healthz",
        extra={
            "event": "healthz",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": 0,
        },
    )
    return payload


@app.post("/initialize", response_model=InitializeResponse)
def initialize(req: InitializeRequest) -> InitializeResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    # Load config and best-effort initialize adapter and index
    data: Dict[str, Any] = {"initialized": False}
    try:
        cfg = load_config_from_file(_default_config_path())
        data.update({
            "provider": cfg.provider,
            "index_name": cfg.index_name,
            "dimension": cfg.dimension,
            "metric": cfg.metric,
        })
        try:
            client = create_client(cfg)
            # Initialize underlying provider client
            try:
                client.initialize()
                data["adapter_initialized"] = True
            except (VectorDBError, NotImplementedError):
                data["adapter_initialized"] = False
            # Create or open index when requested
            if bool(getattr(req, "create_if_missing", True)):
                try:
                    client.create_or_open_index()
                    data["index_ready"] = True
                except (VectorDBError, NotImplementedError):
                    data["index_ready"] = False
            data["initialized"] = True
        except VectorDBError:
            # Configuration/provider errors → keep minimal defaults
            pass
    except Exception:
        # Keep minimal defaults on config errors
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = InitializeResponse(
        code=0,
        message="未实现",
        data=data,
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "initialize",
        extra={
            "event": "initialize",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
        },
    )
    return resp


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    # Resolve candidate_k and alpha/beta/gamma early for potential real search and response echo
    data_hits: List[SearchHit] = []
    candidate_k = (req.search_params or {}).get("candidate_k")
    if candidate_k is None:
        try:
            tk = int(req.top_k)
        except Exception:
            tk = 10
        default_val = max(5 * tk, 200)
        try:
            cfg_ck = load_config_from_file(_default_config_path())
            candidate_k = _resolve_candidate_k(cfg_ck, default=default_val)
        except Exception:
            candidate_k = default_val
    try:
        candidate_k = max(int(candidate_k), int(req.top_k))
    except Exception:
        pass
    params = req.search_params or {}
    def _as_float(val: Any) -> float:
        return float(val)

    alpha = None
    beta = None
    gamma = None
    try:
        if "alpha" in params:
            alpha = _as_float(params["alpha"])
    except Exception:
        alpha = None
    try:
        if "beta" in params:
            beta = _as_float(params["beta"])
    except Exception:
        beta = None
    try:
        if "gamma" in params:
            gamma = _as_float(params["gamma"])
    except Exception:
        gamma = None
    try:
        cfg_abg = load_config_from_file(_default_config_path())
        a_def, b_def, g_def = _resolve_alpha_beta_gamma(cfg_abg, defaults=(0.7, 0.3, 0.0))
    except Exception:
        a_def, b_def, g_def = (0.7, 0.3, 0.0)
    if alpha is None:
        alpha = a_def
    if beta is None:
        beta = b_def
    if gamma is None:
        gamma = g_def
    # Optionally perform real adapter search when explicitly enabled via ENV
    try:
        if os.getenv("VECDB_USE_REAL_SEARCH") == "1":
            cfg_real = load_config_from_file(_default_config_path())
            cli_real = create_client(cfg_real)
            # Resolve cross-cutting controls
            try:
                _max_attempts = 1 + max(0, int(getattr(cfg_real, "retries", 0) or 0))
            except Exception:
                _max_attempts = 1
            try:
                _timeout_ms = int(getattr(cfg_real, "timeout_ms", 10_000) or 10_000)
            except Exception:
                _timeout_ms = 10_000
            # Text-first decision: prefer server-side text search when supported; otherwise embed locally.
            qvec = None
            text = (req.query_text or "").strip() if req.query_text is not None else None
            use_text_server = bool(text) and hasattr(cli_real, "supports_server_embedding") and cli_real.supports_server_embedding()
            from vecdb.interfaces import SearchQuery as _SQ  # local import
            model_name = getattr(getattr(cfg_real, "embedding", None), "model_name", None)
            if use_text_server:
                # Cache key uses text to separate from vector path
                qkey = make_query_key(
                    model=model_name,
                    query_text=text,
                    query_vector=None,
                    metadata_filter=req.metadata_filter,
                )
                cached_hits = _CAND_CACHE.get(qkey)
                if cached_hits is None:
                    def _do_search() -> Any:
                        return cli_real.search(
                            _SQ(
                                query_text=text,
                                top_k=int(candidate_k) if candidate_k is not None else int(req.top_k),
                                metadata_filter=req.metadata_filter,
                                keyword_filter=req.keyword_filter,
                                search_params=req.search_params,
                            )
                        )
                    _search_wrapped = with_timeout(timeout_ms=_timeout_ms)(
                        with_retry(max_attempts=_max_attempts)(_do_search)
                    )
                    results = _search_wrapped()
                    hits = [
                        SearchHit(id=r.id, similarity_score=r.similarity_score, metadata=r.metadata, raw_content=r.raw_content)
                        for r in results
                    ]
                    _CAND_CACHE.set(qkey, hits)
                else:
                    hits = list(cached_hits)
            else:
                if text:
                    embedder = create_text_embedder(cfg_real)
                    if embedder is not None:
                        qvec = embedder.embed_one(text)
                elif req.query_vector is not None:
                    qvec = req.query_vector
                if qvec is not None:
                    # Candidate cache lookup (pre-rerank)
                    qkey = make_query_key(
                        model=model_name,
                        query_text=None,
                        query_vector=qvec,
                        metadata_filter=req.metadata_filter,
                    )
                    cached_hits = _CAND_CACHE.get(qkey)
                    if cached_hits is None:
                        def _do_search() -> Any:
                            return cli_real.search(
                                _SQ(
                                    query_vector=qvec,
                                    top_k=int(candidate_k) if candidate_k is not None else int(req.top_k),
                                    metadata_filter=req.metadata_filter,
                                    keyword_filter=req.keyword_filter,
                                    search_params=req.search_params,
                                )
                            )
                        _search_wrapped = with_timeout(timeout_ms=_timeout_ms)(
                            with_retry(max_attempts=_max_attempts)(_do_search)
                        )
                        results = _search_wrapped()
                        hits = [
                            SearchHit(id=r.id, similarity_score=r.similarity_score, metadata=r.metadata, raw_content=r.raw_content)
                            for r in results
                        ]
                        # Cache full candidate set (pre-rerank)
                        _CAND_CACHE.set(qkey, hits)
                    else:
                        hits = list(cached_hits)
                # Build candidates and optionally rerank using Scorer
                # Only rerank when beta>0 and keyword basis is non-empty
                try:
                    need_kw = float(beta) > 0.0
                except Exception:
                    need_kw = False
                if need_kw and hits:
                    basis = (req.keyword_filter or req.query_text or "").strip()
                    if basis:
                        scorer = Scorer(alpha=float(alpha), beta=float(beta))
                        candidates = [
                            (h.id, float(h.similarity_score), h.raw_content, h.metadata)
                            for h in hits
                        ]
                        reranked = scorer.rerank(
                            candidates,
                            keyword=basis,
                            kw_index=_KW_INDEX if _KW_INDEX_ENABLED else None,
                        )
                        hits = [
                            SearchHit(id=i, similarity_score=s, metadata=m, raw_content=d)
                            for (i, s, m, d) in reranked
                        ]
                # Truncate to requested top_k
                data_hits = hits[: int(req.top_k)]
    except Exception:
        # Fall back silently to skeleton behavior
        data_hits = []
    # Best-effort vectors_total from stats(); fallback to None on errors
    vectors_total = None
    try:
        cfg_stats = load_config_from_file(_default_config_path())
        client_stats = create_client(cfg_stats)
        try:
            _max_attempts_s = 1 + max(0, int(getattr(cfg_stats, "retries", 0) or 0))
        except Exception:
            _max_attempts_s = 1
        try:
            _timeout_ms_s = int(getattr(cfg_stats, "timeout_ms", 10_000) or 10_000)
        except Exception:
            _timeout_ms_s = 10_000
        def _do_stats() -> Any:
            return client_stats.stats()
        _stats_wrapped = with_timeout(timeout_ms=_timeout_ms_s)(
            with_retry(max_attempts=_max_attempts_s)(_do_stats)
        )
        st = _stats_wrapped()
        vectors_total = int(st.vectors)
    except VectorDBError:
        vectors_total = None

    elapsed_ms = int((time.time() - start) * 1000)
    resp = SearchResponse(
        code=0,
        message="未实现",
        data={
            "hits": data_hits,
            "affected": len(data_hits),
            "top_k": req.top_k,
            "candidate_k": candidate_k,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "vectors_total": vectors_total,
            "query_text": req.query_text,
            "metadata_filter": req.metadata_filter,
            "keyword_filter": req.keyword_filter,
            "search_params": req.search_params,
                "keyword_index": {
                    "enabled": bool(_KW_INDEX_ENABLED),
                    "docs": int(_KW_INDEX.size()) if _KW_INDEX_ENABLED else 0,
                },
        },
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "search",
        extra={
            "event": "search",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
            "top_k": req.top_k,
        },
    )
    return resp


@app.post("/search/async", response_model=SearchResponse)
async def search_async(req: SearchRequest) -> SearchResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    data_hits: List[SearchHit] = []
    candidate_k = (req.search_params or {}).get("candidate_k")
    if candidate_k is None:
        try:
            tk = int(req.top_k)
        except Exception:
            tk = 10
        default_val = max(5 * tk, 200)
        try:
            cfg_ck = load_config_from_file(_default_config_path())
            candidate_k = _resolve_candidate_k(cfg_ck, default=default_val)
        except Exception:
            candidate_k = default_val
    try:
        candidate_k = max(int(candidate_k), int(req.top_k))
    except Exception:
        pass
    params = req.search_params or {}
    def _as_float(val: Any) -> float:
        return float(val)

    alpha = None
    beta = None
    gamma = None
    try:
        if "alpha" in params:
            alpha = _as_float(params["alpha"])
    except Exception:
        alpha = None
    try:
        if "beta" in params:
            beta = _as_float(params["beta"])
    except Exception:
        beta = None
    try:
        if "gamma" in params:
            gamma = _as_float(params["gamma"])
    except Exception:
        gamma = None
    try:
        cfg_abg = load_config_from_file(_default_config_path())
        a_def, b_def, g_def = _resolve_alpha_beta_gamma(cfg_abg, defaults=(0.7, 0.3, 0.0))
    except Exception:
        a_def, b_def, g_def = (0.7, 0.3, 0.0)
    if alpha is None:
        alpha = a_def
    if beta is None:
        beta = b_def
    if gamma is None:
        gamma = g_def
    try:
        if os.getenv("VECDB_USE_REAL_SEARCH") == "1":
            cfg_real = load_config_from_file(_default_config_path())
            cli_real = create_async_client(cfg_real)
            try:
                _max_attempts = 1 + max(0, int(getattr(cfg_real, "retries", 0) or 0))
            except Exception:
                _max_attempts = 1
            try:
                _timeout_ms = int(getattr(cfg_real, "timeout_ms", 10_000) or 10_000)
            except Exception:
                _timeout_ms = 10_000
            # Text-first decision: prefer server-side text search when supported; otherwise embed locally.
            qvec = None
            text = (req.query_text or "").strip() if req.query_text is not None else None
            use_text_server = bool(text) and hasattr(cli_real, "supports_server_embedding") and cli_real.supports_server_embedding()
            from vecdb.interfaces import SearchQuery as _SQ  # local import
            model_name = getattr(getattr(cfg_real, "embedding", None), "model_name", None)
            if use_text_server:
                qkey = make_query_key(
                    model=model_name,
                    query_text=text,
                    query_vector=None,
                    metadata_filter=req.metadata_filter,
                )
                cached_hits = _CAND_CACHE.get(qkey)
                if cached_hits is None:
                    async def _do_search() -> Any:
                        return await cli_real.search(
                            _SQ(
                                query_text=text,
                                top_k=int(candidate_k) if candidate_k is not None else int(req.top_k),
                                metadata_filter=req.metadata_filter,
                                keyword_filter=req.keyword_filter,
                                search_params=req.search_params,
                            )
                        )
                    _search_wrapped = async_with_timeout(timeout_ms=_timeout_ms)(
                        async_with_retry(max_attempts=_max_attempts)(_do_search)
                    )
                    results = await _search_wrapped()
                    hits = [
                        SearchHit(id=r.id, similarity_score=r.similarity_score, metadata=r.metadata, raw_content=r.raw_content)
                        for r in results
                    ]
                    _CAND_CACHE.set(qkey, hits)
                else:
                    hits = list(cached_hits)
            else:
                if text:
                    embedder = create_text_embedder(cfg_real)
                    if embedder is not None:
                        qvec = embedder.embed_one(text)
                elif req.query_vector is not None:
                    qvec = req.query_vector
                if qvec is not None:
                    # Candidate cache lookup (pre-rerank)
                    qkey = make_query_key(
                        model=model_name,
                        query_text=None,
                        query_vector=qvec,
                        metadata_filter=req.metadata_filter,
                    )
                    cached_hits = _CAND_CACHE.get(qkey)
                    if cached_hits is None:
                        async def _do_search() -> Any:
                            return await cli_real.search(
                                _SQ(
                                    query_vector=qvec,
                                    top_k=int(candidate_k) if candidate_k is not None else int(req.top_k),
                                    metadata_filter=req.metadata_filter,
                                    keyword_filter=req.keyword_filter,
                                    search_params=req.search_params,
                                )
                            )
                        _search_wrapped = async_with_timeout(timeout_ms=_timeout_ms)(
                            async_with_retry(max_attempts=_max_attempts)(_do_search)
                        )
                        results = await _search_wrapped()
                        hits = [
                            SearchHit(id=r.id, similarity_score=r.similarity_score, metadata=r.metadata, raw_content=r.raw_content)
                            for r in results
                        ]
                        _CAND_CACHE.set(qkey, hits)
                    else:
                        hits = list(cached_hits)
                try:
                    need_kw = float(beta) > 0.0
                except Exception:
                    need_kw = False
                if need_kw and hits:
                    basis = (req.keyword_filter or req.query_text or "").strip()
                    if basis:
                        scorer = Scorer(alpha=float(alpha), beta=float(beta))
                        candidates = [
                            (h.id, float(h.similarity_score), h.raw_content, h.metadata)
                            for h in hits
                        ]
                        reranked = scorer.rerank(
                            candidates,
                            keyword=basis,
                            kw_index=_KW_INDEX if _KW_INDEX_ENABLED else None,
                        )
                        hits = [
                            SearchHit(id=i, similarity_score=s, metadata=m, raw_content=d)
                            for (i, s, m, d) in reranked
                        ]
                data_hits = hits[: int(req.top_k)]
    except Exception:
        data_hits = []
    vectors_total = None
    try:
        cfg_stats = load_config_from_file(_default_config_path())
        client_stats = create_async_client(cfg_stats)
        try:
            _max_attempts_s = 1 + max(0, int(getattr(cfg_stats, "retries", 0) or 0))
        except Exception:
            _max_attempts_s = 1
        try:
            _timeout_ms_s = int(getattr(cfg_stats, "timeout_ms", 10_000) or 10_000)
        except Exception:
            _timeout_ms_s = 10_000
        async def _do_stats() -> Any:
            return await client_stats.stats()
        _stats_wrapped = async_with_timeout(timeout_ms=_timeout_ms_s)(
            async_with_retry(max_attempts=_max_attempts_s)(_do_stats)
        )
        st = await _stats_wrapped()
        vectors_total = int(st.vectors)
    except VectorDBError:
        vectors_total = None

    elapsed_ms = int((time.time() - start) * 1000)
    resp = SearchResponse(
        code=0,
        message="未实现",
        data={
            "hits": data_hits,
            "affected": len(data_hits),
            "top_k": req.top_k,
            "candidate_k": candidate_k,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "vectors_total": vectors_total,
            "query_text": req.query_text,
            "metadata_filter": req.metadata_filter,
            "keyword_filter": req.keyword_filter,
            "search_params": req.search_params,
            "keyword_index": {
                "enabled": bool(_KW_INDEX_ENABLED),
                "docs": int(_KW_INDEX.size()) if _KW_INDEX_ENABLED else 0,
            },
        },
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "search_async",
        extra={
            "event": "search_async",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
            "top_k": req.top_k,
        },
    )
    return resp

@app.post("/upsert", response_model=UpsertResponse)
def upsert(req: UpsertRequest) -> UpsertResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    code = 0
    message = "未实现"
    data = {"inserted": 0, "updated": 0, "failed": len(req.items)}
    # Minimal wiring: try adapter.upsert with BaseAdapter validations; fallback to skeleton
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_client(cfg)
        # Resolve write extras (batch and optimize threshold)
        extras = getattr(cfg, "extras", {}) or {}
        write_extras = extras.get("write", {}) or {}
        try:
            batch_size = int(write_extras.get("upsert_batch", 0) or 0)
        except Exception:
            batch_size = 0
        try:
            optimize_threshold = int(write_extras.get("optimize_index_threshold", 0) or 0)
        except Exception:
            optimize_threshold = 0

        records = [
            VectorRecord(
                id=item.id,
                text=item.text,
                vector=item.vector,
                metadata=item.metadata,
                version=item.version,
                timestamp_ms=item.timestamp_ms,
            )
            for item in req.items
        ]
        try:
            # Batch upsert when configured
            total_inserted = 0
            total_updated = 0
            total_failed = 0
            if batch_size and batch_size > 0 and len(records) > batch_size:
                batches = 0
                for i in range(0, len(records), batch_size):
                    part = records[i : i + batch_size]
                    res = client.upsert(part)
                    total_inserted += int(res.inserted)
                    total_updated += int(res.updated)
                    total_failed += int(res.failed)
                    batches += 1
                data = {"inserted": total_inserted, "updated": total_updated, "failed": total_failed}
                try:
                    logger.info("upsert_batch", extra={"event": "upsert_batch", "batches": int(batches), "batch_size": int(batch_size), "items": int(len(records))})
                except Exception:
                    pass
            else:
                res = client.upsert(records)
                data = {"inserted": res.inserted, "updated": res.updated, "failed": res.failed}
                total_inserted = int(res.inserted)
                total_updated = int(res.updated)
                total_failed = int(res.failed)

            # Best-effort keyword index maintenance (process-local)
            if _KW_INDEX_ENABLED and (int(total_inserted) + int(total_updated)) > 0:
                try:
                    for item in req.items:
                        if item.text is not None and isinstance(item.id, str) and item.id:
                            _KW_INDEX.add(item.id, item.text)
                except Exception:
                    # Do not affect response on index maintenance errors
                    pass

            # Threshold-triggered optimize_index (process-local counter)
            if optimize_threshold and optimize_threshold > 0:
                global _INSERTS_SINCE_OPTIMIZE
                try:
                    _INSERTS_SINCE_OPTIMIZE += int(total_inserted)
                    if _INSERTS_SINCE_OPTIMIZE >= int(optimize_threshold):
                        try:
                            client.optimize_index()
                        except Exception:
                            pass
                        _INSERTS_SINCE_OPTIMIZE = 0
                        try:
                            logger.info(
                                "write_optimize",
                                extra={
                                    "event": "write_optimize",
                                    "triggered": True,
                                    "threshold": int(optimize_threshold),
                                },
                            )
                        except Exception:
                            pass
                except Exception:
                    _INSERTS_SINCE_OPTIMIZE = 0
        except DimensionMismatchError:
            # Service-level error mapping per spec; keep data.failed as total items
            code = 10001
            message = "维度不匹配"
        except (VectorDBError, NotImplementedError, ValueError):
            # Keep skeleton defaults
            pass
    except VectorDBError:
        # Keep skeleton defaults on factory/config errors
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = UpsertResponse(
        code=code,
        message=message,
        data=data,
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "upsert",
        extra={
            "event": "upsert",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
            "items": len(req.items),
        },
    )
    return resp


@app.post("/upsert/async", response_model=UpsertResponse)
async def upsert_async(req: UpsertRequest) -> UpsertResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    code = 0
    message = "未实现"
    data = {"inserted": 0, "updated": 0, "failed": len(req.items)}
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_async_client(cfg)
        # Resolve write extras
        extras = getattr(cfg, "extras", {}) or {}
        write_extras = extras.get("write", {}) or {}
        try:
            batch_size = int(write_extras.get("upsert_batch", 0) or 0)
        except Exception:
            batch_size = 0
        try:
            optimize_threshold = int(write_extras.get("optimize_index_threshold", 0) or 0)
        except Exception:
            optimize_threshold = 0

        records = [
            VectorRecord(
                id=item.id,
                text=item.text,
                vector=item.vector,
                metadata=item.metadata,
                version=item.version,
                timestamp_ms=item.timestamp_ms,
            )
            for item in req.items
        ]
        try:
            total_inserted = 0
            total_updated = 0
            total_failed = 0
            if batch_size and batch_size > 0 and len(records) > batch_size:
                batches = 0
                for i in range(0, len(records), batch_size):
                    part = records[i : i + batch_size]
                    res = await client.upsert(part)
                    total_inserted += int(res.inserted)
                    total_updated += int(res.updated)
                    total_failed += int(res.failed)
                    batches += 1
                data = {"inserted": total_inserted, "updated": total_updated, "failed": total_failed}
                try:
                    logger.info("upsert_batch_async", extra={"event": "upsert_batch_async", "batches": int(batches), "batch_size": int(batch_size), "items": int(len(records))})
                except Exception:
                    pass
            else:
                res = await client.upsert(records)
                data = {"inserted": res.inserted, "updated": res.updated, "failed": res.failed}
                total_inserted = int(res.inserted)
                total_updated = int(res.updated)
                total_failed = int(res.failed)
            if _KW_INDEX_ENABLED and (int(total_inserted) + int(total_updated)) > 0:
                try:
                    for item in req.items:
                        if item.text is not None and isinstance(item.id, str) and item.id:
                            _KW_INDEX.add(item.id, item.text)
                except Exception:
                    pass
            # Threshold-triggered optimize_index (process-local counter)
            if optimize_threshold and optimize_threshold > 0:
                global _INSERTS_SINCE_OPTIMIZE
                try:
                    _INSERTS_SINCE_OPTIMIZE += int(total_inserted)
                    if _INSERTS_SINCE_OPTIMIZE >= int(optimize_threshold):
                        try:
                            await client.optimize_index()
                        except Exception:
                            pass
                        _INSERTS_SINCE_OPTIMIZE = 0
                        try:
                            logger.info(
                                "write_optimize_async",
                                extra={
                                    "event": "write_optimize_async",
                                    "triggered": True,
                                    "threshold": int(optimize_threshold),
                                },
                            )
                        except Exception:
                            pass
                except Exception:
                    _INSERTS_SINCE_OPTIMIZE = 0
        except DimensionMismatchError:
            code = 10001
            message = "维度不匹配"
        except (VectorDBError, NotImplementedError, ValueError):
            pass
    except VectorDBError:
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = UpsertResponse(
        code=code,
        message=message,
        data=data,
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "upsert_async",
        extra={
            "event": "upsert_async",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
            "items": len(req.items),
        },
    )
    return resp

@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    # Try to return adapter stats; fallback to skeleton on any VectorDB error
    code = 0
    message = "未实现"
    data: Dict[str, Any] = {
        "vectors": 0,
        "index_size_bytes": None,
        "provider": "",
        "keyword_index": {
            "enabled": bool(_KW_INDEX_ENABLED),
            "docs": int(_KW_INDEX.size()) if _KW_INDEX_ENABLED else 0,
        },
    }
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_client(cfg)
        st = client.stats()
        data = {
            "vectors": st.vectors,
            "index_size_bytes": st.index_size_bytes,
            "provider": st.provider,
            "keyword_index": {
                "enabled": bool(_KW_INDEX_ENABLED),
                "docs": int(_KW_INDEX.size()) if _KW_INDEX_ENABLED else 0,
            },
        }
    except VectorDBError:
        # Keep defaults; service-level error mapping is out of scope here.
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = StatsResponse(
        code=code,
        message=message,
        data=data,
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "stats",
        extra={
            "event": "stats",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
        },
    )
    return resp


@app.get("/stats/async", response_model=StatsResponse)
async def stats_async() -> StatsResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    code = 0
    message = "未实现"
    data: Dict[str, Any] = {
        "vectors": 0,
        "index_size_bytes": None,
        "provider": "",
        "keyword_index": {
            "enabled": bool(_KW_INDEX_ENABLED),
            "docs": int(_KW_INDEX.size()) if _KW_INDEX_ENABLED else 0,
        },
    }
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_async_client(cfg)
        st = await client.stats()
        data = {
            "vectors": st.vectors,
            "index_size_bytes": st.index_size_bytes,
            "provider": st.provider,
            "keyword_index": {
                "enabled": bool(_KW_INDEX_ENABLED),
                "docs": int(_KW_INDEX.size()) if _KW_INDEX_ENABLED else 0,
            },
        }
    except VectorDBError:
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = StatsResponse(
        code=code,
        message=message,
        data=data,
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "stats_async",
        extra={
            "event": "stats_async",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
        },
    )
    return resp

@app.post("/delete", response_model=DeleteResponse)
def delete(req: DeleteRequest) -> DeleteResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    deleted = 0
    # Minimal wiring: attempt adapter delete; fallback to skeleton defaults
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_client(cfg)
        if req.ids is not None:
            try:
                deleted = int(client.delete(req.ids))
                # Best-effort keyword index maintenance for id-based delete
                if _KW_INDEX_ENABLED and deleted > 0:
                    try:
                        for _id in req.ids:
                            if isinstance(_id, str) and _id:
                                _KW_INDEX.remove(_id)
                    except Exception:
                        pass
            except (VectorDBError, NotImplementedError, ValueError):
                deleted = 0
        elif req.metadata_filter is not None:
            try:
                deleted = int(client.delete_by_filter(req.metadata_filter))
            except (VectorDBError, NotImplementedError, ValueError):
                deleted = 0
    except VectorDBError:
        # Keep default deleted=0 on configuration/provider errors
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = DeleteResponse(
        code=0,
        message="未实现",
        data={"deleted": deleted},
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "delete",
        extra={
            "event": "delete",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
            "deleted": deleted,
            "has_ids": req.ids is not None,
            "has_filter": req.metadata_filter is not None,
        },
    )
    return resp


@app.post("/delete/async", response_model=DeleteResponse)
async def delete_async(req: DeleteRequest) -> DeleteResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    deleted = 0
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_async_client(cfg)
        if req.ids is not None:
            try:
                deleted = int(await client.delete(req.ids))
                if _KW_INDEX_ENABLED and deleted > 0:
                    try:
                        for _id in req.ids:
                            if isinstance(_id, str) and _id:
                                _KW_INDEX.remove(_id)
                    except Exception:
                        pass
            except (VectorDBError, NotImplementedError, ValueError):
                deleted = 0
        elif req.metadata_filter is not None:
            try:
                deleted = int(await client.delete_by_filter(req.metadata_filter))
            except (VectorDBError, NotImplementedError, ValueError):
                deleted = 0
    except VectorDBError:
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = DeleteResponse(
        code=0,
        message="未实现",
        data={"deleted": deleted},
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "delete_async",
        extra={
            "event": "delete_async",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
            "deleted": deleted,
            "has_ids": req.ids is not None,
            "has_filter": req.metadata_filter is not None,
        },
    )
    return resp

@app.post("/ttl/cleanup", response_model=DeleteResponse)
def ttl_cleanup() -> DeleteResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    deleted = 0
    # Minimal wiring: try adapter.ttl_cleanup; fallback to skeleton defaults
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_client(cfg)
        try:
            deleted = int(client.ttl_cleanup())
        except (VectorDBError, NotImplementedError, ValueError):
            deleted = 0
    except VectorDBError:
        # Keep default deleted=0 on configuration/provider errors
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = DeleteResponse(
        code=0,
        message="未实现",
        data={"deleted": int(deleted)},
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "ttl_cleanup",
        extra={
            "event": "ttl_cleanup",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
            "deleted": deleted,
        },
    )
    return resp


@app.post("/ttl/cleanup/async", response_model=DeleteResponse)
async def ttl_cleanup_async() -> DeleteResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    deleted = 0
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_async_client(cfg)
        try:
            deleted = int(await client.ttl_cleanup())
        except (VectorDBError, NotImplementedError, ValueError):
            deleted = 0
    except VectorDBError:
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = DeleteResponse(
        code=0,
        message="未实现",
        data={"deleted": int(deleted)},
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "ttl_cleanup_async",
        extra={
            "event": "ttl_cleanup_async",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
            "deleted": deleted,
        },
    )
    return resp

@app.post("/index/create", response_model=IndexOpResponse)
def index_create() -> IndexOpResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    data: Dict[str, Any] = {"created": False}
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_client(cfg)
        try:
            client.create_or_open_index()
            data["created"] = True
        except (VectorDBError, NotImplementedError):
            data["created"] = False
        data.update({
            "provider": cfg.provider,
            "index_name": cfg.index_name,
        })
    except VectorDBError:
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = IndexOpResponse(
        code=0,
        message="未实现",
        data=data,
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "index_create",
        extra={
            "event": "index_create",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
        },
    )
    return resp


@app.post("/index/create/async", response_model=IndexOpResponse)
async def index_create_async() -> IndexOpResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    data: Dict[str, Any] = {"created": False}
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_async_client(cfg)
        try:
            await client.create_or_open_index()
            data["created"] = True
        except (VectorDBError, NotImplementedError):
            data["created"] = False
        data.update({
            "provider": cfg.provider,
            "index_name": cfg.index_name,
        })
    except VectorDBError:
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = IndexOpResponse(
        code=0,
        message="未实现",
        data=data,
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "index_create_async",
        extra={
            "event": "index_create_async",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
        },
    )
    return resp

@app.post("/index/drop", response_model=IndexOpResponse)
def index_drop() -> IndexOpResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    data: Dict[str, Any] = {"dropped": False}
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_client(cfg)
        try:
            client.drop_index()
            data["dropped"] = True
        except (VectorDBError, NotImplementedError):
            data["dropped"] = False
        data.update({
            "provider": cfg.provider,
            "index_name": cfg.index_name,
        })
    except VectorDBError:
        pass
    # Best-effort: clear local keyword index after drop request
    if _KW_INDEX_ENABLED:
        try:
            _KW_INDEX.clear()
        except Exception:
            pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = IndexOpResponse(
        code=0,
        message="未实现",
        data=data,
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "index_drop",
        extra={
            "event": "index_drop",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
        },
    )
    return resp


@app.post("/index/drop/async", response_model=IndexOpResponse)
async def index_drop_async() -> IndexOpResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    data: Dict[str, Any] = {"dropped": False}
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_async_client(cfg)
        try:
            await client.drop_index()
            data["dropped"] = True
        except (VectorDBError, NotImplementedError):
            data["dropped"] = False
        data.update({
            "provider": cfg.provider,
            "index_name": cfg.index_name,
        })
    except VectorDBError:
        pass
    # Best-effort: clear local keyword index after drop request
    if _KW_INDEX_ENABLED:
        try:
            _KW_INDEX.clear()
        except Exception:
            pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = IndexOpResponse(
        code=0,
        message="未实现",
        data=data,
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "index_drop_async",
        extra={
            "event": "index_drop_async",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
        },
    )
    return resp

@app.post("/index/optimize", response_model=IndexOpResponse)
def index_optimize() -> IndexOpResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    data: Dict[str, Any] = {"optimized": False}
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_client(cfg)
        try:
            client.optimize_index()
            data["optimized"] = True
        except (VectorDBError, NotImplementedError):
            data["optimized"] = False
        data.update({
            "provider": cfg.provider,
            "index_name": cfg.index_name,
        })
    except VectorDBError:
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = IndexOpResponse(
        code=0,
        message="未实现",
        data=data,
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "index_optimize",
        extra={
            "event": "index_optimize",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
        },
    )
    return resp


@app.post("/index/optimize/async", response_model=IndexOpResponse)
async def index_optimize_async() -> IndexOpResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    data: Dict[str, Any] = {"optimized": False}
    try:
        cfg = load_config_from_file(_default_config_path())
        client = create_async_client(cfg)
        try:
            await client.optimize_index()
            data["optimized"] = True
        except (VectorDBError, NotImplementedError):
            data["optimized"] = False
        data.update({
            "provider": cfg.provider,
            "index_name": cfg.index_name,
        })
    except VectorDBError:
        pass
    elapsed_ms = int((time.time() - start) * 1000)
    resp = IndexOpResponse(
        code=0,
        message="未实现",
        data=data,
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )
    logger.info(
        "index_optimize_async",
        extra={
            "event": "index_optimize_async",
            "trace_id": trace_id,
            "elapsed_ms": elapsed_ms,
            "code": resp.code,
        },
    )
    return resp

