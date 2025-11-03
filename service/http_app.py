from __future__ import annotations

import os
import time
import uuid
from typing import Any, Dict, List

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

from vecdb import create_client, load_config_from_file, SearchQuery, VectorRecord, __version__
from vecdb.errors import (
    VectorDBError,
    ConfigError,
    ConnectionError,
    TimeoutError,
    DimensionMismatchError,
    DuplicateIdError,
    NotFoundError,
    RateLimitError,
    RetryExhaustedError,
)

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


_CLIENT = None


def _ensure_client() -> Any:
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    config_path = os.getenv("VECDB_CONFIG") or os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "examples", "config.yaml"
    )
    cfg = load_config_from_file(config_path)
    _CLIENT = create_client(cfg)
    return _CLIENT


@asynccontextmanager
async def _lifespan(app: FastAPI):
    client = _ensure_client()
    client.initialize()
    client.create_or_open_index()
    try:
        yield
    finally:
        # Best-effort cleanup
        try:
            client.close()
        except Exception:
            pass

# Register lifespan handler to replace deprecated on_event startup
app.router.lifespan_context = _lifespan


_ERROR_CODE_MAP = {
    DimensionMismatchError: 10001,
    ConfigError: 10002,
    NotFoundError: 10003,
    ConnectionError: 20001,
    TimeoutError: 20002,
    RateLimitError: 30001,
    RetryExhaustedError: 30002,
    DuplicateIdError: 10004,  # 额外覆盖一个常见的客户端错误
}


@app.exception_handler(VectorDBError)
def _handle_vecdb_error(request: Request, exc: VectorDBError) -> JSONResponse:  # type: ignore[valid-type]
    code = _ERROR_CODE_MAP.get(type(exc), 20099)
    trace_id = str(uuid.uuid4())
    # 这里不追踪实际处理耗时，维持最小实现
    return JSONResponse(
        status_code=200,
        content={
            "code": code,
            "message": str(exc) or exc.__class__.__name__,
            "data": {},
            "trace_id": trace_id,
            "elapsed_ms": 0,
            "attempts": 1,
        },
    )


@app.exception_handler(Exception)
def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:  # type: ignore[valid-type]
    trace_id = str(uuid.uuid4())
    return JSONResponse(
        status_code=200,
        content={
            "code": 20099,
            "message": "internal error",
            "data": {},
            "trace_id": trace_id,
            "elapsed_ms": 0,
            "attempts": 1,
        },
    )


@app.get("/healthz")
def healthz() -> Dict[str, Any]:
    trace_id = str(uuid.uuid4())
    start = time.time()
    elapsed_ms = int((time.time() - start) * 1000)
    return {
        "code": 0,
        "message": "ok",
        "data": {"status": "ok"},
        "trace_id": trace_id,
        "elapsed_ms": elapsed_ms,
        "attempts": 1,
    }


@app.post("/initialize", response_model=InitializeResponse)
def initialize(req: InitializeRequest) -> InitializeResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    client = _ensure_client()
    client.initialize()
    if req.create_if_missing:
        client.create_or_open_index()
    elapsed_ms = int((time.time() - start) * 1000)
    return InitializeResponse(
        code=0,
        message="ok",
        data={"initialized": True},
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    client = _ensure_client()

    query = SearchQuery(
        query_text=req.query_text,
        query_vector=req.query_vector,
        top_k=req.top_k,
        metadata_filter=req.metadata_filter,
        keyword_filter=req.keyword_filter,
        search_params=req.search_params,
    )
    hits = client.search(query)

    data_hits: List[SearchHit] = [
        SearchHit(
            id=h.id,
            similarity_score=h.similarity_score,
            metadata=h.metadata,
            raw_content=h.raw_content,
        )
        for h in hits
    ]
    elapsed_ms = int((time.time() - start) * 1000)
    return SearchResponse(
        code=0,
        message="ok",
        data={"hits": data_hits, "top_k": req.top_k, "candidate_k": (req.search_params or {}).get("candidate_k")},
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )



@app.post("/upsert", response_model=UpsertResponse)
def upsert(req: UpsertRequest) -> UpsertResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    client = _ensure_client()
    records: List[VectorRecord] = [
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
    result = client.upsert(records)
    elapsed_ms = int((time.time() - start) * 1000)
    return UpsertResponse(
        code=0,
        message="ok",
        data={
            "inserted": result.inserted,
            "updated": result.updated,
            "failed": result.failed,
        },
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )



@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    client = _ensure_client()
    s = client.stats()
    elapsed_ms = int((time.time() - start) * 1000)
    return StatsResponse(
        code=0,
        message="ok",
        data={
            "vectors": s.vectors,
            "index_size_bytes": s.index_size_bytes,
            "provider": s.provider,
        },
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )


@app.post("/delete", response_model=DeleteResponse)
def delete(req: DeleteRequest) -> DeleteResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    client = _ensure_client()
    if req.ids is not None:
        deleted = client.delete(req.ids)
    else:
        # metadata_filter 已在请求模型中保证互斥
        deleted = client.delete_by_filter(req.metadata_filter or {})
    elapsed_ms = int((time.time() - start) * 1000)
    return DeleteResponse(
        code=0,
        message="ok",
        data={"deleted": deleted},
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )



@app.post("/ttl/cleanup", response_model=DeleteResponse)
def ttl_cleanup() -> DeleteResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    client = _ensure_client()
    deleted = client.ttl_cleanup()
    elapsed_ms = int((time.time() - start) * 1000)
    return DeleteResponse(
        code=0,
        message="ok",
        data={"deleted": int(deleted)},
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )


@app.post("/index/create", response_model=IndexOpResponse)
def index_create() -> IndexOpResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    client = _ensure_client()
    client.create_or_open_index()
    elapsed_ms = int((time.time() - start) * 1000)
    return IndexOpResponse(
        code=0,
        message="ok",
        data={"created": True},
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )


@app.post("/index/drop", response_model=IndexOpResponse)
def index_drop() -> IndexOpResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    client = _ensure_client()
    client.drop_index()
    elapsed_ms = int((time.time() - start) * 1000)
    return IndexOpResponse(
        code=0,
        message="ok",
        data={"dropped": True},
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )


@app.post("/index/optimize", response_model=IndexOpResponse)
def index_optimize() -> IndexOpResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    client = _ensure_client()
    client.optimize_index()
    elapsed_ms = int((time.time() - start) * 1000)
    return IndexOpResponse(
        code=0,
        message="ok",
        data={"optimized": True},
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        attempts=1,
    )