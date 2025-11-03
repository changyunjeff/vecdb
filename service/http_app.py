from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List

from fastapi import FastAPI

from vecdb import __version__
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
    # Skeleton: no backend interaction
    elapsed_ms = int((time.time() - start) * 1000)
    resp = InitializeResponse(
        code=0,
        message="未实现",
        data={"initialized": False},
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
    # Skeleton: always return empty hits
    data_hits: List[SearchHit] = []
    elapsed_ms = int((time.time() - start) * 1000)
    resp = SearchResponse(
        code=0,
        message="未实现",
        data={"hits": data_hits, "top_k": req.top_k, "candidate_k": (req.search_params or {}).get("candidate_k")},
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


@app.post("/upsert", response_model=UpsertResponse)
def upsert(req: UpsertRequest) -> UpsertResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    # Skeleton: do not persist
    elapsed_ms = int((time.time() - start) * 1000)
    resp = UpsertResponse(
        code=0,
        message="未实现",
        data={
            "inserted": 0,
            "updated": 0,
            "failed": len(req.items),
        },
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


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    elapsed_ms = int((time.time() - start) * 1000)
    resp = StatsResponse(
        code=0,
        message="未实现",
        data={
            "vectors": 0,
            "index_size_bytes": None,
            "provider": "",
        },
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


@app.post("/delete", response_model=DeleteResponse)
def delete(req: DeleteRequest) -> DeleteResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    deleted = 0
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
        },
    )
    return resp


@app.post("/ttl/cleanup", response_model=DeleteResponse)
def ttl_cleanup() -> DeleteResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    deleted = 0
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


@app.post("/index/create", response_model=IndexOpResponse)
def index_create() -> IndexOpResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    elapsed_ms = int((time.time() - start) * 1000)
    resp = IndexOpResponse(
        code=0,
        message="未实现",
        data={"created": False},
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


@app.post("/index/drop", response_model=IndexOpResponse)
def index_drop() -> IndexOpResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    elapsed_ms = int((time.time() - start) * 1000)
    resp = IndexOpResponse(
        code=0,
        message="未实现",
        data={"dropped": False},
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


@app.post("/index/optimize", response_model=IndexOpResponse)
def index_optimize() -> IndexOpResponse:
    trace_id = str(uuid.uuid4())
    start = time.time()
    elapsed_ms = int((time.time() - start) * 1000)
    resp = IndexOpResponse(
        code=0,
        message="未实现",
        data={"optimized": False},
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


