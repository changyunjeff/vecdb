from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class InitializeRequest(BaseModel):
    create_if_missing: bool = True


class InitializeResponse(BaseModel):
    code: int
    message: str
    data: Dict[str, Any]
    trace_id: str
    elapsed_ms: int


class SearchRequest(BaseModel):
    query_text: Optional[str] = None
    query_vector: Optional[List[float]] = None
    top_k: int = 10
    metadata_filter: Optional[Dict[str, Any]] = None
    keyword_filter: Optional[str] = None
    search_params: Optional[Dict[str, Any]] = None


class SearchHit(BaseModel):
    id: str
    similarity_score: float
    metadata: Dict[str, Any] = {}
    raw_content: Optional[str] = None


class SearchResponse(BaseModel):
    code: int
    message: str
    data: Dict[str, Any]
    trace_id: str
    elapsed_ms: int


__all__ = [
    "InitializeRequest",
    "InitializeResponse",
    "SearchRequest",
    "SearchResponse",
    "SearchHit",
    "UpsertItem",
    "UpsertRequest",
    "UpsertResponse",
    "StatsResponse",
]




class StatsResponse(BaseModel):
    code: int
    message: str
    data: Dict[str, Any]
    trace_id: str
    elapsed_ms: int


class UpsertItem(BaseModel):
    id: str
    text: Optional[str] = None
    vector: Optional[List[float]] = None
    metadata: Optional[Dict[str, Any]] = None
    version: Optional[int] = None
    timestamp_ms: Optional[int] = None


class UpsertRequest(BaseModel):
    items: List[UpsertItem]


class UpsertResponse(BaseModel):
    code: int
    message: str
    data: Dict[str, int]  # {inserted, updated, failed}
    trace_id: str
    elapsed_ms: int

