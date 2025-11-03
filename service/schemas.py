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
    attempts: int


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
    attempts: int


__all__ = [
    "InitializeRequest",
    "InitializeResponse",
    "SearchRequest",
    "SearchResponse",
    "SearchHit",
    "DeleteRequest",
    "DeleteResponse",
    "UpsertItem",
    "UpsertRequest",
    "UpsertResponse",
    "StatsResponse",
    "IndexOpResponse",
]




class StatsResponse(BaseModel):
    code: int
    message: str
    data: Dict[str, Any]
    trace_id: str
    elapsed_ms: int
    attempts: int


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
    attempts: int


class DeleteRequest(BaseModel):
    ids: Optional[List[str]] = None
    metadata_filter: Optional[Dict[str, Any]] = None

    # 至少提供其一，且不可同时提供，避免语义冲突
    @classmethod
    def __get_validators__(cls):  # type: ignore[override]
        yield cls._validate_either_or

    @staticmethod
    def _validate_either_or(values: "DeleteRequest") -> "DeleteRequest":
        ids = getattr(values, "ids", None)
        mfilter = getattr(values, "metadata_filter", None)
        if (ids is None and mfilter is None) or (ids is not None and mfilter is not None):
            raise ValueError("exactly one of 'ids' or 'metadata_filter' must be provided")
        return values


class DeleteResponse(BaseModel):
    code: int
    message: str
    data: Dict[str, int]  # {deleted}
    trace_id: str
    elapsed_ms: int
    attempts: int


class IndexOpResponse(BaseModel):
    code: int
    message: str
    data: Dict[str, Any]
    trace_id: str
    elapsed_ms: int
    attempts: int

