from __future__ import annotations

from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def test_search_echoes_filters_and_params() -> None:
    client = TestClient(app)
    payload: Dict[str, Any] = {
        "query_text": "hello world",
        "top_k": 3,
        "metadata_filter": {"op": "and", "filters": [{"field": "lang", "op": "eq", "value": "en"}]},
        "keyword_filter": "tutorial",
        "search_params": {"candidate_k": 256, "alpha": 0.7},
    }
    resp = client.post("/search", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data") or {}
    assert data.get("top_k") == 3
    assert data.get("query_text") == "hello world"
    assert data.get("keyword_filter") == "tutorial"
    assert data.get("metadata_filter") == payload["metadata_filter"]
    assert data.get("search_params") == payload["search_params"]


