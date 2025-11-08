from __future__ import annotations

from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def test_search_candidate_k_is_at_least_top_k() -> None:
    client = TestClient(app)
    payload: Dict[str, Any] = {
        "query_text": "x",
        "top_k": 5,
        "search_params": {"candidate_k": 3},
    }
    resp = client.post("/search", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data") or {}
    assert data.get("top_k") == 5
    # candidate_k should be bumped to >= top_k
    assert int(data.get("candidate_k")) >= 5


