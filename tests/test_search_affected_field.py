from __future__ import annotations

from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def test_search_affected_equals_hits_length() -> None:
    client = TestClient(app)
    payload: Dict[str, Any] = {"query_text": "q", "top_k": 3}
    resp = client.post("/search", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data") or {}
    hits = data.get("hits") or []
    assert data.get("affected") == len(hits) == 0


