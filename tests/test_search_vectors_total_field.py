from __future__ import annotations

from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def test_search_vectors_total_present_and_integer() -> None:
    client = TestClient(app)
    payload: Dict[str, Any] = {"query_text": "hello", "top_k": 5}
    resp = client.post("/search", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data") or {}
    assert "vectors_total" in data
    vt = data.get("vectors_total")
    # In skeleton adapters, stats().vectors should be 0
    assert isinstance(vt, int)
    assert vt >= 0


