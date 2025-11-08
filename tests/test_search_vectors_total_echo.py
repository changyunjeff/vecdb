from __future__ import annotations

from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def _assert_vectors_total_field(data: Dict[str, Any]) -> None:
    assert "vectors_total" in data
    v = data.get("vectors_total")
    assert v is None or (isinstance(v, int) and v >= 0)


def test_search_vectors_total_echo_sync() -> None:
    client = TestClient(app)
    resp = client.post("/search", json={"query_text": "hello", "top_k": 1})
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data") or {}
    _assert_vectors_total_field(data)


def test_search_vectors_total_echo_async() -> None:
    client = TestClient(app)
    resp = client.post("/search/async", json={"query_text": "hello", "top_k": 1})
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data") or {}
    _assert_vectors_total_field(data)


