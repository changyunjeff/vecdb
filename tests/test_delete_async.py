from __future__ import annotations

from fastapi.testclient import TestClient

from service.http_app import app


def test_delete_async_by_ids_returns_schema() -> None:
    client = TestClient(app)
    resp = client.post("/delete/async", json={"ids": ["a", "b"]})
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    assert isinstance(body.get("elapsed_ms"), int)
    assert body.get("attempts") == 1
    assert "trace_id" in body
    assert "deleted" in body.get("data", {})


def test_delete_async_by_metadata_filter_returns_schema() -> None:
    client = TestClient(app)
    resp = client.post("/delete/async", json={"metadata_filter": {"tag": "x"}})
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    assert "deleted" in body.get("data", {})


