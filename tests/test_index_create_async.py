from __future__ import annotations

from fastapi.testclient import TestClient

from service.http_app import app


def test_index_create_async_returns_schema() -> None:
    client = TestClient(app)
    resp = client.post("/index/create/async")
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    assert "created" in body.get("data", {})


