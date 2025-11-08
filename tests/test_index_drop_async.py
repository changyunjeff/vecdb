from __future__ import annotations

from fastapi.testclient import TestClient

from service.http_app import app


def test_index_drop_async_returns_schema() -> None:
    client = TestClient(app)
    resp = client.post("/index/drop/async")
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    assert "dropped" in body.get("data", {})


