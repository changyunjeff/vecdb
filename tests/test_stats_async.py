from __future__ import annotations

from fastapi.testclient import TestClient

from service.http_app import app


def test_stats_async_returns_schema() -> None:
    client = TestClient(app)
    resp = client.get("/stats/async")
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data", {})
    assert "vectors" in data
    assert "index_size_bytes" in data
    assert "provider" in data


