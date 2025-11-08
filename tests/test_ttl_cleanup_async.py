from __future__ import annotations

from fastapi.testclient import TestClient

from service.http_app import app


def test_ttl_cleanup_async_returns_schema() -> None:
    client = TestClient(app)
    resp = client.post("/ttl/cleanup/async")
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    assert body.get("message") == "未实现"
    assert "trace_id" in body
    assert isinstance(body.get("elapsed_ms"), int)
    assert body.get("attempts") == 1
    assert body.get("data") == {"deleted": 0}


