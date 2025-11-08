from __future__ import annotations

from fastapi.testclient import TestClient

from service.http_app import app


def test_healthz_returns_ok() -> None:
    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    assert body.get("message") == "ok"
    assert isinstance(body.get("trace_id"), str)
    assert isinstance(body.get("elapsed_ms"), int)
    assert body.get("attempts") == 1
    assert body.get("data") == {"status": "ok"}


