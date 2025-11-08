from __future__ import annotations

from fastapi.testclient import TestClient

from service.http_app import app


def test_delete_by_ids_returns_schema() -> None:
    client = TestClient(app)
    resp = client.post("/delete", json={"ids": ["a", "b"]})
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    assert "deleted" in body.get("data", {})


def test_delete_by_metadata_filter_returns_schema() -> None:
    client = TestClient(app)
    resp = client.post("/delete", json={"metadata_filter": {"tag": "x"}})
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    assert "deleted" in body.get("data", {})


