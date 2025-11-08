from __future__ import annotations

from fastapi.testclient import TestClient

from service.http_app import app


def test_search_top_k_must_be_positive() -> None:
    client = TestClient(app)
    resp = client.post(
        "/search",
        json={"query_text": "x", "top_k": 0},
    )
    assert resp.status_code == 422


