from __future__ import annotations

from fastapi.testclient import TestClient

from service.http_app import app


def test_search_requires_query_text_or_vector() -> None:
    client = TestClient(app)
    resp = client.post("/search", json={"top_k": 3})
    # Pydantic validation error should trigger 422
    assert resp.status_code == 422


