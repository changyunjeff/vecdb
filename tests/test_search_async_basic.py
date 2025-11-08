from __future__ import annotations

from typing import List

from fastapi.testclient import TestClient

from service.http_app import app


def _unit_vector(dim: int, idx: int) -> List[float]:
    v = [0.0] * dim
    v[idx] = 1.0
    return v


def test_search_async_by_vector_returns_schema() -> None:
    client = TestClient(app)
    v1 = _unit_vector(4, 0)
    resp = client.post(
        "/search/async",
        json={
            "query_vector": v1,
            "top_k": 3,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data", {})
    assert isinstance(data.get("hits"), list)
    assert data.get("top_k") == 3
    assert "candidate_k" in data
    assert "vectors_total" in data


