from __future__ import annotations

from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def test_search_resolves_alpha_beta_gamma_from_request_and_defaults() -> None:
    client = TestClient(app)
    payload: Dict[str, Any] = {
        "query_text": "hello",
        "top_k": 4,
        "search_params": {"alpha": 1.2, "beta": "0.25"},  # gamma omitted
    }
    resp = client.post("/search", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data") or {}
    # top-level resolved weights
    assert data.get("alpha") == 1.2
    assert data.get("beta") == 0.25
    # default gamma (no config override in examples)
    assert data.get("gamma") == 0.0
    # original params echoed unchanged
    assert data.get("search_params") == payload["search_params"]


