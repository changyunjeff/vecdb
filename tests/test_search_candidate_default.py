from __future__ import annotations

import os
from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def test_search_candidate_k_falls_back_to_config(monkeypatch: Any) -> None:
    # Use example config which now defines search.candidate_k: 200
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "config.yaml")
    monkeypatch.setenv("VECDB_CONFIG", config_path)

    client = TestClient(app)
    payload: Dict[str, Any] = {"top_k": 5, "query_text": "x"}

    resp = client.post("/search", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data") or {}
    assert data.get("top_k") == 5
    assert data.get("candidate_k") == 200



