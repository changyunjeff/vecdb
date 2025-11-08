from __future__ import annotations

import json
import os
from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def test_search_candidate_k_env_overrides_when_not_in_request(monkeypatch: Any, tmp_path: Any) -> None:
    # Minimal config without search.candidate_k
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    # Point service to this config and set ENV override
    monkeypatch.setenv("VECDB_CONFIG", str(cfg_path))
    monkeypatch.setenv("VECDB_SEARCH_CANDIDATE_K", "333")

    client = TestClient(app)
    payload: Dict[str, Any] = {"top_k": 5, "query_text": "x"}
    resp = client.post("/search", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data") or {}
    assert data.get("top_k") == 5
    assert data.get("candidate_k") == 333


