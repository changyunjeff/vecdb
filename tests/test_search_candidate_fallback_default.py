from __future__ import annotations

import json
import os
from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def test_search_candidate_k_defaults_without_config(monkeypatch: Any, tmp_path: Any) -> None:
    # Create a minimal JSON config without search.candidate_k
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    # Point service to this config file
    monkeypatch.setenv("VECDB_CONFIG", str(cfg_path))

    client = TestClient(app)
    # top_k=60 → default candidate_k=max(5*60, 200)=300
    payload: Dict[str, Any] = {"top_k": 60, "query_text": "x"}
    resp = client.post("/search", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data") or {}
    assert data.get("top_k") == 60
    assert data.get("candidate_k") == 300


