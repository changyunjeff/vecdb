from __future__ import annotations

import json
from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def test_search_alpha_beta_gamma_env_override(monkeypatch: Any, tmp_path: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    monkeypatch.setenv("VECDB_CONFIG", str(cfg_path))
    monkeypatch.setenv("VECDB_SEARCH_ALPHA", "0.11")
    monkeypatch.setenv("VECDB_SEARCH_BETA", "0.22")
    monkeypatch.setenv("VECDB_SEARCH_GAMMA", "0.33")

    client = TestClient(app)
    payload: Dict[str, Any] = {"top_k": 5, "query_text": "x"}
    resp = client.post("/search", json=payload)
    assert resp.status_code == 200
    data = resp.json().get("data") or {}
    assert data.get("alpha") == 0.11
    assert data.get("beta") == 0.22
    assert data.get("gamma") == 0.33


