from __future__ import annotations

import json
from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def test_search_alpha_beta_gamma_from_config(monkeypatch: Any, tmp_path: Any) -> None:
    cfg: Dict[str, Any] = {
        "provider": "chroma",
        "index_name": "demo",
        "search": {"alpha": 0.9, "beta": 0.1, "gamma": 0.2},
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("VECDB_CONFIG", str(cfg_path))

    client = TestClient(app)
    resp = client.post(
        "/search",
        json={"query_text": "q", "top_k": 3},
    )
    assert resp.status_code == 200
    data = resp.json().get("data") or {}
    assert data.get("alpha") == 0.9
    assert data.get("beta") == 0.1
    assert data.get("gamma") == 0.2


