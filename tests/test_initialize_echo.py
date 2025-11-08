from __future__ import annotations

import json
from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def test_initialize_echo_dimension_metric(monkeypatch: Any, tmp_path: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {
        "provider": "chroma",
        "index_name": "demo",
        "dimension": 1536,
        "metric": "cosine",
    }
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    monkeypatch.setenv("VECDB_CONFIG", str(cfg_path))

    client = TestClient(app)
    resp = client.post("/initialize", json={"create_if_missing": False})
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data") or {}
    assert data.get("initialized") is True
    assert data.get("provider") == "chroma"
    assert data.get("index_name") == "demo"
    assert data.get("dimension") == 1536
    assert data.get("metric") == "cosine"


