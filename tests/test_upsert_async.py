from __future__ import annotations

import os
from typing import Any, Dict

from fastapi.testclient import TestClient

from service.http_app import app


def test_upsert_async_dimension_mismatch_returns_10001(monkeypatch: Any) -> None:
    # Use example config with embedding.dimension=384 to force mismatch
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "config.yaml")
    monkeypatch.setenv("VECDB_CONFIG", config_path)

    client = TestClient(app)

    payload: Dict[str, Any] = {
        "items": [
            {
                "id": "a",
                # length 2 vector vs expected 384 from config → triggers DimensionMismatchError
                "vector": [0.1, 0.2],
            }
        ]
    }

    resp = client.post("/upsert/async", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 10001
    assert body.get("message") == "维度不匹配"
    assert isinstance(body.get("trace_id"), str)
    assert isinstance(body.get("elapsed_ms"), int)
    assert body.get("attempts") == 1
    assert body.get("data") == {"inserted": 0, "updated": 0, "failed": 1}


