from __future__ import annotations

import logging
import os
import tempfile
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from service.http_app import app


def _make_config(tmpdir: str, write_cfg: Dict[str, Any]) -> str:
    """Create a temporary YAML config file with extras.write overrides."""
    import yaml  # type: ignore

    content: Dict[str, Any] = {
        "provider": "weaviate",
        "index_name": "demo",
        "embedding": {"dimension": 3},
        "extras": {"write": write_cfg},
    }
    path = os.path.join(tmpdir, "cfg.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(content, f, allow_unicode=True)
    return path


def _items(n: int) -> List[Dict[str, Any]]:
    return [{"id": f"id{i}", "text": f"t{i}"} for i in range(n)]


def test_upsert_uses_batch_logging(monkeypatch: Any, caplog: pytest.LogCaptureFixture) -> None:
    with tempfile.TemporaryDirectory() as td:
        cfg = _make_config(td, {"upsert_batch": 3})
        monkeypatch.setenv("VECDB_CONFIG", cfg)
        client = TestClient(app)
        with caplog.at_level(logging.INFO):
            resp = client.post("/upsert", json={"items": _items(7)})
        assert resp.status_code == 200
        # Expect a batch log with event=upsert_batch and batches=3
        events = [(rec.msg, getattr(rec, "event", None), getattr(rec, "batches", None)) for rec in caplog.records]
        assert any(msg == "upsert_batch" and ev == "upsert_batch" and int(b) == 3 for msg, ev, b in events)


def test_upsert_triggers_optimize_threshold(monkeypatch: Any, caplog: pytest.LogCaptureFixture) -> None:
    with tempfile.TemporaryDirectory() as td:
        cfg = _make_config(td, {"upsert_batch": 2, "optimize_index_threshold": 4})
        monkeypatch.setenv("VECDB_CONFIG", cfg)
        client = TestClient(app)
        # Two requests: 2 inserts each → second call should trigger optimize
        with caplog.at_level(logging.INFO):
            r1 = client.post("/upsert", json={"items": _items(2)})
            r2 = client.post("/upsert", json={"items": _items(2)})
        assert r1.status_code == 200 and r2.status_code == 200
        events = [(rec.msg, getattr(rec, "event", None), getattr(rec, "triggered", None)) for rec in caplog.records]
        assert any(msg == "write_optimize" and ev == "write_optimize" and bool(trig) for msg, ev, trig in events)


