from __future__ import annotations

from fastapi.testclient import TestClient

from service.http_app import app
from vecdb import create_client
from vecdb.config import VectorDBConfig


def test_stats_returns_schema() -> None:
    client = TestClient(app)
    resp = client.get("/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("code") == 0
    data = body.get("data", {})
    assert "vectors" in data
    assert "index_size_bytes" in data
    assert "provider" in data


def test_adapter_stats_minimal() -> None:
    cfg = VectorDBConfig(provider="chroma", index_name="demo")
    cli = create_client(cfg)
    st = cli.stats()
    assert st.vectors == 0
    assert st.index_size_bytes is None
    assert st.provider == "chroma"
    assert isinstance(st.elapsed_ms, int)

