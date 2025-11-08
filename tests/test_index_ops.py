from __future__ import annotations

from fastapi.testclient import TestClient

from service.http_app import app


def test_index_lifecycle_endpoints_return_ok() -> None:
    client = TestClient(app)

    r_create = client.post("/index/create")
    assert r_create.status_code == 200
    b1 = r_create.json()
    assert b1.get("code") == 0
    assert "created" in b1.get("data", {})

    r_opt = client.post("/index/optimize")
    assert r_opt.status_code == 200
    b2 = r_opt.json()
    assert b2.get("code") == 0
    assert "optimized" in b2.get("data", {})

    r_drop = client.post("/index/drop")
    assert r_drop.status_code == 200
    b3 = r_drop.json()
    assert b3.get("code") == 0
    assert "dropped" in b3.get("data", {})


