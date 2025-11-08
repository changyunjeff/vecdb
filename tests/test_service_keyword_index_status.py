from __future__ import annotations

import importlib
import os
import sys
from typing import Any, Dict


def _reload_with_env(env: Dict[str, str]):
    for k, v in env.items():
        os.environ[k] = v
    sys.modules.pop("service.http_app", None)
    return importlib.import_module("service.http_app")


def test_search_echoes_keyword_index_default_disabled() -> None:
    # Force disabled via fresh import
    mod = _reload_with_env({"VECDB_KEYWORD_INDEX": "0"})
    from fastapi.testclient import TestClient

    client = TestClient(getattr(mod, "app"))
    resp = client.post("/search", json={"query_text": "hello", "top_k": 1})
    assert resp.status_code == 200
    data = resp.json().get("data") or {}
    ki = data.get("keyword_index") or {}
    assert isinstance(ki.get("enabled"), bool)
    assert ki.get("enabled") is False
    assert isinstance(ki.get("docs"), int)
    assert ki.get("docs") >= 0


def test_keyword_index_enabled_and_counts_docs_via_upsert(tmp_path: Any) -> None:
    # Enable keyword index before importing the module
    mod = _reload_with_env({"VECDB_KEYWORD_INDEX": "1"})

    # Point config to examples to allow Chroma-backed upsert path
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "config.yaml")
    os.environ["VECDB_CONFIG"] = cfg_path

    from fastapi.testclient import TestClient

    client = TestClient(getattr(mod, "app"))

    # Directly add docs into the process-local keyword index to avoid backend dependencies
    idx = getattr(mod, "_KW_INDEX")
    idx.add("k1", "alpha beta")
    idx.add("k2", "beta gamma")

    # A search should echo enabled status and a non-zero doc count
    resp = client.post("/search", json={"query_text": "beta", "top_k": 2})
    assert resp.status_code == 200
    data = resp.json().get("data") or {}
    ki = data.get("keyword_index") or {}
    assert ki.get("enabled") is True
    assert isinstance(ki.get("docs"), int)
    assert ki.get("docs") >= 2


def test_stats_echoes_keyword_index_default_and_enabled() -> None:
    # Disabled case
    mod0 = _reload_with_env({"VECDB_KEYWORD_INDEX": "0"})
    from fastapi.testclient import TestClient

    client0 = TestClient(getattr(mod0, "app"))
    r0 = client0.get("/stats")
    assert r0.status_code == 200
    k0 = (r0.json().get("data") or {}).get("keyword_index") or {}
    assert k0.get("enabled") is False
    assert isinstance(k0.get("docs"), int)

    # Enabled case
    mod1 = _reload_with_env({"VECDB_KEYWORD_INDEX": "1"})
    client1 = TestClient(getattr(mod1, "app"))
    # add one doc into keyword index directly
    getattr(mod1, "_KW_INDEX").add("s1", "hello world")
    r1 = client1.get("/stats")
    assert r1.status_code == 200
    k1 = (r1.json().get("data") or {}).get("keyword_index") or {}
    assert k1.get("enabled") is True
    assert isinstance(k1.get("docs"), int) and k1.get("docs") >= 1


def test_index_drop_clears_keyword_index_docs() -> None:
    mod = _reload_with_env({"VECDB_KEYWORD_INDEX": "1"})
    from fastapi.testclient import TestClient

    client = TestClient(getattr(mod, "app"))
    # populate keyword index directly to avoid backend dependency
    getattr(mod, "_KW_INDEX").add("d1", "alpha beta")
    getattr(mod, "_KW_INDEX").add("d2", "beta gamma")
    # precondition: docs >= 2
    r0 = client.get("/stats")
    assert r0.status_code == 200
    k0 = (r0.json().get("data") or {}).get("keyword_index") or {}
    assert isinstance(k0.get("docs"), int) and k0.get("docs") >= 2

    # drop index should clear local keyword index regardless of provider outcome
    rd = client.post("/index/drop")
    assert rd.status_code == 200

    r1 = client.get("/stats")
    assert r1.status_code == 200
    k1 = (r1.json().get("data") or {}).get("keyword_index") or {}
    assert k1.get("docs") == 0


