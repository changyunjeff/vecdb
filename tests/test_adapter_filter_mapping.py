from __future__ import annotations

from typing import Any, Dict, Optional

import types
import pytest

from vecdb.config import VectorDBConfig
from vecdb.interfaces import SearchQuery
from vecdb.adapters.chroma import ChromaAdapter
from vecdb.adapters.pinecone import PineconeAdapter
from vecdb.adapters.weaviate import WeaviateAdapter
import vecdb.utils as utils_mod


def test_chroma_delete_by_filter_uses_map(monkeypatch: pytest.MonkeyPatch) -> None:
    called: Dict[str, Any] = {}

    def _fake_map(provider: str, dsl: Dict[str, Any]) -> Dict[str, Any]:
        called["provider"] = provider
        called["dsl"] = dsl
        return {"mapped": True}

    monkeypatch.setattr(utils_mod, "map_filter_dsl", _fake_map)

    class _DummyCol:
        def __init__(self) -> None:
            self.last_where: Optional[Dict[str, Any]] = None

        def delete(self, *, where: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            self.last_where = where
            return {"ids": ["a"]}

    cfg = VectorDBConfig(provider="chroma", index_name="demo")
    adapter = ChromaAdapter(cfg)

    dummy = _DummyCol()
    monkeypatch.setattr(adapter, "_ensure_collection", lambda: dummy)

    dsl = {"op": "and", "filters": [{"field": "lang", "op": "eq", "value": "zh"}]}
    deleted = adapter.delete_by_filter(dsl)

    assert deleted == 1
    assert called["provider"] == "chroma"
    assert called["dsl"] == dsl
    assert dummy.last_where == {"mapped": True}


def test_pinecone_search_uses_map(monkeypatch: pytest.MonkeyPatch) -> None:
    called: Dict[str, Any] = {}

    def _fake_map(provider: str, dsl: Dict[str, Any]) -> Dict[str, Any]:
        called["provider"] = provider
        called["dsl"] = dsl
        return {"mapped": True}

    monkeypatch.setattr(utils_mod, "map_filter_dsl", _fake_map)

    class _DummyIndex:
        def __init__(self) -> None:
            self.last_filter: Optional[Dict[str, Any]] = None

        def query(
            self,
            *,
            vector: Any,
            top_k: int,
            namespace: Optional[str],
            filter: Optional[Dict[str, Any]],
            include_metadata: bool,
        ) -> Dict[str, Any]:
            self.last_filter = filter
            return {"matches": []}

    cfg = VectorDBConfig(provider="pinecone", index_name="demo")
    adapter = PineconeAdapter(cfg)
    dummy = _DummyIndex()
    monkeypatch.setattr(adapter, "_ensure_index", lambda: dummy)

    dsl = {"op": "and", "filters": [{"field": "lang", "op": "eq", "value": "zh"}]}
    q = SearchQuery(query_vector=[0.0], top_k=3, metadata_filter=dsl)
    out = adapter.search(q)

    assert out == []
    assert called["provider"] == "pinecone"
    assert called["dsl"] == dsl
    assert dummy.last_filter == {"mapped": True}


def test_weaviate_delete_by_filter_calls_map(monkeypatch: pytest.MonkeyPatch) -> None:
    called: Dict[str, Any] = {}

    def _fake_map(provider: str, dsl: Dict[str, Any]) -> Dict[str, Any]:
        called["provider"] = provider
        called["dsl"] = dsl
        return {"where": "ok"}

    monkeypatch.setattr(utils_mod, "map_filter_dsl", _fake_map)

    cfg = VectorDBConfig(provider="weaviate", index_name="demo")
    adapter = WeaviateAdapter(cfg)
    dsl = {"op": "and", "filters": [{"field": "lang", "op": "eq", "value": "zh"}]}

    deleted = adapter.delete_by_filter(dsl)

    assert deleted == 0
    assert called["provider"] == "weaviate"
    assert called["dsl"] == dsl


