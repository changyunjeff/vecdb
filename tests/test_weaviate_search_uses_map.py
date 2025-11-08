from __future__ import annotations

from typing import Any, Dict, Optional

import pytest

from vecdb.config import VectorDBConfig
from vecdb.interfaces import SearchQuery
from vecdb.adapters.weaviate import WeaviateAdapter
import vecdb.utils as utils_mod


def test_weaviate_search_uses_map(monkeypatch: pytest.MonkeyPatch) -> None:
    called: Dict[str, Any] = {}

    def _fake_map(provider: str, dsl: Dict[str, Any]) -> Dict[str, Any]:
        called["provider"] = provider
        called["dsl"] = dsl
        return {"where": "ok"}

    monkeypatch.setattr(utils_mod, "map_filter_dsl", _fake_map)

    cfg = VectorDBConfig(provider="weaviate", index_name="demo")
    adapter = WeaviateAdapter(cfg)

    dsl: Dict[str, Any] = {"op": "and", "filters": [{"field": "lang", "op": "eq", "value": "zh"}]}
    q = SearchQuery(query_vector=[0.0], top_k=3, metadata_filter=dsl)

    out = adapter.search(q)

    assert out == []
    assert called["provider"] == "weaviate"
    assert called["dsl"] == dsl


