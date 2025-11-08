from __future__ import annotations

from typing import Any, Dict

import pytest

from vecdb.config import VectorDBConfig
from vecdb.adapters.weaviate import WeaviateAdapter
import vecdb.utils as utils_mod


def test_weaviate_delete_by_filter_calls_map(monkeypatch: pytest.MonkeyPatch) -> None:
    called: Dict[str, Any] = {}

    def _fake_map(provider: str, dsl: Dict[str, Any]) -> Dict[str, Any]:
        called["provider"] = provider
        called["dsl"] = dsl
        return {"where": "ok"}

    monkeypatch.setattr(utils_mod, "map_filter_dsl", _fake_map)

    cfg = VectorDBConfig(provider="weaviate", index_name="demo")
    adapter = WeaviateAdapter(cfg)

    filt: Dict[str, Any] = {"op": "and", "filters": [{"field": "lang", "op": "eq", "value": "zh"}]}
    deleted = adapter.delete_by_filter(filt)

    assert deleted == 0
    assert called["provider"] == "weaviate"
    assert called["dsl"] == filt


