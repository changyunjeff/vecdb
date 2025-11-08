from __future__ import annotations

from typing import Any, Dict

import pytest

from vecdb.utils import map_filter_dsl


def test_map_filter_dsl_chroma_mapping_basic_ops() -> None:
    dsl: Dict[str, Any] = {
        "op": "and",
        "filters": [
            {"field": "lang", "op": "eq", "value": "zh"},
            {"field": "score", "op": "gte", "value": 0.8},
        ],
    }
    out = map_filter_dsl("chroma", dsl)
    assert out == {
        "$and": [
            {"lang": {"$eq": "zh"}},
            {"score": {"$gte": 0.8}},
        ]
    }


@pytest.mark.parametrize("provider", ["chroma", "pinecone", "weaviate"])
def test_map_filter_dsl_valid_providers(provider: str) -> None:
    out = map_filter_dsl(provider, {"op": "and", "filters": []})
    assert isinstance(out, dict)


def test_map_filter_dsl_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        _ = map_filter_dsl("unknown", {"op": "and"})
    with pytest.raises(ValueError):
        _ = map_filter_dsl("chroma", [1, 2, 3])  # type: ignore[arg-type]


