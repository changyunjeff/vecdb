from __future__ import annotations

from typing import Any, Dict

from vecdb.utils import map_filter_dsl


def test_pinecone_mapping_and_basic_ops() -> None:
    dsl: Dict[str, Any] = {
        "op": "and",
        "filters": [
            {"field": "lang", "op": "eq", "value": "zh"},
            {"field": "score", "op": "gte", "value": 0.8},
        ],
    }
    out = map_filter_dsl("pinecone", dsl)
    assert out == {
        "$and": [
            {"lang": {"$eq": "zh"}},
            {"score": {"$gte": 0.8}},
        ]
    }


def test_pinecone_mapping_or_in_between_exists() -> None:
    dsl: Dict[str, Any] = {
        "op": "or",
        "filters": [
            {"field": "tag", "op": "in", "value": ["nlp", "cv"]},
            {"field": "ts", "op": "between", "value": [100, 200]},
            {"field": "meta_flag", "op": "exists", "value": True},
        ],
    }
    out = map_filter_dsl("pinecone", dsl)
    assert out == {
        "$or": [
            {"tag": {"$in": ["nlp", "cv"]}},
            {"ts": {"$gte": 100, "$lte": 200}},
            {"meta_flag": {"$exists": True}},
        ]
    }


