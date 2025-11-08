from __future__ import annotations

from typing import Any, Dict

from vecdb.utils import map_filter_dsl


def test_chroma_mapping_and_basic_ops() -> None:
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


def test_chroma_mapping_or_in() -> None:
    dsl: Dict[str, Any] = {
        "op": "or",
        "filters": [
            {"field": "tag", "op": "in", "value": ["nlp", "cv"]},
            {"field": "lang", "op": "ne", "value": "en"},
        ],
    }
    out = map_filter_dsl("chroma", dsl)
    assert out == {
        "$or": [
            {"tag": {"$in": ["nlp", "cv"]}},
            {"lang": {"$ne": "en"}},
        ]
    }


def test_chroma_mapping_unwrap_single_and_or() -> None:
    # Single child under AND should be unwrapped to bare predicate to satisfy Chroma
    dsl_and: Dict[str, Any] = {
        "op": "and",
        "filters": [
            {"field": "lang", "op": "eq", "value": "zh"},
        ],
    }
    out_and = map_filter_dsl("chroma", dsl_and)
    assert out_and == {"lang": {"$eq": "zh"}}

    # Single child under OR should also be unwrapped
    dsl_or: Dict[str, Any] = {
        "op": "or",
        "filters": [
            {"field": "score", "op": "gte", "value": 0.5},
        ],
    }
    out_or = map_filter_dsl("chroma", dsl_or)
    assert out_or == {"score": {"$gte": 0.5}}

