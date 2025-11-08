from __future__ import annotations

from typing import Any, Dict

from vecdb.utils import map_filter_dsl


def test_weaviate_mapping_and_basic_ops() -> None:
    dsl: Dict[str, Any] = {
        "op": "and",
        "filters": [
            {"field": "lang", "op": "eq", "value": "zh"},
            {"field": "score", "op": "gte", "value": 0.8},
        ],
    }
    out = map_filter_dsl("weaviate", dsl)
    assert out == {
        "operator": "And",
        "operands": [
            {"path": ["lang"], "operator": "Equal", "valueString": "zh"},
            {"path": ["score"], "operator": "GreaterThanEqual", "valueNumber": 0.8},
        ],
    }


def test_weaviate_mapping_or_in() -> None:
    dsl: Dict[str, Any] = {
        "op": "or",
        "filters": [
            {"field": "tag", "op": "in", "value": ["nlp", "cv"]},
            {"field": "lang", "op": "ne", "value": "en"},
        ],
    }
    out = map_filter_dsl("weaviate", dsl)
    assert out == {
        "operator": "Or",
        "operands": [
            {
                "operator": "Or",
                "operands": [
                    {"path": ["tag"], "operator": "Equal", "valueString": "nlp"},
                    {"path": ["tag"], "operator": "Equal", "valueString": "cv"},
                ],
            },
            {"path": ["lang"], "operator": "NotEqual", "valueString": "en"},
        ],
    }


def test_weaviate_mapping_between_number_range() -> None:
    dsl: Dict[str, Any] = {
        "op": "and",
        "filters": [
            {"field": "score", "op": "between", "value": [0.5, 0.9]},
        ],
    }
    out = map_filter_dsl("weaviate", dsl)
    assert out == {
        "operator": "And",
        "operands": [
            {
                "operator": "And",
                "operands": [
                    {"path": ["score"], "operator": "GreaterThanEqual", "valueNumber": 0.5},
                    {"path": ["score"], "operator": "LessThanEqual", "valueNumber": 0.9},
                ],
            }
        ],
    }


def test_weaviate_mapping_like_basic() -> None:
    dsl: Dict[str, Any] = {"op": "and", "filters": [{"field": "source", "op": "like", "value": "news*"}]}
    out = map_filter_dsl("weaviate", dsl)
    assert out == {
        "operator": "And",
        "operands": [
            {"path": ["source"], "operator": "Like", "valueText": "news*"},
        ],
    }


def test_weaviate_mapping_prefix_or() -> None:
    dsl: Dict[str, Any] = {
        "op": "or",
        "filters": [
            {"field": "source", "op": "prefix", "value": "wiki:"},
            {"field": "source", "op": "prefix", "value": "news:"},
        ],
    }
    out = map_filter_dsl("weaviate", dsl)
    assert out == {
        "operator": "Or",
        "operands": [
            {"path": ["source"], "operator": "Like", "valueText": "wiki:*"},
            {"path": ["source"], "operator": "Like", "valueText": "news:*"},
        ],
    }


def test_weaviate_mapping_contains_any_all_text_array() -> None:
    dsl_any = {"field": "tags", "op": "contains_any", "value": ["nlp", "cv"]}
    out_any = map_filter_dsl("weaviate", dsl_any)
    assert out_any == {
        "path": ["tags"],
        "operator": "ContainsAny",
        "valueTextArray": ["nlp", "cv"],
    }

    dsl_all = {"field": "tags", "op": "contains_all", "value": ["ai", "ml"]}
    out_all = map_filter_dsl("weaviate", dsl_all)
    assert out_all == {
        "path": ["tags"],
        "operator": "ContainsAll",
        "valueTextArray": ["ai", "ml"],
    }


def test_weaviate_mapping_contains_any_all_number_boolean_array() -> None:
    dsl_num_any = {"field": "scores", "op": "contains_any", "value": [1, 2.5, 3]}
    out_num_any = map_filter_dsl("weaviate", dsl_num_any)
    assert out_num_any == {
        "path": ["scores"],
        "operator": "ContainsAny",
        "valueNumberArray": [1, 2.5, 3],
    }

    dsl_num_all = {"field": "scores", "op": "contains_all", "value": [10, 20]}
    out_num_all = map_filter_dsl("weaviate", dsl_num_all)
    assert out_num_all == {
        "path": ["scores"],
        "operator": "ContainsAll",
        "valueNumberArray": [10, 20],
    }

    dsl_bool_any = {"field": "flags", "op": "contains_any", "value": [True, False]}
    out_bool_any = map_filter_dsl("weaviate", dsl_bool_any)
    assert out_bool_any == {
        "path": ["flags"],
        "operator": "ContainsAny",
        "valueBooleanArray": [True, False],
    }

    dsl_mixed = {"field": "mix", "op": "contains_any", "value": ["a", 1]}
    out_mixed = map_filter_dsl("weaviate", dsl_mixed)
    assert out_mixed == {}