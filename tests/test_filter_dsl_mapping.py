from __future__ import annotations

from typing import Any, Dict

from vecdb.utils import map_filter_dsl


def test_pinecone_filter_mapping_complex() -> None:
    dsl: Dict[str, Any] = {
        "op": "and",
        "filters": [
            {"field": "lang", "op": "eq", "value": "en"},
            {
                "op": "or",
                "filters": [
                    {"field": "score", "op": "gte", "value": 0.8},
                    {"field": "score", "op": "lte", "value": 0.2},
                ],
            },
            {"field": "tag", "op": "in", "value": ["a", "b"]},
            {"field": "age", "op": "between", "value": [18, 30]},
            {"field": "flag", "op": "exists", "value": True},
        ],
    }

    mapped = map_filter_dsl("pinecone", dsl)
    assert mapped == {
        "$and": [
            {"lang": {"$eq": "en"}},
            {"$or": [
                {"score": {"$gte": 0.8}},
                {"score": {"$lte": 0.2}},
            ]},
            {"tag": {"$in": ["a", "b"]}},
            {"age": {"$gte": 18, "$lte": 30}},
            {"flag": {"$exists": True}},
        ]
    }


def test_chroma_filter_mapping_prunes_unsupported_ops() -> None:
    dsl: Dict[str, Any] = {
        "op": "and",
        "filters": [
            {"field": "lang", "op": "eq", "value": "en"},
            {"field": "age", "op": "between", "value": [18, 30]},  # unsupported
            {"field": "tag", "op": "in", "value": ["a", "b"]},
        ],
    }
    mapped = map_filter_dsl("chroma", dsl)
    # 'between' branch should be pruned; others mapped
    assert mapped == {
        "$and": [
            {"lang": {"$eq": "en"}},
            {"tag": {"$in": ["a", "b"]}},
        ]
    }


def test_weaviate_filter_mapping_in_between_prefix_and_types() -> None:
    dsl: Dict[str, Any] = {
        "op": "and",
        "filters": [
            {"field": "lang", "op": "eq", "value": "en"},
            {"field": "score", "op": "gt", "value": 0.5},
            {"field": "flag", "op": "eq", "value": True},
            {"field": "tag", "op": "in", "value": ["a", "b"]},
            {"field": "age", "op": "between", "value": [18, 30]},
            {"field": "source", "op": "prefix", "value": "wiki:"},
            {"field": "title", "op": "like", "value": "AI*"},
        ],
    }

    mapped = map_filter_dsl("weaviate", dsl)
    assert mapped["operator"] == "And"
    ops = mapped["operands"]

    # lang == "en" => valueString
    assert {"path": ["lang"], "operator": "Equal", "valueString": "en"} in ops

    # score > 0.5 => valueNumber
    assert {"path": ["score"], "operator": "GreaterThan", "valueNumber": 0.5} in ops

    # flag == True => valueBoolean
    assert {"path": ["flag"], "operator": "Equal", "valueBoolean": True} in ops

    # in => Or of Equals
    in_node = next(o for o in ops if o.get("operator") == "Or")
    assert {"path": ["tag"], "operator": "Equal", "valueString": "a"} in in_node["operands"]
    assert {"path": ["tag"], "operator": "Equal", "valueString": "b"} in in_node["operands"]

    # between => And [>=, <=]
    between_node = next(o for o in ops if o.get("operator") == "And" and any(
        isinstance(x.get("valueNumber"), (int, float)) for x in o.get("operands", [])
    ))
    ge = {"path": ["age"], "operator": "GreaterThanEqual", "valueNumber": 18}
    le = {"path": ["age"], "operator": "LessThanEqual", "valueNumber": 30}
    assert ge in between_node["operands"] and le in between_node["operands"]

    # prefix => Like with trailing '*'
    assert {"path": ["source"], "operator": "Like", "valueText": "wiki:*"} in ops

    # like => Like as-is
    assert {"path": ["title"], "operator": "Like", "valueText": "AI*"} in ops


def test_weaviate_filter_mapping_exists_true_false() -> None:
    dsl_true = {"field": "meta", "op": "exists", "value": True}
    mapped_true = map_filter_dsl("weaviate", dsl_true)
    assert mapped_true == {"path": ["meta"], "operator": "IsNull", "valueBoolean": False}

    dsl_false = {"field": "meta", "op": "exists", "value": False}
    mapped_false = map_filter_dsl("weaviate", dsl_false)
    assert mapped_false == {"path": ["meta"], "operator": "IsNull", "valueBoolean": True}

