from __future__ import annotations

from typing import Any, Dict

from vecdb.utils import flatten_metadata


def test_flatten_simple_nested() -> None:
    src: Dict[str, Any] = {"author": {"name": "A", "age": 30}, "title": "T"}
    out = flatten_metadata(src)
    assert out == {"author_name": "A", "author_age": 30, "title": "T"}


def test_flatten_deep_nested_and_list_preserved() -> None:
    src: Dict[str, Any] = {"a": {"b": {"c": 1}}, "meta": {"tags": ["x", "y"], "flag": True}}
    out = flatten_metadata(src)
    assert out["a_b_c"] == 1
    assert out["meta_flag"] is True
    # lists are preserved as leaf values
    assert out["meta_tags"] == ["x", "y"]


def test_flatten_raises_on_non_dict() -> None:
    try:
        _ = flatten_metadata([1, 2, 3])  # type: ignore[arg-type]
        assert False, "Expected ValueError"
    except ValueError:
        pass


