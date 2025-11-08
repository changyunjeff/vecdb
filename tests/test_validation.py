from __future__ import annotations

import pytest

from vecdb.adapters.base import BaseAdapter
from vecdb.config import EmbeddingConfig, VectorDBConfig
from vecdb.errors import DimensionMismatchError


def _make_cfg_with_dim(dim: int) -> VectorDBConfig:
    return VectorDBConfig(provider="chroma", index_name="t", embedding=EmbeddingConfig(dimension=dim))


def test_upsert_raises_dimension_mismatch_before_not_implemented():
    cfg = _make_cfg_with_dim(3)
    adapter = BaseAdapter(cfg)
    # vector has wrong length 2 vs expected 3
    records = [
        # Using dict-like init for pydantic model VectorRecord
        {"id": "a", "vector": [1.0, 2.0]},
    ]
    from vecdb.interfaces import VectorRecord  # import here to avoid unused on some envs

    with pytest.raises(DimensionMismatchError):
        adapter.upsert([VectorRecord(**r) for r in records])


def test_upsert_texts_metadata_length_mismatch():
    cfg = _make_cfg_with_dim(3)
    adapter = BaseAdapter(cfg)
    ids = ["a", "b"]
    texts = ["x", "y"]
    bad_metadata = [{"k": 1}]  # length 1 vs 2
    with pytest.raises(ValueError):
        adapter.upsert_texts(ids, texts, metadata=bad_metadata)


def test_upsert_texts_metadata_items_must_be_dict():
    cfg = _make_cfg_with_dim(3)
    adapter = BaseAdapter(cfg)
    ids = ["a"]
    texts = ["x"]
    with pytest.raises(ValueError):
        adapter.upsert_texts(ids, texts, metadata=["not-dict"])  # type: ignore[list-item]


