from __future__ import annotations

from vecdb.config import VectorDBConfig
from vecdb.adapters.weaviate import WeaviateAdapter


def test_weaviate_initialize_noop() -> None:
    cfg = VectorDBConfig(provider="weaviate", index_name="demo")
    client = WeaviateAdapter(cfg)
    assert client.initialize() is None


def test_weaviate_create_or_open_index_noop() -> None:
    cfg = VectorDBConfig(provider="weaviate", index_name="demo")
    client = WeaviateAdapter(cfg)
    assert client.create_or_open_index() is None


def test_weaviate_drop_index_noop() -> None:
    cfg = VectorDBConfig(provider="weaviate", index_name="demo")
    client = WeaviateAdapter(cfg)
    assert client.drop_index() is None


def test_weaviate_optimize_index_noop() -> None:
    cfg = VectorDBConfig(provider="weaviate", index_name="demo")
    client = WeaviateAdapter(cfg)
    assert client.optimize_index() is None


