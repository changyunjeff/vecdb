from __future__ import annotations

from vecdb.adapters.weaviate import WeaviateAdapter
from vecdb.config import VectorDBConfig
from vecdb.interfaces import UpsertResult, VectorRecord


def test_weaviate_upsert_noop_counts() -> None:
    cfg = VectorDBConfig(provider="weaviate", index_name="demo")
    client = WeaviateAdapter(cfg)

    records = [
        VectorRecord(id="a", metadata={"k": 1}),
        VectorRecord(id="b", metadata={"k": 2}),
    ]
    res = client.upsert(records)
    assert isinstance(res, UpsertResult)
    assert res.inserted == len(records)
    assert res.updated == 0
    assert res.failed == 0
    assert isinstance(res.elapsed_ms, int)


def test_weaviate_upsert_texts_noop_counts() -> None:
    cfg = VectorDBConfig(provider="weaviate", index_name="demo")
    client = WeaviateAdapter(cfg)

    ids = ["x1", "x2", "x3"]
    texts = ["t1", "t2", "t3"]
    res = client.upsert_texts(ids=ids, texts=texts)
    assert isinstance(res, UpsertResult)
    assert res.inserted == len(ids)
    assert res.updated == 0
    assert res.failed == 0
    assert isinstance(res.elapsed_ms, int)


