from __future__ import annotations

from typing import List

from vecdb.adapters.weaviate import WeaviateAdapter
from vecdb.config import VectorDBConfig
from vecdb.interfaces import SearchQuery, SearchResult


def test_weaviate_search_noop_with_text() -> None:
    cfg = VectorDBConfig(provider="weaviate", index_name="demo")
    client = WeaviateAdapter(cfg)

    query = SearchQuery(query_text="hello world", top_k=5)
    results: List[SearchResult] = client.search(query)
    assert isinstance(results, list)
    assert len(results) == 0


def test_weaviate_search_noop_with_vector_and_filter() -> None:
    cfg = VectorDBConfig(provider="weaviate", index_name="demo")
    client = WeaviateAdapter(cfg)

    query = SearchQuery(
        query_vector=[0.1, 0.2, 0.3],
        top_k=3,
        metadata_filter={"op": "and", "filters": [{"field": "lang", "op": "eq", "value": "en"}]},
        search_params={"candidate_k": 10, "alpha": 0.7, "beta": 0.3},
    )
    results: List[SearchResult] = client.search(query)
    assert isinstance(results, list)
    assert len(results) == 0


