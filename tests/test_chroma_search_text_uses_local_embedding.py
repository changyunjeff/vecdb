from __future__ import annotations

from typing import Any, Dict, List

import pytest

from vecdb.factory import create_client
from vecdb.interfaces import SearchQuery


class _FakeProvider:
    def __init__(self, dim: int = 3) -> None:
        self._dim = dim

    def encode_texts(self, texts: List[str]) -> List[List[float]]:
        # Deterministic small vectors
        return [[float((i % 2) + 1) for i in range(self._dim)] for _ in texts]

    def get_dimension(self) -> int:
        return self._dim


def test_chroma_search_text_uses_local_embedding(monkeypatch: Any) -> None:
    cfg: Dict[str, Any] = {
        "provider": "chroma",
        "index_name": "demo-index",
        "embedding": {"provider": "sentence-transformers", "model_name": "dummy", "dimension": 3},
    }
    client = create_client(cfg)

    # Inject fake embedding provider onto the module symbol used by the adapter
    import vecdb.adapters.chroma as chroma_mod

    monkeypatch.setattr(chroma_mod, "create_embedding_provider", lambda cfg: _FakeProvider(dim=3))

    calls: Dict[str, Any] = {}

    class _FakeCollection:
        def query(
            self,
            *,
            query_embeddings: List[List[float]],
            n_results: int,
            where: Any = None,
            include: Any = None,
        ) -> Dict[str, Any]:
            # Capture and validate the embedded query vector
            calls["query_embeddings"] = query_embeddings
            assert isinstance(query_embeddings, list) and len(query_embeddings) == 1
            assert isinstance(query_embeddings[0], list) and len(query_embeddings[0]) == 3
            return {
                "ids": [["doc-1"]],
                "distances": [[0.5]],
                "metadatas": [[{"a": 1}]],
                "documents": [["hello world"]],
            }

    monkeypatch.setattr(client, "_ensure_collection", lambda: _FakeCollection())

    q = SearchQuery(query_text="hello", top_k=1)
    hits = client.search(q)
    assert isinstance(hits, list) and len(hits) == 1
    assert hits[0].id == "doc-1"
    assert hits[0].raw_content == "hello world"
    # Ensure we indeed used the embedding path
    assert "query_embeddings" in calls


