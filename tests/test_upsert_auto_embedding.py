from __future__ import annotations

from typing import Any, Dict, List

import pytest

from vecdb.factory import create_client
from vecdb.interfaces import VectorRecord


class _FakeProvider:
    def __init__(self, dim: int = 4) -> None:
        self._dim = dim

    def encode_texts(self, texts: List[str]) -> List[List[float]]:
        # Deterministic tiny vectors for tests
        return [[float(i % 3) for i in range(self._dim)] for _ in texts]

    def get_dimension(self) -> int:
        return self._dim


@pytest.mark.parametrize("provider", ["pinecone", "chroma"])
def test_upsert_auto_embeds_when_vectors_missing(provider: str, monkeypatch: Any) -> None:
    cfg: Dict[str, Any] = {
        "provider": provider,
        "index_name": "demo",
        "embedding": {"provider": "sentence-transformers", "model_name": "dummy", "dimension": 4},
    }
    client = create_client(cfg)

    # Monkeypatch embedding provider symbol in the adapter module
    if provider == "pinecone":
        import vecdb.adapters.pinecone as pine_mod

        monkeypatch.setattr(pine_mod, "create_embedding_provider", lambda cfg: _FakeProvider(dim=4))
    if provider == "chroma":
        import vecdb.adapters.chroma as chroma_mod

        monkeypatch.setattr(chroma_mod, "create_embedding_provider", lambda cfg: _FakeProvider(dim=4))

    calls: Dict[str, Any] = {}

    if provider == "pinecone":
        class _FakeIndex:
            def upsert(self, *, vectors: Any, namespace: Any = None) -> None:  # noqa: D401
                calls["vectors"] = vectors
                return None

        monkeypatch.setattr(client, "_ensure_index", lambda: _FakeIndex())

    if provider == "chroma":
        class _FakeCollection:
            def upsert(
                self,
                *,
                ids: List[str],
                documents: List[str] | None,
                embeddings: Any = None,
                metadatas: Any = None,
            ) -> None:  # noqa: D401
                calls["ids"] = ids
                calls["documents"] = documents
                calls["embeddings"] = embeddings
                return None

        monkeypatch.setattr(client, "_ensure_collection", lambda: _FakeCollection())

    records = [
        VectorRecord(id="a", text="ta"),  # no vector → should be auto-embedded
        VectorRecord(id="b", text="tb"),  # no vector → should be auto-embedded
    ]
    res = client.upsert(records)
    assert getattr(res, "inserted", 0) == len(records)

    if provider == "pinecone":
        vecs = calls.get("vectors") or []
        assert isinstance(vecs, list) and len(vecs) == len(records)
        assert all(isinstance(v.get("values"), list) and len(v.get("values")) == 4 for v in vecs)
        # text should be preserved into metadata.text
        assert vecs[0].get("metadata", {}).get("text") == "ta"
        assert vecs[1].get("metadata", {}).get("text") == "tb"

    if provider == "chroma":
        embeds = calls.get("embeddings")
        docs = calls.get("documents")
        assert isinstance(embeds, list) and len(embeds) == len(records) and len(embeds[0]) == 4
        assert isinstance(docs, list) and docs == ["ta", "tb"]


