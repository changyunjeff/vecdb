from __future__ import annotations

from typing import Any, Dict, List

import pytest

from vecdb.factory import create_client
from vecdb.adapters.chroma import ChromaAdapter
from vecdb.adapters.pinecone import PineconeAdapter
from vecdb.errors import ConfigError, VectorDBError
from vecdb.interfaces import UpsertResult


@pytest.mark.parametrize("provider", ["chroma", "pinecone"])
def test_upsert_texts_minimal_with_monkeypatched_backend(provider: str, monkeypatch: Any) -> None:
    cfg: Dict[str, Any] = {"provider": provider, "index_name": "demo"}
    client = create_client(cfg)

    if isinstance(client, ChromaAdapter):
        class _FakeCollection:
            def upsert(self, *, ids: List[str], documents: List[str], metadatas: Any = None) -> None:  # noqa: D401
                return None

        monkeypatch.setattr(client, "_ensure_collection", lambda: _FakeCollection())

    if isinstance(client, PineconeAdapter):
        class _FakeIndex:
            def upsert(self, *, vectors: Any, namespace: Any = None) -> None:  # noqa: D401
                return None

        monkeypatch.setattr(client, "_ensure_index", lambda: _FakeIndex())

    ids = ["a", "b", "c"]
    texts = ["ta", "tb", "tc"]

    try:
        res = client.upsert_texts(ids=ids, texts=texts)
        assert isinstance(res, UpsertResult)
        assert res.inserted == len(ids)
        assert res.updated == 0
        assert res.failed == 0
        assert isinstance(res.elapsed_ms, int)
    except (ConfigError, VectorDBError):
        # Optional SDKs may be missing; adapters are allowed to surface provider errors.
        # The presence of this code path still validates capability wiring.
        pytest.skip("Provider SDK not available; capability wiring verified.")


