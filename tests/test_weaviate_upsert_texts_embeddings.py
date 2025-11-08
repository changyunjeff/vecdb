from __future__ import annotations

from typing import Any, Dict, List

import pytest

from vecdb.factory import create_client


class _FakeProvider:
    def __init__(self, dim: int = 4) -> None:
        self._dim = dim

    def encode_texts(self, texts: List[str]) -> List[List[float]]:
        # Deterministic tiny vectors for tests
        return [[float(i % 3) for i in range(self._dim)] for _ in texts]

    def get_dimension(self) -> int:
        return self._dim


@pytest.mark.parametrize("path", ["v4"])
def test_weaviate_upsert_texts_auto_embeds_when_no_server_vectorizer(path: str, monkeypatch: Any) -> None:
    # Configure weaviate provider with embedding enabled; extras.weaviate.host ensures "real backend" path
    cfg: Dict[str, Any] = {
        "provider": "weaviate",
        "index_name": "Demo",
        "embedding": {"provider": "sentence-transformers", "model_name": "dummy", "dimension": 4},
        "extras": {"weaviate": {"host": "http://localhost:8080"}},
    }
    client = create_client(cfg)

    # Ensure adapter-level embedding provider creation returns our fake
    import vecdb.adapters.weaviate as weav_mod

    monkeypatch.setattr(weav_mod, "create_embedding_provider", lambda cfg: _FakeProvider(dim=4))

    # Pretend we are connected to a real backend while avoiding actual SDK calls
    monkeypatch.setattr(client, "_using_real_backend", lambda: True)

    calls: Dict[str, Any] = {}

    class _FakeDataAPI:
        def insert(self, *, properties: Dict[str, Any], uuid: str, vector: List[float] | None = None) -> None:  # noqa: D401
            # Capture last call; We only care count and vector dimension
            calls.setdefault("items", []).append({"properties": properties, "uuid": uuid, "vector": vector})
            return None

        def update(self, *, uuid: str, properties: Dict[str, Any]) -> None:  # noqa: D401
            calls.setdefault("updates", []).append({"uuid": uuid, "properties": properties})
            return None

        def replace(
            self, *, properties: Dict[str, Any], uuid: str, vector: List[float] | None = None
        ) -> None:  # noqa: D401
            calls.setdefault("replaces", []).append({"uuid": uuid, "properties": properties, "vector": vector})
            return None

    class _FakeCollection:
        def __init__(self) -> None:
            self.data = _FakeDataAPI()

    monkeypatch.setattr(client, "_ensure_collection", lambda: _FakeCollection())

    # Also ensure server-side vectorizer detection returns False to trigger local embedding
    monkeypatch.setattr(client, "_has_server_vectorizer", lambda: False)

    ids = ["a", "b"]
    texts = ["ta", "tb"]
    res = client.upsert_texts(ids=ids, texts=texts)

    assert getattr(res, "inserted", 0) == len(ids)
    items = calls.get("items") or []
    assert isinstance(items, list) and len(items) == len(ids)
    # Every insert should carry a vector of configured dimension and preserve text property
    for item, expected_text in zip(items, texts):
        vec = item.get("vector")
        props = item.get("properties") or {}
        assert isinstance(vec, list) and len(vec) == 4
        assert props.get("text") == expected_text


