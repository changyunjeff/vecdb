from __future__ import annotations

from typing import Any, Dict, List, Optional

from vecdb.factory import create_client
from vecdb.interfaces import SearchQuery, VectorDBClient


def test_weaviate_v4_near_vector_uses_filters(monkeypatch: Any) -> None:
    cfg: Dict[str, Any] = {
        "provider": "weaviate",
        "index_name": "Doc",
        "extras": {"weaviate": {"host": "http://localhost:8080"}},
    }
    client: VectorDBClient = create_client(cfg)

    # Force v4 path without real network
    monkeypatch.setattr(client, "_using_real_backend", lambda: True)
    monkeypatch.setattr(client, "_has_server_vectorizer", lambda: False)

    captured: Dict[str, Any] = {}

    class _FakeResult:
        def __init__(self) -> None:
            self.objects: List[Any] = []

    class _FakeQuery:
        def near_vector(self, **kwargs: Any) -> Any:  # noqa: D401
            captured["kwargs"] = kwargs
            return _FakeResult()

    class _FakeCollection:
        def __init__(self) -> None:
            self.query = _FakeQuery()

    monkeypatch.setattr(client, "_ensure_collection", lambda: _FakeCollection())
    # Make v4 filter builder return a sentinel to verify it's threaded through
    monkeypatch.setattr(
        client, "_build_v4_filters_from_dsl", lambda dsl: {"_v4_filter": "SENTINEL"}
    )

    q = SearchQuery(query_vector=[0.1, 0.2], top_k=3, metadata_filter={"field": "tag", "op": "eq", "value": "demo"})
    _ = client.search(q)

    kwargs = captured.get("kwargs") or {}
    # Accept both possible param names
    has_filters = ("filters" in kwargs and kwargs["filters"] == {"_v4_filter": "SENTINEL"}) or (
        "where" in kwargs and kwargs["where"] == {"_v4_filter": "SENTINEL"}
    )
    assert has_filters is True


def test_weaviate_v4_near_text_uses_filters_when_server_vectorizer(monkeypatch: Any) -> None:
    cfg: Dict[str, Any] = {
        "provider": "weaviate",
        "index_name": "Doc",
        "extras": {"weaviate": {"host": "http://localhost:8080"}},
    }
    client: VectorDBClient = create_client(cfg)

    # Force v4 text path
    monkeypatch.setattr(client, "_using_real_backend", lambda: True)
    monkeypatch.setattr(client, "_has_server_vectorizer", lambda: True)

    captured: Dict[str, Any] = {}

    class _FakeResult:
        def __init__(self) -> None:
            self.objects: List[Any] = []

    class _FakeQuery:
        def near_text(self, **kwargs: Any) -> Any:  # noqa: D401
            captured["kwargs"] = kwargs
            return _FakeResult()

    class _FakeCollection:
        def __init__(self) -> None:
            self.query = _FakeQuery()

    monkeypatch.setattr(client, "_ensure_collection", lambda: _FakeCollection())
    monkeypatch.setattr(
        client, "_build_v4_filters_from_dsl", lambda dsl: {"_v4_filter": "SENTINEL"}
    )

    q = SearchQuery(query_text="hello", top_k=2, metadata_filter={"field": "tag", "op": "eq", "value": "demo"})
    _ = client.search(q)

    kwargs = captured.get("kwargs") or {}
    has_filters = ("filters" in kwargs and kwargs["filters"] == {"_v4_filter": "SENTINEL"}) or (
        "where" in kwargs and kwargs["where"] == {"_v4_filter": "SENTINEL"}
    )
    assert has_filters is True


