from __future__ import annotations

from typing import Any, Dict

from vecdb.factory import create_client
from vecdb.interfaces import SearchQuery, VectorDBClient


def _has_distance_meta(kwargs: Dict[str, Any]) -> bool:
    # Accept several shapes:
    # - return_metadata / metadata as dict: {"distance": True}
    # - return_metadata / metadata as list: ["distance"]
    # - return_metadata object with attribute distance=True
    for meta_key in ("return_metadata", "metadata"):
        mv = kwargs.get(meta_key)
        if mv is None:
            continue
        try:
            if isinstance(mv, dict) and mv.get("distance") is True:
                return True
        except Exception:
            pass
        try:
            if isinstance(mv, list) and "distance" in mv:
                return True
        except Exception:
            pass
        try:
            if getattr(mv, "distance", None) is True:
                return True
        except Exception:
            pass
    return False


def test_weaviate_v4_near_vector_requests_distance_metadata(monkeypatch: Any) -> None:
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
            self.objects = []

    class _FakeQuery:
        def near_vector(self, **kwargs: Any) -> Any:  # noqa: D401
            captured["kwargs"] = kwargs
            return _FakeResult()

    class _FakeCollection:
        def __init__(self) -> None:
            self.query = _FakeQuery()

    monkeypatch.setattr(client, "_ensure_collection", lambda: _FakeCollection())

    q = SearchQuery(query_vector=[0.1, 0.2], top_k=3)
    _ = client.search(q)

    kwargs = captured.get("kwargs") or {}
    assert _has_distance_meta(kwargs) is True


def test_weaviate_v4_near_text_requests_distance_metadata(monkeypatch: Any) -> None:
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
            self.objects = []

    class _FakeQuery:
        def near_text(self, **kwargs: Any) -> Any:  # noqa: D401
            captured["kwargs"] = kwargs
            return _FakeResult()

    class _FakeCollection:
        def __init__(self) -> None:
            self.query = _FakeQuery()

    monkeypatch.setattr(client, "_ensure_collection", lambda: _FakeCollection())

    q = SearchQuery(query_text="hello", top_k=2)
    _ = client.search(q)

    kwargs = captured.get("kwargs") or {}
    assert _has_distance_meta(kwargs) is True


