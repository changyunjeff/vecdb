from __future__ import annotations

from typing import Any, Dict, List

from vecdb.factory import create_client
from vecdb.interfaces import SearchQuery, VectorDBClient


class _MetaObj:
    def __init__(self, distance: float | None = None, certainty: float | None = None) -> None:
        self.distance = distance
        self.certainty = certainty


class _Obj:
    def __init__(self, oid: str, meta: Any) -> None:
        self.uuid = oid
        self.metadata = meta
        self.properties = {"text": "hello"}


class _Res:
    def __init__(self, objs: List[Any]) -> None:
        self.objects = objs


def test_v4_near_vector_reads_distance_from_metadata(monkeypatch: Any) -> None:
    cfg: Dict[str, Any] = {
        "provider": "weaviate",
        "index_name": "Doc",
        "extras": {"weaviate": {"host": "http://localhost:8080"}},
    }
    client: VectorDBClient = create_client(cfg)
    monkeypatch.setattr(client, "_using_real_backend", lambda: True)
    monkeypatch.setattr(client, "_has_server_vectorizer", lambda: False)

    objs = [_Obj("id-a", _MetaObj(distance=0.2)), _Obj("id-b", _MetaObj(distance=0.5))]
    captured: Dict[str, Any] = {}

    class _Q:
        def near_vector(self, **kwargs: Any) -> Any:
            captured["kwargs"] = kwargs
            return _Res(objs)

    class _C:
        def __init__(self) -> None:
            self.query = _Q()

    monkeypatch.setattr(client, "_ensure_collection", lambda: _C())
    hits = client.search(SearchQuery(query_vector=[0.1, 0.2], top_k=5))

    assert len(hits) == 2
    # similarity = 1 - distance
    assert abs(hits[0].similarity_score - 0.8) < 1e-6
    assert abs(hits[1].similarity_score - 0.5) < 1e-6


def test_v4_near_text_reads_certainty_from_metadata(monkeypatch: Any) -> None:
    cfg: Dict[str, Any] = {
        "provider": "weaviate",
        "index_name": "Doc",
        "extras": {"weaviate": {"host": "http://localhost:8080"}},
    }
    client: VectorDBClient = create_client(cfg)
    monkeypatch.setattr(client, "_using_real_backend", lambda: True)
    monkeypatch.setattr(client, "_has_server_vectorizer", lambda: True)

    objs = [_Obj("id-a", _MetaObj(certainty=0.9)), _Obj("id-b", _MetaObj(certainty=0.6))]
    captured: Dict[str, Any] = {}

    class _Q:
        def near_text(self, **kwargs: Any) -> Any:
            captured["kwargs"] = kwargs
            return _Res(objs)

    class _C:
        def __init__(self) -> None:
            self.query = _Q()

    monkeypatch.setattr(client, "_ensure_collection", lambda: _C())
    hits = client.search(SearchQuery(query_text="hello", top_k=5))

    assert len(hits) == 2
    assert abs(hits[0].similarity_score - 0.9) < 1e-6
    assert abs(hits[1].similarity_score - 0.6) < 1e-6


