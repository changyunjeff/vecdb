from __future__ import annotations

from typing import Any, Dict, List, Optional

import types

from vecdb.config import VectorDBConfig
from vecdb.interfaces import VectorRecord
from vecdb.adapters.chroma import ChromaAdapter
from vecdb.adapters.pinecone import PineconeAdapter
from vecdb.interfaces import SearchQuery
from vecdb import utils


class _ChromaStub:
    def __init__(self) -> None:
        self.last_args: Dict[str, Any] = {}

    def upsert(
        self,
        *,
        ids: Optional[List[str]] = None,
        documents: Optional[List[str]] = None,
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> None:
        self.last_args = {
            "ids": ids,
            "documents": documents,
            "embeddings": embeddings,
            "metadatas": metadatas,
        }


class _PineconeIndexStub:
    def __init__(self) -> None:
        self.last_vectors: Optional[List[Dict[str, Any]]] = None
        self.last_namespace: Optional[str] = None
        self.last_filter: Optional[Dict[str, Any]] = None

    def upsert(self, *, vectors: List[Dict[str, Any]], namespace: Optional[str] = None) -> None:
        self.last_vectors = vectors
        self.last_namespace = namespace

    def delete(
        self,
        *,
        ids: Optional[List[str]] = None,
        filter: Optional[Dict[str, Any]] = None,
        namespace: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.last_filter = filter
        return None

    def query(
        self,
        *,
        vector: List[float],
        top_k: int,
        filter: Optional[Dict[str, Any]] = None,
        namespace: Optional[str] = None,
        include_metadata: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self.last_filter = filter
        # Return a minimal shape compatible with adapter parsing
        return {
            "matches": [
                {"id": "x", "score": 0.9, "metadata": {"text": "t", "vector_version": 7}},
            ]
        }


def test_chroma_upsert_texts_injects_vector_version(monkeypatch) -> None:
    cfg = VectorDBConfig(provider="chroma", index_name="demo")
    adapter = ChromaAdapter(cfg)
    stub = _ChromaStub()
    # Bypass real SDK/client by stubbing _ensure_collection
    monkeypatch.setattr(adapter, "_ensure_collection", lambda: stub)

    res = adapter.upsert_texts(ids=["a"], texts=["hello world"], metadata=None, version=3)
    assert res.inserted == 1
    assert isinstance(stub.last_args.get("metadatas"), list)
    metas = stub.last_args.get("metadatas") or []
    assert isinstance(metas[0], dict)
    assert metas[0].get("vector_version") == 3


def test_pinecone_upsert_injects_vector_version_in_metadata(monkeypatch) -> None:
    cfg = VectorDBConfig(provider="pinecone", index_name="demo", dimension=4)
    adapter = PineconeAdapter(cfg)
    stub = _PineconeIndexStub()
    # Bypass real SDK/client by stubbing _ensure_index
    monkeypatch.setattr(adapter, "_ensure_index", lambda: stub)

    rec = VectorRecord(id="x", text="t", vector=[0.0, 0.0, 0.0, 0.0], metadata={"a": 1}, version=7)
    res = adapter.upsert([rec])
    assert res.inserted == 1
    assert isinstance(stub.last_vectors, list)
    vec0 = stub.last_vectors[0]
    md = vec0.get("metadata") or {}
    assert md.get("vector_version") == 7


def test_pinecone_search_passes_version_filter(monkeypatch) -> None:
    cfg = VectorDBConfig(provider="pinecone", index_name="demo", dimension=4)
    adapter = PineconeAdapter(cfg)
    stub = _PineconeIndexStub()
    monkeypatch.setattr(adapter, "_ensure_index", lambda: stub)

    q = SearchQuery(query_vector=[0.0, 0.0, 0.0, 0.0], top_k=1, metadata_filter={"field": "vector_version", "op": "eq", "value": 3})
    hits = adapter.search(q)
    assert len(hits) == 1
    # Ensure filter mapping was passed to backend
    expected = utils.map_filter_dsl("pinecone", {"field": "vector_version", "op": "eq", "value": 3})
    assert stub.last_filter == expected
    # Ensure metadata in hits contains version (comes from backend)
    assert hits[0].metadata.get("vector_version") in (3, 7)  # backend stub returns 7


class _ChromaCollectionStub:
    def __init__(self) -> None:
        self.last_where: Optional[Dict[str, Any]] = None
        self.last_query_embeddings: Optional[List[List[float]]] = None
        self.last_n_results: Optional[int] = None

    def delete(self, *, where: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
        self.last_where = where
        return {"ids": ["a"]}

    def upsert(
        self,
        *,
        ids: Optional[List[str]] = None,
        documents: Optional[List[str]] = None,
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> None:
        # no-op for this test
        return None

    def query(
        self,
        *,
        query_embeddings: List[List[float]],
        n_results: int,
        where: Optional[Dict[str, Any]] = None,
        include: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self.last_where = where
        self.last_query_embeddings = query_embeddings
        self.last_n_results = n_results
        return {
            "ids": [["a"]],
            "distances": [[0.1]],
            "metadatas": [[{"text": "hello", "vector_version": 3}]],
            "documents": [["hello"]],
        }


def test_chroma_search_passes_version_filter(monkeypatch) -> None:
    cfg = VectorDBConfig(provider="chroma", index_name="demo", collection="col", embedding={"model_name": "sentence-transformers/all-MiniLM-L6-v2"})
    adapter = ChromaAdapter(cfg)
    stub = _ChromaCollectionStub()
    monkeypatch.setattr(adapter, "_ensure_collection", lambda: stub)

    q = SearchQuery(query_vector=[0.0, 0.0, 0.0], top_k=1, metadata_filter={"field": "vector_version", "op": "eq", "value": 3})
    hits = adapter.search(q)
    assert len(hits) == 1
    expected = utils.map_filter_dsl("chroma", {"field": "vector_version", "op": "eq", "value": 3})
    assert stub.last_where == expected
    assert hits[0].metadata.get("vector_version") == 3


def test_delete_by_filter_supports_version(monkeypatch) -> None:
    # Pinecone path: capture filter
    p_cfg = VectorDBConfig(provider="pinecone", index_name="demo", dimension=4)
    p_adapter = PineconeAdapter(p_cfg)
    p_stub = _PineconeIndexStub()
    monkeypatch.setattr(p_adapter, "_ensure_index", lambda: p_stub)
    p_adapter.delete_by_filter({"field": "vector_version", "op": "eq", "value": 9})
    expected_p = utils.map_filter_dsl("pinecone", {"field": "vector_version", "op": "eq", "value": 9})
    assert p_stub.last_filter == expected_p

    # Chroma path: capture where
    c_cfg = VectorDBConfig(provider="chroma", index_name="demo", collection="col", embedding={"model_name": "sentence-transformers/all-MiniLM-L6-v2"})
    c_adapter = ChromaAdapter(c_cfg)
    c_stub = _ChromaCollectionStub()
    # add delete method to stub to capture where
    def _del(where: Optional[Dict[str, Any]] = None, **_: Any) -> Dict[str, Any]:
        c_stub.last_where = where
        return {"ids": ["a"]}

    monkeypatch.setattr(c_adapter, "_ensure_collection", lambda: c_stub)
    monkeypatch.setattr(c_stub, "delete", _del)

    c_adapter.delete_by_filter({"field": "vector_version", "op": "eq", "value": 9})
    expected_c = utils.map_filter_dsl("chroma", {"field": "vector_version", "op": "eq", "value": 9})
    assert c_stub.last_where == expected_c

