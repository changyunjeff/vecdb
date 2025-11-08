from __future__ import annotations

from typing import Any, Dict

from vecdb.factory import create_client
from vecdb.adapters import ChromaAdapter, PineconeAdapter, WeaviateAdapter


def _cfg(provider: str) -> Dict[str, Any]:
    return {"provider": provider, "index_name": "demo"}


def test_factory_returns_chroma_adapter() -> None:
    client = create_client(_cfg("chroma"))
    assert isinstance(client, ChromaAdapter)


def test_factory_returns_pinecone_adapter() -> None:
    client = create_client(_cfg("pinecone"))
    assert isinstance(client, PineconeAdapter)


def test_factory_returns_weaviate_adapter() -> None:
    client = create_client(_cfg("weaviate"))
    assert isinstance(client, WeaviateAdapter)


