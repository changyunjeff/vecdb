from __future__ import annotations

import asyncio

from vecdb.factory import create_async_client


def _stats_provider(provider: str) -> str:
    client = create_async_client({"provider": provider})
    stats = asyncio.run(client.stats())
    return stats.provider


def test_async_factory_chroma_stats_provider() -> None:
    assert _stats_provider("chroma").lower() == "chroma"


def test_async_factory_pinecone_stats_provider() -> None:
    assert _stats_provider("pinecone").lower() == "pinecone"


def test_async_factory_weaviate_stats_provider() -> None:
    assert _stats_provider("weaviate").lower() == "weaviate"


