from __future__ import annotations

from vecdb.factory import create_client


def _cfg(provider: str) -> dict:
    return {
        "provider": provider,
        "index_name": "cap_test",
        # keep minimal config; other fields use defaults
    }


def test_base_capabilities_exposed_chroma():
    client = create_client(_cfg("chroma"))
    assert hasattr(client, "supports_text_search")
    assert hasattr(client, "supports_server_embedding")
    assert client.supports_text_search() is False
    assert client.supports_server_embedding() is False


def test_base_capabilities_exposed_pinecone():
    client = create_client(_cfg("pinecone"))
    assert hasattr(client, "supports_text_search")
    assert hasattr(client, "supports_server_embedding")
    assert client.supports_text_search() is False
    assert client.supports_server_embedding() is False


def test_base_capabilities_exposed_weaviate():
    client = create_client(_cfg("weaviate"))
    assert hasattr(client, "supports_text_search")
    assert hasattr(client, "supports_server_embedding")
    # Default skeleton returns False; adapter may override in future
    assert client.supports_text_search() is False
    assert client.supports_server_embedding() is False


def test_weaviate_capabilities_with_vectorizer_module():
    cfg = {
        "provider": "weaviate",
        "index_name": "cap_test",
        "extras": {
            "weaviate": {
                "host": "http://localhost:8080",
                "class_name": "Doc",
                "vectorizer": "text2vec-transformers",
            }
        },
    }
    client = create_client(cfg)
    assert client.supports_server_embedding() is True
    assert client.supports_text_search() is True


