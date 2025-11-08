import pytest

from vecdb.adapters.pinecone import PineconeAdapter
from vecdb.config import config_from_dict
from vecdb.interfaces import VectorRecord


class _StubIndex:
    def __init__(self):
        self.last_upsert_payload = None

    def upsert(self, **kwargs):
        # Capture payload for assertions
        self.last_upsert_payload = kwargs
        return None

    # Required for adapter.stats() if accidentally called elsewhere in flow
    def describe_index_stats(self):
        return {"total_vector_count": 0}


def _make_adapter(allow_nested: bool) -> tuple[PineconeAdapter, _StubIndex]:
    cfg = config_from_dict(
        {
            "provider": "pinecone",
            "index_name": "demo-index",
            "dimension": 3,
            "extras": {"metadata": {"allow_nested": allow_nested}},
        }
    )
    adapter = PineconeAdapter(cfg)
    stub = _StubIndex()
    adapter._ensure_index = lambda: stub  # type: ignore[assignment]
    return adapter, stub


def test_pinecone_upsert_flattens_metadata_when_disallowed():
    adapter, stub = _make_adapter(allow_nested=False)
    recs = [
        VectorRecord(
            id="a1",
            vector=[0.1, 0.1, 0.1],
            metadata={"author": {"name": "Alice", "age": 30}, "tags": ["x"]},
            version=2,
            text="hello",
        )
    ]
    adapter.upsert(recs)
    payload = stub.last_upsert_payload
    assert payload is not None
    vectors = payload.get("vectors") or []
    assert len(vectors) == 1
    md = vectors[0].get("metadata") or {}
    # Nested keys flattened
    assert "author_name" in md and md["author_name"] == "Alice"
    assert "author_age" in md and md["author_age"] == 30
    # Original nested key should not remain
    assert "author" not in md
    # Version injection preserved
    assert md.get("vector_version") == 2
    # Text stored in metadata
    assert md.get("text") == "hello"


def test_pinecone_upsert_keeps_nested_metadata_when_allowed():
    adapter, stub = _make_adapter(allow_nested=True)
    recs = [
        VectorRecord(
            id="a2",
            vector=[0.2, 0.2, 0.2],
            metadata={"author": {"name": "Bob"}, "lang": "en"},
            version=None,
            text=None,
        )
    ]
    adapter.upsert(recs)
    payload = stub.last_upsert_payload
    assert payload is not None
    vectors = payload.get("vectors") or []
    assert len(vectors) == 1
    md = vectors[0].get("metadata") or {}
    # Nested object preserved
    assert "author" in md and isinstance(md["author"], dict)
    assert md["author"].get("name") == "Bob"
    # No injected text/version
    assert "text" not in md
    assert "vector_version" not in md


