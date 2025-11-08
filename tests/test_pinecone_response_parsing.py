import pytest

from vecdb.adapters.pinecone import PineconeAdapter
from vecdb.config import config_from_dict
from vecdb.interfaces import SearchQuery


class _QueryResponseObj:
    def __init__(self, matches):
        self.matches = matches


class _StatsResponseObj:
    def __init__(self, total_vector_count=None, namespaces=None):
        self.total_vector_count = total_vector_count
        self.namespaces = namespaces or {}


class _StubIndex:
    def __init__(self, query_response, stats_response):
        self._query_response = query_response
        self._stats_response = stats_response

    def query(self, **kwargs):
        return self._query_response

    def describe_index_stats(self):
        return self._stats_response

    def upsert(self, **kwargs):
        return None


def _make_adapter() -> PineconeAdapter:
    cfg = config_from_dict({"provider": "pinecone", "index_name": "demo-index", "dimension": 3})
    return PineconeAdapter(cfg)


def test_pinecone_query_object_response_parsing():
    adapter = _make_adapter()
    query_resp = _QueryResponseObj(matches=[{"id": "a", "score": 0.9, "metadata": {"text": "hello"}}])
    stats_resp = _StatsResponseObj(total_vector_count=1)
    stub = _StubIndex(query_response=query_resp, stats_response=stats_resp)
    # Bypass real client/index
    adapter._ensure_index = lambda: stub  # type: ignore[assignment]

    q = SearchQuery(query_vector=[0.1, 0.1, 0.1], top_k=5)
    hits = adapter.search(q)
    assert len(hits) == 1
    assert hits[0].id == "a"
    assert hits[0].similarity_score >= 0.0


def test_pinecone_stats_object_response_parsing_total_vector_count():
    adapter = _make_adapter()
    query_resp = _QueryResponseObj(matches=[])
    stats_resp = _StatsResponseObj(total_vector_count=3)
    stub = _StubIndex(query_response=query_resp, stats_response=stats_resp)
    adapter._ensure_index = lambda: stub  # type: ignore[assignment]

    st = adapter.stats()
    assert st.vectors == 3


def test_pinecone_text_search_via_local_embedding(monkeypatch):
    """When query_text is provided and a local embedding provider is available,
    the adapter should encode text into a vector and call index.query.
    """
    adapter = _make_adapter()
    # Prepare a response with one match
    query_resp = _QueryResponseObj(matches=[{"id": "t1", "score": 0.42, "metadata": {"text": "text"}}])
    stats_resp = _StatsResponseObj(total_vector_count=1)
    stub = _StubIndex(query_response=query_resp, stats_response=stats_resp)
    adapter._ensure_index = lambda: stub  # type: ignore[assignment]

    # Fake embedding provider that returns a 3-dim vector
    class _FakeProvider:
        def encode_texts(self, texts):
            return [[0.11, 0.22, 0.33]]

    import vecdb.adapters.pinecone as pine_mod

    monkeypatch.setattr(pine_mod, "create_embedding_provider", lambda cfg: _FakeProvider())

    q = SearchQuery(query_text="hello", top_k=5)
    hits = adapter.search(q)
    assert len(hits) == 1
    assert hits[0].id == "t1"
    assert hits[0].similarity_score >= 0.0


