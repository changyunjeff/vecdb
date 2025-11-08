from __future__ import annotations

from vecdb.hybrid_search import KeywordIndex


def test_keyword_index_stopwords_affect_query_and_docs() -> None:
    # Stopwords should be filtered from both documents and queries
    idx = KeywordIndex(stopwords={"the", "is"})
    idx.add("a", "alpha alpha alpha the the")
    idx.add("b", "alpha")

    scores = idx.score("alpha the")
    assert scores.get("a", 0.0) > scores.get("b", 0.0)


def test_keyword_index_capacity_fifo_eviction() -> None:
    # When max_docs is set, the oldest document should be evicted first
    idx = KeywordIndex(max_docs=2)
    idx.add("d1", "foo")
    idx.add("d2", "bar")
    # Adding d3 should evict d1 (FIFO)
    idx.add("d3", "foo")

    s = idx.score("foo")
    assert s.get("d1", 0.0) == 0.0  # evicted
    assert s.get("d3", 0.0) > 0.0   # present


