from __future__ import annotations

import time

from vecdb.hybrid_search import CandidateCache, make_query_key
from vecdb.metrics import get_counter, _reset_metrics_for_test  # type: ignore[attr-defined]


def test_make_query_key_stable_across_filter_key_order() -> None:
    k1 = make_query_key(
        model="m1",
        query_text="hello world",
        query_vector=None,
        metadata_filter={"op": "and", "filters": [{"a": 1, "b": 2}, {"c": 3}]},
    )
    k2 = make_query_key(
        model="m1",
        query_text="hello world",
        query_vector=None,
        metadata_filter={"filters": [{"b": 2, "a": 1}, {"c": 3}], "op": "and"},
    )
    assert k1 == k2


def test_candidate_cache_ttl_and_lru_eviction() -> None:
    _reset_metrics_for_test()  # type: ignore[attr-defined]
    cache = CandidateCache(max_entries=2, ttl_seconds=0.1)

    k1 = "k1"
    k2 = "k2"
    k3 = "k3"

    # Misses
    assert cache.get(k1) is None
    assert cache.get(k2) is None

    cache.set(k1, ["a"])
    cache.set(k2, ["b"])
    assert cache.size() == 2
    assert cache.get(k1) == ["a"]  # mark k1 as MRU

    # Insert k3, expect LRU (k2) evicted
    cache.set(k3, ["c"])
    assert cache.size() == 2
    assert cache.get(k2) is None  # evicted
    assert cache.get(k1) == ["a"]
    assert cache.get(k3) == ["c"]

    # TTL expiry
    time.sleep(0.12)
    assert cache.get(k1) is None
    assert cache.get(k3) is None

    # Metrics sanity
    assert get_counter("candidate_cache_hits_total") >= 2.0
    assert get_counter("candidate_cache_misses_total") >= 3.0
    assert get_counter("candidate_cache_evictions_total") >= 1.0


