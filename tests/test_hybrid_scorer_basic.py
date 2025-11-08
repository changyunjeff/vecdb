from __future__ import annotations

from vecdb.hybrid_search import Scorer


def test_scorer_rerank_similarity_only() -> None:
    s = Scorer(alpha=1.0, beta=0.0)
    # (id, similarity, document, metadata)
    candidates = [
        ("a", 0.2, "lorem", {}),
        ("b", 0.8, "ipsum", {}),
        ("c", 0.5, "dolor", {}),
    ]
    out = s.rerank(candidates, keyword=None)
    ids = [i for i, _score, _meta, _doc in out]
    assert ids == ["b", "c", "a"]


def test_scorer_rerank_keyword_only() -> None:
    s = Scorer(alpha=0.0, beta=1.0)
    candidates = [
        ("a", 0.2, "foo and bar here", {}),  # 2 tokens
        ("b", 0.8, "foo only", {}),          # 1 token
        ("c", 0.5, "none", {}),              # 0 token
    ]
    out = s.rerank(candidates, keyword="foo bar")
    ids = [i for i, _score, _meta, _doc in out]
    assert ids[0] == "a"
    assert ids[1] == "b"
    assert ids[2] == "c"


def test_scorer_rerank_mixed() -> None:
    s = Scorer(alpha=0.5, beta=0.5)
    candidates = [
        ("a", 0.4, "foo", {}),   # sim 0.4, kw 1 -> kw normalized will be 1
        ("b", 0.9, "", {}),      # sim 0.9, kw 0
    ]
    out = s.rerank(candidates, keyword="foo")
    # final scores: a = 0.5*0.4 + 0.5*1.0 = 0.7; b = 0.5*0.9 + 0.5*0 = 0.45
    ids = [i for i, _score, _meta, _doc in out]
    assert ids == ["a", "b"]


