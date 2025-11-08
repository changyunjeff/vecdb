from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from vecdb.hybrid_search import Scorer


Candidate = Tuple[str, float, Optional[str], Dict]


def _c(id_: str, sim: float, doc: Optional[str]) -> Candidate:
    return (id_, sim, doc, {})


def test_rerank_empty_candidates_returns_empty() -> None:
    s = Scorer(alpha=0.7, beta=0.3)
    assert s.rerank([], keyword="anything") == []


def test_rerank_keyword_empty_uses_similarity_only() -> None:
    s = Scorer(alpha=0.6, beta=0.4)
    candidates = [
        _c("a", 0.2, "foo bar"),
        _c("b", 0.9, "bar baz"),
        _c("c", 0.5, "no hits"),
    ]
    out = s.rerank(candidates, keyword="")  # no keyword -> kw score = 0
    ids = [i for (i, _score, _m, _d) in out]
    assert ids == ["b", "c", "a"]  # by similarity desc


def test_rerank_with_keyword_blend_weights() -> None:
    # alpha=0.5, beta=0.5 for easier math
    s = Scorer(alpha=0.5, beta=0.5)
    candidates = [
        _c("a", 0.60, "alpha bravo charlie"),
        _c("b", 0.80, "bravo delta echo"),
        _c("c", 0.40, "alpha alpha echo"),  # strong keyword presence
    ]
    # Keyword tokens: "alpha echo"
    out = s.rerank(candidates, keyword="alpha echo")
    # Keyword raw counts:
    # a: {"alpha","echo"} -> 1 (contains alpha once, echo absent)
    # b: {"alpha","echo"} -> 1 (alpha absent, echo present)
    # c: {"alpha","echo"} -> 2 (alpha twice, echo present once => counted per-token presence)
    # Normalized kw: a=0.5, b=0.5, c=1.0
    # Final scores (0.5*sim + 0.5*kw):
    # a: 0.5*0.60 + 0.5*0.5 = 0.30 + 0.25 = 0.55
    # b: 0.5*0.80 + 0.5*0.5 = 0.40 + 0.25 = 0.65
    # c: 0.5*0.40 + 0.5*1.0 = 0.20 + 0.50 = 0.70
    ids = [i for (i, _score, _m, _d) in out]
    assert ids == ["c", "b", "a"]


def test_rerank_beta_zero_equals_similarity_order() -> None:
    s = Scorer(alpha=1.0, beta=0.0)
    candidates = [
        _c("x", 0.3, "alpha alpha"),
        _c("y", 0.7, "none"),
        _c("z", 0.5, "alpha"),
    ]
    out_kw = s.rerank(candidates, keyword="alpha")
    out_no_kw = s.rerank(candidates, keyword=None)
    ids_kw = [i for (i, _score, _m, _d) in out_kw]
    ids_no_kw = [i for (i, _score, _m, _d) in out_no_kw]
    assert ids_kw == ids_no_kw == ["y", "z", "x"]


def test_rerank_alpha_zero_uses_keyword_only_when_present() -> None:
    s = Scorer(alpha=0.0, beta=1.0)
    candidates = [
        _c("x", 0.3, "alpha alpha"),
        _c("y", 0.7, "none"),
        _c("z", 0.5, "alpha"),
    ]
    out = s.rerank(candidates, keyword="alpha")
    ids = [i for (i, _score, _m, _d) in out]
    # With BM25 keyword-only, higher term frequency preferred: x > z > y
    assert ids == ["x", "z", "y"]


def test_bm25_prefers_higher_tf_when_alpha_zero() -> None:
    s = Scorer(alpha=0.0, beta=1.0)
    candidates = [
        _c("high", 0.0, "alpha alpha alpha"),
        _c("mid", 0.0, "alpha"),
        _c("none", 0.0, "zzz"),
    ]
    out = s.rerank(candidates, keyword="alpha")
    ids = [i for (i, _score, _m, _d) in out]
    assert ids == ["high", "mid", "none"]


