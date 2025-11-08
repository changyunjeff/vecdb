from __future__ import annotations

from vecdb.hybrid_search import KeywordIndex


def test_keyword_index_single_term_ranking() -> None:
    idx = KeywordIndex()
    idx.add("d1", "alpha beta beta")
    idx.add("d2", "beta gamma")
    idx.add("d3", "delta")

    scores = idx.score("beta")
    # d1 should rank above d2 due to higher TF of 'beta'
    assert scores.get("d1", 0.0) > scores.get("d2", 0.0)
    # d3 has no 'beta'
    assert scores.get("d3", 0.0) == 0.0


def test_keyword_index_multi_term_and_update() -> None:
    idx = KeywordIndex()
    idx.add("a", "alpha alpha")
    idx.add("b", "gamma")
    idx.add("c", "none")

    scores = idx.score("alpha gamma")
    # 'a' has tf(alpha)=2; 'b' has tf(gamma)=1 → a should be higher
    assert scores.get("a", 0.0) > scores.get("b", 0.0)

    # Update: replace 'b' content to strengthen gamma
    idx.add("b", "gamma gamma gamma")
    scores2 = idx.score("gamma")
    assert scores2.get("b", 0.0) > 0.0
    assert scores2.get("a", 0.0) == 0.0


def test_keyword_index_remove() -> None:
    idx = KeywordIndex()
    idx.add("x", "foo bar")
    assert idx.score("foo").get("x", 0.0) > 0.0
    idx.remove("x")
    assert idx.score("foo").get("x", 0.0) == 0.0


