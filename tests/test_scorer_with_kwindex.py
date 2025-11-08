from __future__ import annotations

from vecdb.hybrid_search import Scorer, KeywordIndex


def test_scorer_rerank_uses_keyword_index_on_candidate_ids() -> None:
    # Prepare global keyword index with stronger signal for 'a'
    kw = KeywordIndex()
    kw.add("a", "world world world")
    kw.add("b", "world")

    # Candidates carry no document text; without kw_index, keyword BM25 would be zeros
    candidates = [
        ("a", 0.1, None, {}),
        ("b", 0.9, None, {}),
    ]

    # Use only keyword signal
    scorer = Scorer(alpha=0.0, beta=1.0)
    reranked = scorer.rerank(candidates, keyword="world", kw_index=kw)

    # Expect 'a' ranks above 'b' due to higher TF in KeywordIndex
    assert reranked[0][0] == "a"


