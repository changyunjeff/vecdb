from __future__ import annotations

from typing import Any, Dict, List

from vecdb.factory import create_client
from vecdb.interfaces import SearchQuery, VectorDBClient


class _Idx:
    def __init__(self, matches: List[Dict[str, Any]]) -> None:
        self._matches = matches

    def query(self, **kwargs: Any) -> Dict[str, Any]:
        return {"matches": self._matches}


def test_pinecone_search_scores_relu_non_negative(monkeypatch: Any) -> None:
    cfg: Dict[str, Any] = {
        "provider": "pinecone",
        "index_name": "idx",
        "dimension": 3,
        "metric": "cosine",
    }
    client: VectorDBClient = create_client(cfg)
    # Avoid real client; inject fake index
    monkeypatch.setattr(client, "_ensure_index", lambda: _Idx([
        {"id": "a", "score": -0.2, "metadata": {"text": "t1"}},
        {"id": "b", "score": 0.3, "metadata": {"text": "t2"}},
        {"id": "c", "score": 1.7, "metadata": {"text": "t3"}},
    ]))

    hits = client.search(SearchQuery(query_vector=[0.1, 0.2, 0.3], top_k=3))
    assert [h.id for h in hits] == ["a", "b", "c"]
    # ReLU: negatives → 0, positives preserved (no upper cap)
    assert abs(hits[0].similarity_score - 0.0) < 1e-9
    assert abs(hits[1].similarity_score - 0.3) < 1e-9
    assert abs(hits[2].similarity_score - 1.7) < 1e-9


