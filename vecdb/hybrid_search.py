from __future__ import annotations

from typing import Dict, List, Optional, Tuple


class Scorer:
    """Placeholder scorer for hybrid search reranking.

    Intended responsibilities:
    - Accept vector similarity candidates and optional keyword signal
    - Combine multiple signals into a final score
    - Provide configurable weighting strategy

    This skeleton does not implement any scoring logic.
    """

    def __init__(self, *, alpha: float = 0.7, beta: float = 0.3) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)

    def rerank(
        self,
        candidates: List[Tuple[str, float, Optional[str], Dict]],
        *,
        keyword: Optional[str] = None,
    ) -> List[Tuple[str, float, Dict, Optional[str]]]:
        """Rerank candidates.

        Parameters:
        - candidates: (id, distance, document, metadata)
        - keyword: optional keyword string

        Returns:
        - A list of (id, score, metadata, document)
        """
        raise NotImplementedError("Scorer.rerank is not implemented in the skeleton")


__all__ = ["Scorer"]


