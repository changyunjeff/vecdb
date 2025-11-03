from __future__ import annotations

from typing import Iterable, List


class EmbeddingProvider:
    """Embedding provider placeholder interface.

    This skeleton defines the contract without any concrete implementation.
    """

    def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
        pass

    def encode_texts(self, texts: Iterable[str]) -> List[List[float]]:
        raise NotImplementedError("EmbeddingProvider.encode_texts is not implemented")

    def get_dimension(self) -> int:
        raise NotImplementedError("EmbeddingProvider.get_dimension is not implemented")


__all__ = ["EmbeddingProvider"]


