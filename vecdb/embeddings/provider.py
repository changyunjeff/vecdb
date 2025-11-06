from __future__ import annotations

from typing import List, Optional

from ..config import VectorDBConfig
from ..errors import ConfigError


class TextEmbedder:
    """Minimal text embedder interface.

    Notes
    -----
    - Provides a thin wrapper around sentence-transformers when available.
    - Callers should handle ConfigError to fall back gracefully if the
      dependency is not installed.
    """

    def __init__(self, model_name: str, device: str = "auto", normalize: bool = True, batch_size: int = 64) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise ConfigError("sentence-transformers is required for text embeddings.") from exc
        self._normalize = bool(normalize)
        self._batch_size = int(batch_size)
        # Lazy to speed import; constructing once here is fine for service scope
        self._model = SentenceTransformer(model_name, device=device)

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise ValueError("texts must be a list of strings")
        # SBERT returns numpy array; convert to python list[float]
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [list(row.tolist()) for row in vectors]  # type: ignore[attr-defined]

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]


def create_text_embedder(cfg: VectorDBConfig) -> Optional[TextEmbedder]:
    """Create a TextEmbedder from config, or return None if not configured.

    The config is expected to define `embedding` with a model name. Provider
    name is currently advisory and defaults to sentence-transformers.
    """
    emb = getattr(cfg, "embedding", None)
    if emb is None:
        return None
    model_name = getattr(emb, "model_name", None)
    if not model_name:
        return None
    provider = (getattr(emb, "provider", None) or "sentence-transformers").lower()
    if provider not in {"sentence-transformers", "sbert", "sentence_transformers"}:
        # Only sentence-transformers is supported in this minimal implementation
        raise ConfigError(f"Embedding provider '{provider}' is not supported")
    return TextEmbedder(
        model_name=model_name,
        device=getattr(emb, "device", "auto"),
        normalize=bool(getattr(emb, "normalize", True)),
        batch_size=int(getattr(emb, "batch_size", 64)),
    )


__all__ = ["TextEmbedder", "create_text_embedder"]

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


