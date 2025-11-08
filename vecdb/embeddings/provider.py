from __future__ import annotations

from typing import Iterable, List, Optional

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
        # Resolve device: "auto" → prefer MPS, then CUDA, else CPU. Accept explicit strings as-is.
        resolved_device = _resolve_device(device)
        # Lazy to speed import; constructing once here is fine for service scope
        self._model = SentenceTransformer(model_name, device=resolved_device)

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise ValueError("texts must be a list of strings")
        # SBERT typically returns a numpy array; test doubles may return lists.
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        # Support both numpy arrays (with .tolist) and already-materialized lists
        if hasattr(vectors, "tolist"):
            data = vectors.tolist()  # type: ignore[no-any-return]
        else:
            data = vectors
        return [list(map(float, row)) for row in data]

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


class EmbeddingProvider:
    """Minimal embedding provider built on top of ``TextEmbedder``.

    Parameters
    ----------
    cfg: VectorDBConfig
        Configuration containing ``embedding`` settings. Must include a
        supported provider (defaults to sentence-transformers) and
        ``model_name``.

    Notes
    -----
    - This implementation performs no network or file I/O beyond what
      ``sentence-transformers`` does during model loading.
    - ``get_dimension`` prefers the configured dimension; if absent, it
      attempts to query the underlying model for its embedding dimension.
    """

    def __init__(self, cfg: VectorDBConfig) -> None:
        emb = getattr(cfg, "embedding", None)
        if emb is None or not getattr(emb, "model_name", None):
            raise ConfigError("Embedding config with model_name is required")
        self._cfg = cfg
        self._embedder = create_text_embedder(cfg)
        if self._embedder is None:
            raise ConfigError("Failed to create text embedder from config")
        # Resolve dimension: config first, then model capability
        dim = getattr(emb, "dimension", None)
        if dim is None:
            model = getattr(self._embedder, "_model", None)
            getter = getattr(model, "get_sentence_embedding_dimension", None)
            if callable(getter):
                try:
                    dim = int(getter())
                except Exception:
                    dim = None
        if dim is None:
            raise ConfigError("Unable to determine embedding dimension")
        self._dimension: int = int(dim)

    def encode_texts(self, texts: Iterable[str]) -> List[List[float]]:
        # Normalize to list[str]
        items = list(texts)
        return self._embedder.embed(items)

    def get_dimension(self) -> int:
        return self._dimension


def create_embedding_provider(cfg: VectorDBConfig) -> Optional[EmbeddingProvider]:
    """Create an ``EmbeddingProvider`` when embedding is configured; else None.

    Parameters
    ----------
    cfg: VectorDBConfig
        Parsed configuration object.

    Returns
    -------
    Optional[EmbeddingProvider]
        A provider instance when embedding is configured, otherwise ``None``.
    """
    emb = getattr(cfg, "embedding", None)
    if emb is None or not getattr(emb, "model_name", None):
        return None
    return EmbeddingProvider(cfg)


__all__ = [
    "TextEmbedder",
    "create_text_embedder",
    "EmbeddingProvider",
    "create_embedding_provider",
]


def _resolve_device(device: str) -> str:
    """Normalize device string for torch/SentenceTransformer.

    Parameters
    ----------
    device: str
        Requested device string. "auto" resolves to an available device.

    Returns
    -------
    str
        A valid device identifier understood by torch (e.g., "cpu", "cuda", "mps").
    """
    value = (device or "auto").strip().lower()
    if value != "auto":
        return device
    # Auto-detect order: MPS (Apple), CUDA, fallback CPU
    try:
        import torch  # type: ignore

        has_mps = bool(getattr(torch.backends, "mps", None)) and bool(torch.backends.mps.is_available())
        if has_mps:
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        # If torch probing fails, use CPU
        return "cpu"
    return "cpu"

