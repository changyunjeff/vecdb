from __future__ import annotations

from typing import Iterable, List, Optional


class EmbeddingProvider:
    """Minimal sentence-transformers provider with lazy loading and auto device.

    Capabilities:
    - Lazy model initialization on first encode
    - device="auto" → cuda if available, else cpu
    - Batch encoding with optional normalization
    - Dimension inference helper
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "auto",
        batch_size: int = 64,
        normalize: bool = True,
        dimension: Optional[int] = None,
    ) -> None:
        self._model_name = model_name
        self._device_pref = device
        self._batch_size = int(batch_size)
        self._normalize = bool(normalize)
        self._dimension_hint = dimension

        self._model = None
        self._device = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            import torch  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "sentence-transformers is required. Please install 'sentence-transformers'."
            ) from exc

        device = self._resolve_device()
        model = SentenceTransformer(self._model_name, device=device)
        self._model = model
        self._device = device

    def _resolve_device(self) -> str:
        if self._device is not None:
            return self._device
        pref = (self._device_pref or "auto").lower()
        if pref == "cpu":
            return "cpu"
        if pref == "cuda":
            return "cuda"
        try:
            import torch  # type: ignore

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            return "cpu"

    def encode_texts(self, texts: Iterable[str]) -> List[List[float]]:
        self._ensure_model()
        # sentence-transformers accepts Iterable[str]; returns ndarray or list
        embeddings = self._model.encode(  # type: ignore[attr-defined]
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            convert_to_numpy=True,
        )
        return embeddings.tolist()  # type: ignore[return-value]

    def get_dimension(self) -> int:
        if isinstance(self._dimension_hint, int) and self._dimension_hint > 0:
            return int(self._dimension_hint)
        self._ensure_model()
        try:
            dim = int(self._model.get_sentence_embedding_dimension())  # type: ignore[attr-defined]
            return dim
        except Exception:  # noqa: BLE001
            # Fallback: run a tiny encode to infer dimension
            test_vec = self.encode_texts(["test"])[0]
            return len(test_vec)


__all__ = ["EmbeddingProvider"]


