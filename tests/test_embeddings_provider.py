from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List

import builtins

import pytest

from vecdb.config import VectorDBConfig
from vecdb.embeddings.provider import (
    EmbeddingProvider,
    TextEmbedder,
    create_embedding_provider,
    create_text_embedder,
)
from vecdb.errors import ConfigError


class _MockSTModel:
    def __init__(self, model_name: str, device: str = "auto") -> None:  # noqa: ARG002
        self._model_name = model_name
        self._device = device

    def encode(
        self,
        texts: List[str],
        *,
        batch_size: int = 64,  # noqa: ARG002
        normalize_embeddings: bool = True,  # noqa: ARG002
        convert_to_numpy: bool = True,  # noqa: ARG002
        show_progress_bar: bool = False,  # noqa: ARG002
    ) -> Any:
        # Return a shape (n, 3) nested list to avoid numpy dependency
        return [[float(i), 0.0, 1.0] for i, _ in enumerate(texts)]

    def get_sentence_embedding_dimension(self) -> int:
        return 3


def _install_fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mod = SimpleNamespace(SentenceTransformer=_MockSTModel)
    monkeypatch.setitem(builtins.__dict__.setdefault("__test_modules__", {}), "sentence_transformers", fake_mod)
    # Patch import path used inside provider module
    import sys

    sys.modules["sentence_transformers"] = fake_mod  # type: ignore[assignment]


def test_create_text_embedder_none_without_embedding() -> None:
    cfg = VectorDBConfig(provider="chroma", index_name="demo")
    assert create_text_embedder(cfg) is None


def test_text_embedder_embed_with_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_sentence_transformers(monkeypatch)
    cfg = VectorDBConfig(
        provider="chroma",
        index_name="demo",
        embedding={"model_name": "mock-model", "normalize": True, "batch_size": 2},  # type: ignore[typeddict-item]
    )
    embedder = create_text_embedder(cfg)
    assert embedder is not None
    vecs = embedder.embed(["a", "b"])  # type: ignore[union-attr]
    assert isinstance(vecs, list) and len(vecs) == 2
    assert all(isinstance(x, list) and len(x) == 3 for x in vecs)


def test_embedding_provider_dimension_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_sentence_transformers(monkeypatch)
    # Without explicit dimension, provider should query model for dimension
    cfg = VectorDBConfig(
        provider="chroma",
        index_name="demo",
        embedding={"model_name": "mock-model"},  # type: ignore[typeddict-item]
    )
    provider = EmbeddingProvider(cfg)
    assert provider.get_dimension() == 3
    vecs = provider.encode_texts(["x"])  # smoke
    assert isinstance(vecs, list) and len(vecs) == 1 and len(vecs[0]) == 3


def test_create_embedding_provider_returns_none_when_missing_model() -> None:
    cfg = VectorDBConfig(provider="chroma", index_name="demo", embedding={})  # type: ignore[arg-type]
    assert create_embedding_provider(cfg) is None


