from __future__ import annotations

import os
from typing import Dict, Any

import pytest

from vecdb.config import config_from_dict, VectorDBConfig
from vecdb.errors import ConfigError
from vecdb.factory import _resolve_candidate_k


def _make_cfg(search: Dict[str, Any] | None = None) -> VectorDBConfig:
    base: Dict[str, Any] = {"provider": "chroma"}
    if search is not None:
        base["search"] = dict(search)
    return config_from_dict(base)


def test_env_overrides_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VECDB_SEARCH_CANDIDATE_K", "456")
    cfg = _make_cfg({"candidate_k": 123})
    assert _resolve_candidate_k(cfg) == 456


def test_yaml_used_when_no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VECDB_SEARCH_CANDIDATE_K", raising=False)
    cfg = _make_cfg({"candidate_k": 321})
    assert _resolve_candidate_k(cfg) == 321


def test_default_used_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VECDB_SEARCH_CANDIDATE_K", raising=False)
    cfg = _make_cfg()
    assert _resolve_candidate_k(cfg) == 200


def test_yaml_invalid_falls_back_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VECDB_SEARCH_CANDIDATE_K", raising=False)
    cfg = _make_cfg({"candidate_k": "not-int"})
    assert _resolve_candidate_k(cfg) == 200


def test_env_invalid_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VECDB_SEARCH_CANDIDATE_K", "oops")
    cfg = _make_cfg({"candidate_k": 111})
    with pytest.raises(ConfigError):
        _ = _resolve_candidate_k(cfg)


