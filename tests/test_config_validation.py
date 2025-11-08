from __future__ import annotations

import pytest

from vecdb.config import config_from_dict, VectorDBConfig
from vecdb.errors import ConfigError


def test_config_accepts_defaults_when_index_name_missing() -> None:
    cfg: VectorDBConfig = config_from_dict({"provider": "chroma"})
    assert cfg.provider == "chroma"
    assert isinstance(cfg.index_name, str) and len(cfg.index_name) > 0


def test_config_rejects_empty_index_name() -> None:
    with pytest.raises(ConfigError):
        config_from_dict({"provider": "chroma", "index_name": ""})


