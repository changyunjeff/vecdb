import pytest

from vecdb.config import config_from_dict
from vecdb.errors import ConfigError


def test_pinecone_index_name_invalid_underscore():
    with pytest.raises(ConfigError):
        config_from_dict({"provider": "pinecone", "index_name": "demo_index"})


def test_pinecone_index_name_valid_hyphen():
    cfg = config_from_dict({"provider": "pinecone", "index_name": "demo-index"})
    assert cfg.index_name == "demo-index"


