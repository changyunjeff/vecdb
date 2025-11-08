import pytest

from vecdb.config import config_from_dict
from vecdb.errors import ConfigError


def test_chunking_valid_tokens_priority():
    cfg = config_from_dict(
        {
            "provider": "pinecone",
            "index_name": "demo-index",
            "dimension": 3,
            "chunking": {
                "enabled": True,
                "chunk_size_tokens": 256,
                "overlap_tokens": 32,
                "overlap_ratio": 0.15,  # should be ignored when overlap_tokens provided
                "tokenizer": "auto",
                "prefer_sentence_boundary": True,
                "max_doc_tokens": 16000,
            },
        }
    )
    assert cfg.chunking is not None and cfg.chunking.enabled is True
    assert cfg.chunking.chunk_size_tokens == 256
    assert cfg.chunking.overlap_tokens == 32
    assert cfg.chunking.tokenizer == "auto"


def test_chunking_overlap_tokens_must_be_less_than_chunk_size():
    with pytest.raises(ConfigError):
        _ = config_from_dict(
            {
                "provider": "pinecone",
                "index_name": "demo-index",
                "dimension": 3,
                "chunking": {"enabled": True, "chunk_size_tokens": 128, "overlap_tokens": 128},
            }
        )


def test_chunking_overlap_ratio_must_be_in_open_interval():
    with pytest.raises(ConfigError):
        _ = config_from_dict(
            {
                "provider": "pinecone",
                "index_name": "demo-index",
                "dimension": 3,
                "chunking": {"enabled": True, "chunk_size_tokens": 128, "overlap_ratio": 1.0},
            }
        )
    with pytest.raises(ConfigError):
        _ = config_from_dict(
            {
                "provider": "pinecone",
                "index_name": "demo-index",
                "dimension": 3,
                "chunking": {"enabled": True, "chunk_size_tokens": 128, "overlap_ratio": 0.0},
            }
        )


def test_chunking_tokenizer_invalid_value_raises():
    with pytest.raises(ConfigError):
        _ = config_from_dict(
            {
                "provider": "pinecone",
                "index_name": "demo-index",
                "dimension": 3,
                "chunking": {
                    "enabled": True,
                    "chunk_size_tokens": 128,
                    "overlap_tokens": 16,
                    "tokenizer": "invalid-tokenizer",
                },
            }
        )

