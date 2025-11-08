import math

from vecdb.config import config_from_dict
from vecdb.factory import create_client
from vecdb.utils import chunk_texts_for_upsert


def _expected_chunks(n_tokens: int, chunk_size: int, overlap: int) -> int:
    if n_tokens <= 0:
        return 1
    if chunk_size <= 0:
        raise AssertionError("invalid test: chunk_size must be > 0")
    if overlap >= chunk_size:
        raise AssertionError("invalid test: overlap must be < chunk_size")
    step = chunk_size - overlap
    # inclusive trailing remainder window
    return math.ceil(n_tokens / step)


def test_chunking_applied_in_weaviate_skeleton():
    # 10 tokens with whitespace split
    text = "a b c d e f g h i j"
    cfg = config_from_dict(
        {
            "provider": "weaviate",
            "index_name": "demo-index",
            "chunking": {
                "enabled": True,
                "chunk_size_tokens": 4,
                "overlap_tokens": 2,
                "tokenizer": "whitespace",
            },
        }
    )
    client = create_client(cfg)
    res = client.upsert_texts(ids=["doc1"], texts=[text], metadata=[{}])
    assert res.inserted == _expected_chunks(10, 4, 2)


def test_chunk_texts_for_upsert_outputs_chunk_metadata():
    from vecdb.config import VectorDBConfig, ChunkingConfig

    cfg = VectorDBConfig(
        provider="weaviate",
        index_name="demo-index",
        chunking=ChunkingConfig(enabled=True, chunk_size_tokens=3, overlap_tokens=1, tokenizer="whitespace"),
    )
    ids, texts, metas = chunk_texts_for_upsert(["p1"], ["a b c d e"], [{"source": "unit"}], cfg)
    assert len(ids) == 3  # [a b c], [c d e], [e] last chunk is smaller window
    assert metas is not None
    assert all(m["parent_id"] == "p1" for m in metas)
    assert metas[0]["chunk_index"] == 0 and metas[-1]["chunk_index"] == len(ids) - 1
    assert all(m["num_chunks"] == len(ids) for m in metas)


