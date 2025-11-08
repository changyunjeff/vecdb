from __future__ import annotations

import importlib
import os
import sys


def _reload_with_env(env: dict[str, str]):
    # Apply ENV before import
    for k, v in env.items():
        os.environ[k] = v
    # Ensure fresh import
    sys.modules.pop("service.http_app", None)
    return importlib.import_module("service.http_app")


def test_service_kwindex_env_stopwords_and_max_docs() -> None:
    mod = _reload_with_env(
        {
            "VECDB_KEYWORD_INDEX": "1",
            "VECDB_KW_STOPWORDS": "the, is,\nAND",
            "VECDB_KW_MAX_DOCS": "2",
            "VECDB_KW_K1": "1.5",
            "VECDB_KW_B": "0.7",
        }
    )

    # Use the process-local index instance
    idx = getattr(mod, "_KW_INDEX")

    # BM25 params should reflect ENV
    assert abs(getattr(idx, "_k1") - 1.5) < 1e-9
    assert abs(getattr(idx, "_b") - 0.7) < 1e-9

    # Stopwords should be filtered both in docs and queries
    idx.add("a", "alpha alpha alpha the THE")
    idx.add("b", "alpha")
    s = idx.score("alpha the and")
    assert s.get("a", 0.0) > s.get("b", 0.0)

    # Capacity should evict FIFO when exceeding 2 docs
    idx.add("d1", "foo")
    idx.add("d2", "bar")
    idx.add("d3", "foo")  # should evict the earliest of remaining docs
    s2 = idx.score("foo")
    # Ensure the last inserted is present
    assert s2.get("d3", 0.0) > 0.0

