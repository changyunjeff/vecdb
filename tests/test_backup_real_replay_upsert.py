from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List

from vecdb.backup import real_replay_upsert


def _write_rows(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_real_replay_upsert_with_items_dedupe_and_limit(tmp_path: Any) -> None:
    now = datetime.utcnow()
    ts = int((now - timedelta(minutes=2)).timestamp() * 1000)
    # a is duplicated; b has invalid metadata type to trigger a per-item failure
    rows = [
        {"id": "a", "text": "t1", "vector": [0.1, 0.2], "metadata": {"k": 1}, "ts": ts},
        {"id": "a", "text": "t2", "vector": [0.3, 0.4], "metadata": {"k": 2}, "ts": ts},
        {"id": "b", "text": "tb", "vector": [0.5, 0.6], "metadata": ["bad"], "ts": ts},
    ]
    fpath = tmp_path / "failed_upsert_real.ndjson"
    _write_rows(str(fpath), rows)

    cfg = {
        "provider": "weaviate",  # minimal adapter, no external calls
        "index_name": "idx",
    }
    # With dedupe=true, candidates should be 2 (a,b). limit=2 => processed=2
    # 'a' succeeds, 'b' fails due to metadata type
    summary = real_replay_upsert(cfg, {"from": str(fpath), "dedupe": "true"}, limit=2)
    assert summary["candidates"] == 2
    assert summary["processed"] == 2
    assert summary["succeeded"] == 1
    assert summary["failed"] == 1
    assert summary["skipped"] == 0


