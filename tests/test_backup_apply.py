from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from typing import Dict, List

from vecdb.backup import apply_replay, iter_failed_ids


def _write_rows(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_iter_failed_ids_and_apply_replay_with_filters_and_dedupe(tmp_path):
    now = datetime.utcnow()
    ts_old = int((now - timedelta(hours=2)).timestamp() * 1000)
    ts_new = int((now - timedelta(minutes=5)).timestamp() * 1000)

    rows = [
        {"id": "a", "ts": ts_old, "error": "e1"},
        {"id": "b", "ts": ts_new, "error": "e2"},
        {"id": "a", "ts": ts_new, "error": "e3"},  # duplicate id
        {"id": "", "ts": ts_new, "error": "e4"},    # invalid id
        {"id": "c", "ts": "bad", "error": "e5"},   # bad ts
        {"bad": "line"},                            # malformed
    ]
    fpath = tmp_path / "custom" / "failed_upsert_apply.ndjson"
    _write_rows(str(fpath), rows)

    # 1) Iterate with since filter: exclude first 'a' (ts_old), invalid/bad skipped
    ids = list(iter_failed_ids({"from": str(fpath), "since": str(ts_new)}))
    assert ids == ["b", "a"]

    # 2) Dedupe across entire file (since includes all), expect a,b,c
    ids_dedupe = list(iter_failed_ids({"from": str(fpath), "since": str(ts_old), "dedupe": "true"}))
    assert ids_dedupe == ["a", "b", "c"]

    # 3) Apply replay with a handler that marks 'b' as failure, rest success
    seen: List[str] = []

    def handler(x: str) -> bool:
        seen.append(x)
        return x != "b"

    summary = apply_replay(handler, {"from": str(fpath), "since": str(ts_old), "dedupe": "true"})
    # candidates should be 3 (a,b,c) per hints; processed=3; succeeded=2; failed=1; skipped=0
    assert summary["candidates"] == 3
    assert summary["processed"] == 3
    assert summary["succeeded"] == 2
    assert summary["failed"] == 1
    assert summary["skipped"] == 0
    # handler seen order should match iterator order
    assert seen == ["a", "b", "c"]

    # 4) Apply with limit=2 -> processed=2, skipped=1
    seen2: List[str] = []

    def handler2(x: str) -> bool:
        seen2.append(x)
        return True

    summary2 = apply_replay(handler2, {"from": str(fpath), "since": str(ts_old), "dedupe": "true"}, limit=2)
    assert summary2["candidates"] == 3
    assert summary2["processed"] == 2
    assert summary2["succeeded"] == 2
    assert summary2["failed"] == 0
    assert summary2["skipped"] == 1
    assert seen2 == ["a", "b"]


