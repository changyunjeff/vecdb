from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List

from vecdb.backup import apply_replay_items, iter_failed_items


def _write_lines(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_iter_and_apply_replay_items_with_payload_and_dedupe(tmp_path: Any) -> None:
    now = datetime.utcnow()
    ts_old = int((now - timedelta(hours=1)).timestamp() * 1000)
    ts_new = int((now - timedelta(minutes=1)).timestamp() * 1000)

    rows = [
        {"id": "a", "text": "old a", "vector": [0.1, 0.2], "metadata": {"lang": "en"}, "version": 1, "ts": ts_old},
        {"id": "b", "text": "b text", "vector": [0.3, 0.4], "metadata": {"lang": "zh"}, "version": 2, "ts": ts_new},
        # duplicate id 'a' with newer ts and different payload; dedupe should keep first occurrence in iterator order
        {"id": "a", "text": "new a", "vector": [0.5, 0.6], "metadata": {"lang": "en"}, "version": 3, "ts": ts_new},
        # malformed/invalid rows
        {"bad": "line"},
        {"id": "", "ts": ts_new},
    ]
    fpath = tmp_path / "failed_upsert_items.ndjson"
    _write_lines(str(fpath), rows)

    # 1) Iterate items with since=ts_old should include all valid ids (a,b,a), then dedupe to a,b
    items = list(iter_failed_items({"from": str(fpath), "since": str(ts_old)}))
    assert [it["id"] for it in items] == ["a", "b", "a"]

    items_deduped = list(iter_failed_items({"from": str(fpath), "since": str(ts_old), "dedupe": "true"}))
    assert [it["id"] for it in items_deduped] == ["a", "b"]
    # Ensure payload fields exist for 'a' first occurrence
    first_a = items_deduped[0]
    assert first_a.get("text") == "old a"
    assert isinstance(first_a.get("vector"), list)
    assert isinstance(first_a.get("metadata"), dict)
    assert first_a.get("version") == 1

    # 2) Apply replay over items with limit=1
    seen: List[str] = []

    def handler(item: Dict[str, Any]) -> bool:
        seen.append(item["id"])
        # simulate success
        return True

    summary = apply_replay_items(handler, {"from": str(fpath), "since": str(ts_old), "dedupe": "true"}, limit=1)
    # candidates should reflect deduped count (a,b)=2; processed=1; succeeded=1; failed=0; skipped=1
    assert summary["candidates"] == 2
    assert summary["processed"] == 1
    assert summary["succeeded"] == 1
    assert summary["failed"] == 0
    assert summary["skipped"] == 1
    assert seen == ["a"]


