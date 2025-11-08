from __future__ import annotations

import json
import os
from datetime import datetime, timedelta

from vecdb.backup import replay_failed_batches, write_failed_batch


def _write_lines(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_replay_from_specific_file_with_dedupe_and_since(tmp_path):
    # Prepare NDJSON with duplicate ids and mixed timestamps
    now = datetime.utcnow()
    ts_old = int((now - timedelta(hours=2)).timestamp() * 1000)
    ts_new = int((now - timedelta(minutes=5)).timestamp() * 1000)

    rows = [
        {"id": "a", "ts": ts_old, "error": "e1"},
        {"id": "b", "ts": ts_new, "error": "e2"},
        {"id": "a", "ts": ts_new, "error": "e3"},  # duplicate id
        {"id": "", "ts": ts_new, "error": "e4"},    # invalid id
        {"id": "c", "ts": "bad", "error": "e5"},   # bad ts
        {"bad": "line"},                                 # missing id
    ]

    fpath = tmp_path / "custom" / "failed_upsert_custom.ndjson"
    _write_lines(str(fpath), rows)

    # since filter excludes the first row (ts_old)
    since_ms = ts_new
    count_no_dedupe = replay_failed_batches({"from": str(fpath), "since": str(since_ms)})
    assert count_no_dedupe == 2  # b(ts_new), a(ts_new); invalid/bad skipped

    count_dedupe = replay_failed_batches({
        "from": str(fpath),
        "since": str(ts_old),  # include all by ts
        "dedupe": "true",
    })
    # ids: a,b,a,('',skip),c(bad ts but no since filter) => a,b,c -> dedupe => 3
    assert count_dedupe == 3


def test_replay_default_daily_file(tmp_path, monkeypatch):
    # Write today's NDJSON via the public writer and read it back via replay
    out_dir = tmp_path / "backup_out"
    monkeypatch.setenv("VECDB_BACKUP_DIR", str(out_dir))

    write_failed_batch(["x1", "x2"], reason="test")

    date_str = datetime.utcnow().strftime("%Y%m%d")
    fpath = out_dir / f"failed_upsert_{date_str}.ndjson"
    assert fpath.exists()

    # No hints -> default to today's file in VECDB_BACKUP_DIR
    count = replay_failed_batches(None)
    assert count == 2


