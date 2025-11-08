from __future__ import annotations

import json
import os
from datetime import datetime

from vecdb.backup import write_failed_batch


def test_write_failed_batch_creates_daily_ndjson(tmp_path, monkeypatch):
    # Arrange: redirect backup dir to a temp path
    out_dir = tmp_path / "backup_out"
    monkeypatch.setenv("VECDB_BACKUP_DIR", str(out_dir))

    # Act
    write_failed_batch(["a", "b"], reason="DimensionMismatch(2!=384)")

    # Assert: file with today's date exists and has two lines
    date_str = datetime.utcnow().strftime("%Y%m%d")
    fpath = out_dir / f"failed_upsert_{date_str}.ndjson"
    assert fpath.exists()
    content = fpath.read_text(encoding="utf-8").strip().splitlines()
    assert len(content) == 2
    rows = [json.loads(line) for line in content]
    ids = {r.get("id") for r in rows}
    assert ids == {"a", "b"}
    # error field should be present and ts should be int
    for r in rows:
        assert isinstance(r.get("error"), str)
        assert isinstance(r.get("ts"), int)


