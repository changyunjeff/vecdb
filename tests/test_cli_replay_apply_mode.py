from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from vecdb.cli import main


def _write_lines(path: str, rows: list[dict]) -> None:
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_cli_replay_apply_with_limit(tmp_path: Any, capsys: Any) -> None:
    now = datetime.utcnow()
    ts = int((now - timedelta(minutes=1)).timestamp() * 1000)
    rows = [
        {"id": "a", "ts": ts},
        {"id": "b", "ts": ts},
        {"id": "c", "ts": ts},
    ]
    fpath = tmp_path / "failed_upsert_apply1.ndjson"
    _write_lines(str(fpath), rows)

    code = main(["replay", "--from", str(fpath), "--apply", "--limit", "2"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert payload.get("code") == 0
    data = payload.get("data") or {}
    assert data.get("op") == "replay"
    assert data.get("apply") is True
    summary = data.get("summary") or {}
    assert summary.get("candidates") == 3
    assert summary.get("processed") == 2
    assert summary.get("succeeded") == 2
    assert summary.get("failed") == 0
    assert summary.get("skipped") == 1


def test_cli_replay_apply_with_dedupe(tmp_path: Any, capsys: Any) -> None:
    now = datetime.utcnow()
    ts = int((now - timedelta(minutes=1)).timestamp() * 1000)
    # duplicate ids should be deduped to 2 candidates
    rows = [
        {"id": "x", "ts": ts},
        {"id": "y", "ts": ts},
        {"id": "x", "ts": ts},
    ]
    fpath = tmp_path / "failed_upsert_apply2.ndjson"
    _write_lines(str(fpath), rows)

    code = main(["replay", "--from", str(fpath), "--dedupe", "--apply"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("apply") is True
    summary = data.get("summary") or {}
    assert summary.get("candidates") == 2
    assert summary.get("processed") == 2
    assert summary.get("succeeded") == 2
    assert summary.get("failed") == 0
    assert summary.get("skipped") == 0


