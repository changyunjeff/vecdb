from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any, List, Dict

from vecdb.cli import main


def _write_lines(path: str, rows: List[Dict[str, Any]]) -> None:
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_cli_replay_apply_items_with_limit_and_dedupe(tmp_path: Any, capsys: Any) -> None:
    now = datetime.utcnow()
    ts = int((now - timedelta(minutes=1)).timestamp() * 1000)
    rows = [
        {"id": "a", "text": "a1", "vector": [0.1, 0.2], "metadata": {"k": 1}, "version": 1, "ts": ts},
        {"id": "b", "text": "b", "vector": [0.3, 0.4], "metadata": {"k": 2}, "version": 1, "ts": ts},
        {"id": "a", "text": "a2", "vector": [0.5, 0.6], "metadata": {"k": 3}, "version": 2, "ts": ts},
    ]
    fpath = tmp_path / "failed_upsert_items_cli.ndjson"
    _write_lines(str(fpath), rows)

    # dedupe should reduce candidates to 2 (a,b); limit=1 leads to skipped=1
    code = main(["replay", "--from", str(fpath), "--dedupe", "--apply", "--items", "--limit", "1"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert payload.get("code") == 0
    data = payload.get("data") or {}
    assert data.get("op") == "replay"
    assert data.get("apply") is True
    assert data.get("items") is True
    summary = data.get("summary") or {}
    assert summary.get("candidates") == 2
    assert summary.get("processed") == 1
    assert summary.get("succeeded") == 1
    assert summary.get("failed") == 0
    assert summary.get("skipped") == 1


