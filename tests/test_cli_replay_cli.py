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


def test_cli_replay_counts_candidates_with_dedupe(tmp_path: Any, capsys: Any) -> None:
    now = datetime.utcnow()
    ts1 = int((now - timedelta(minutes=10)).timestamp() * 1000)
    ts2 = int((now - timedelta(minutes=5)).timestamp() * 1000)
    rows = [
        {"id": "a", "ts": ts1},
        {"id": "b", "ts": ts2},
        {"id": "a", "ts": ts2},  # duplicate id
    ]
    fpath = tmp_path / "failed_upsert_test.ndjson"
    _write_lines(str(fpath), rows)

    code = main(["replay", "--from", str(fpath), "--dedupe"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert payload.get("code") == 0
    data = payload.get("data") or {}
    assert data.get("op") == "replay"
    # dedupe a,b,a -> 2
    assert data.get("candidates") == 2


def test_cli_replay_since_filters(tmp_path: Any, capsys: Any) -> None:
    now = datetime.utcnow()
    ts_old = int((now - timedelta(hours=2)).timestamp() * 1000)
    ts_new = int((now - timedelta(minutes=1)).timestamp() * 1000)
    rows = [
        {"id": "x1", "ts": ts_old},
        {"id": "x2", "ts": ts_new},
    ]
    fpath = tmp_path / "failed_upsert_test2.ndjson"
    _write_lines(str(fpath), rows)

    code = main(["replay", "--from", str(fpath), "--since", str(ts_new)])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("candidates") == 1


