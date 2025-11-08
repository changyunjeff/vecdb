from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List

from vecdb.cli import main


def _write_lines(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_config(path: str, cfg: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(cfg, ensure_ascii=False))


def test_cli_replay_apply_real_items_with_limit_and_dedupe(tmp_path: Any, capsys: Any) -> None:
    now = datetime.utcnow()
    ts = int((now - timedelta(minutes=2)).timestamp() * 1000)
    rows = [
        {"id": "a", "text": "t1", "vector": [0.1, 0.2], "metadata": {"k": 1}, "ts": ts},
        {"id": "a", "text": "t2", "vector": [0.3, 0.4], "metadata": {"k": 2}, "ts": ts},
        {"id": "b", "text": "tb", "vector": [0.5, 0.6], "metadata": ["bad"], "ts": ts},
    ]
    fpath = tmp_path / "failed_upsert_real_cli.ndjson"
    _write_lines(str(fpath), rows)

    # Minimal JSON config for weaviate provider
    cfg_path = tmp_path / "cfg.json"
    _write_config(str(cfg_path), {"provider": "weaviate", "index_name": "idx"})

    code = main(
        [
            "--config",
            str(cfg_path),
            "replay",
            "--from",
            str(fpath),
            "--dedupe",
            "--apply-real",
            "--limit",
            "2",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert payload.get("code") == 0
    data = payload.get("data") or {}
    assert data.get("op") == "replay"
    assert data.get("apply") is True
    assert data.get("items") is True
    assert data.get("real") is True
    summary = data.get("summary") or {}
    assert summary.get("candidates") == 2
    assert summary.get("processed") == 2
    assert summary.get("succeeded") == 1
    assert summary.get("failed") == 1
    assert summary.get("skipped") == 0


