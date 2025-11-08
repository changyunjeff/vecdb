from __future__ import annotations

import json
from typing import Any, Dict

from vecdb.cli import main


def test_cli_search_candidate_env_overrides_when_no_flag(tmp_path: Any, capsys: Any, monkeypatch: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    monkeypatch.setenv("VECDB_SEARCH_CANDIDATE_K", "333")

    code = main(["--config", str(cfg_path), "search", "--top-k", "5"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("top_k") == 5
    assert data.get("candidate_k") == 333


