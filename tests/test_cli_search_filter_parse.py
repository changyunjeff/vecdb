from __future__ import annotations

import json
from typing import Any, Dict

from vecdb.cli import main


def test_cli_search_filter_parse_ok(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main([
        "--config",
        str(cfg_path),
        "search",
        "--top-k",
        "5",
        "--filter",
        '{"op":"and","filters":[{"field":"lang","op":"eq","value":"zh"}]}'
    ])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("top_k") == 5
    assert data.get("filter") == {
        "op": "and",
        "filters": [{"field": "lang", "op": "eq", "value": "zh"}],
    }


def test_cli_search_filter_invalid_json(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "search", "--filter", '{op:"and"}'])
    assert code == 2
    out = capsys.readouterr().out
    assert "invalid --filter JSON" in out


