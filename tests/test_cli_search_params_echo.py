from __future__ import annotations

import json
from typing import Any, Dict

from vecdb.cli import main


def test_cli_search_params_parse_ok(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main([
        "--config",
        str(cfg_path),
        "search",
        "--top-k",
        "5",
        "--params",
        '{"candidate_k": 256, "alpha": 0.6, "beta": 0.4}',
    ])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("op") == "search"
    assert data.get("params") == {"candidate_k": 256, "alpha": 0.6, "beta": 0.4}


def test_cli_search_params_invalid_json(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "search", "--params", '{alpha:0.7}'])
    assert code == 2
    out = capsys.readouterr().out
    assert "invalid --params JSON" in out


