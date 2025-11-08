from __future__ import annotations

import json
from typing import Any, Dict

from vecdb.cli import main


def test_cli_search_keyword_echo(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main([
        "--config",
        str(cfg_path),
        "search",
        "--top-k",
        "5",
        "--keyword",
        "neural search",
    ])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("op") == "search"
    assert data.get("keyword") == "neural search"


def test_cli_search_keyword_none_by_default(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "search", "--top-k", "3"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert "keyword" in data
    assert data.get("keyword") is None


