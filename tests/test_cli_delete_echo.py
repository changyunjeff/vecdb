from __future__ import annotations

import json
from typing import Any, Dict

from vecdb.cli import main


def test_cli_delete_ids_parse(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "delete", "--ids", "a,b,c"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("ids") == ["a", "b", "c"]
    assert data.get("filter") is None


def test_cli_delete_filter_parse(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "delete", "--filter", '{"tag": "x"}'])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("ids") is None
    assert data.get("filter") == {"tag": "x"}


def test_cli_delete_filter_invalid_json(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "delete", "--filter", "{tag: x}"])
    assert code != 0
    out = capsys.readouterr().out
    assert "invalid --filter JSON" in out


