from __future__ import annotations

import json
from typing import Any, Dict

from vecdb.cli import main


def test_cli_search_vector_parsed_to_floats(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "search", "--top-k", "3", "--vector", "0.1, 0.2,0.3"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("op") == "search"
    assert data.get("top_k") == 3
    assert data.get("vector") == [0.1, 0.2, 0.3]


def test_cli_search_vector_invalid_returns_code_2(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "search", "--vector", "0.1,abc,0.3"])
    assert code == 2
    out = capsys.readouterr().out
    assert "invalid --vector list" in out


