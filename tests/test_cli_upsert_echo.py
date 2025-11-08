from __future__ import annotations

import json
from typing import Any, Dict, List

from vecdb.cli import main


def test_cli_upsert_items_parse(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    items: List[Dict[str, Any]] = [
        {"id": "a", "vector": [0.1, 0.2], "metadata": {"tag": "x"}},
        {"id": "b", "text": "hello", "vector": [0.3, 0.4]},
    ]
    code = main(["--config", str(cfg_path), "upsert", "--items", json.dumps(items)])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("op") == "upsert"
    assert isinstance(data.get("items"), list)
    assert len(data.get("items")) == 2


def test_cli_upsert_items_invalid_json(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "upsert", "--items", "{id:}"])
    assert code != 0
    out = capsys.readouterr().out
    assert "invalid --items JSON" in out


