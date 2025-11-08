from __future__ import annotations

import json
from typing import Any, Dict

from vecdb.cli import main


def test_cli_init_echo_dimension_metric(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {
        "provider": "chroma",
        "index_name": "demo",
        "dimension": 768,
        "metric": "cosine",
    }
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "init"])
    assert code == 0

    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert payload["code"] == 0
    assert payload["message"] == "未实现"
    data = payload.get("data") or {}
    assert data.get("op") == "init"
    assert data.get("provider") == "chroma"
    assert data.get("index_name") == "demo"
    assert data.get("dimension") == 768
    assert data.get("metric") == "cosine"


