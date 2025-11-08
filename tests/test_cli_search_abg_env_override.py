from __future__ import annotations

import json
from typing import Any, Dict

from vecdb.cli import main


def test_cli_search_alpha_beta_gamma_env_overrides_when_no_params(tmp_path: Any, capsys: Any, monkeypatch: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    monkeypatch.setenv("VECDB_SEARCH_ALPHA", "0.21")
    monkeypatch.setenv("VECDB_SEARCH_BETA", "0.22")
    monkeypatch.setenv("VECDB_SEARCH_GAMMA", "0.23")

    code = main(["--config", str(cfg_path), "search", "--top-k", "5"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("alpha") == 0.21
    assert data.get("beta") == 0.22
    assert data.get("gamma") == 0.23


