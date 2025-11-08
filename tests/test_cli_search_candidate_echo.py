from __future__ import annotations

import json
from typing import Any, Dict

from vecdb.cli import main


def test_cli_search_candidate_from_config(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {
        "provider": "chroma",
        "index_name": "demo",
        "search": {"candidate_k": 200},
    }
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "search", "--top-k", "5"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert payload["code"] == 0
    data = payload.get("data") or {}
    assert data.get("op") == "search"
    assert data.get("top_k") == 5
    assert data.get("candidate_k") == 200


def test_cli_search_candidate_by_formula(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    # No search.candidate_k → fallback to max(5*top_k, 200)
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "search", "--top-k", "60"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    assert payload["code"] == 0
    data = payload.get("data") or {}
    assert data.get("top_k") == 60
    assert data.get("candidate_k") == 300


def test_cli_search_candidate_override_flag(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    # config has a different candidate_k, but CLI flag should override
    cfg: Dict[str, Any] = {
        "provider": "chroma",
        "index_name": "demo",
        "search": {"candidate_k": 999},
    }
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    code = main(["--config", str(cfg_path), "search", "--top-k", "5", "--candidate-k", "123"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("top_k") == 5
    assert data.get("candidate_k") == 123


def test_cli_search_candidate_clamped_to_topk(tmp_path: Any, capsys: Any) -> None:
    cfg_path = tmp_path / "config.json"
    cfg: Dict[str, Any] = {"provider": "chroma", "index_name": "demo"}
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    # provide smaller candidate_k than top_k, expect clamp to top_k
    code = main(["--config", str(cfg_path), "search", "--top-k", "50", "--candidate-k", "10"])
    assert code == 0
    out = capsys.readouterr().out.strip()
    payload = json.loads(out)
    data = payload.get("data") or {}
    assert data.get("top_k") == 50
    assert data.get("candidate_k") == 50


