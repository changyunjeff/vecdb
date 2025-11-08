from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List

import pytest

from vecdb.ttl import ttl_cleanup


class _ClientOK:
    def __init__(self, deleted: int = 3) -> None:
        self._deleted = int(deleted)

    def ttl_cleanup(self) -> int:
        return self._deleted


class _ClientFail:
    def ttl_cleanup(self) -> int:  # pragma: no cover - error path asserted via audit file
        raise RuntimeError("boom")


def _read_lines(p: Path) -> List[str]:
    with p.open("r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def test_ttl_audit_file_success(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audit_dir = tmp_path / "ttl_audit"
    monkeypatch.setenv("VECDB_TTL_AUDIT_DIR", str(audit_dir))
    cli = _ClientOK(deleted=5)
    deleted = ttl_cleanup(cli)
    assert deleted == 5

    # Verify audit file written
    day_files = list(audit_dir.glob("*.log"))
    assert len(day_files) == 1
    content = _read_lines(day_files[0])
    assert any(
        json.loads(line).get("event") == "ttl_cleanup"
        and json.loads(line).get("result") == "ok"
        and json.loads(line).get("deleted") == 5
        for line in content
    )


def test_ttl_audit_file_on_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audit_dir = tmp_path / "ttl_audit"
    monkeypatch.setenv("VECDB_TTL_AUDIT_DIR", str(audit_dir))
    cli = _ClientFail()
    with pytest.raises(RuntimeError):
        ttl_cleanup(cli)

    day_files = list(audit_dir.glob("*.log"))
    assert len(day_files) == 1
    content = _read_lines(day_files[0])
    # Should contain an error record
    assert any(json.loads(line).get("event") == "ttl_cleanup" and json.loads(line).get("result") == "error" for line in content)


