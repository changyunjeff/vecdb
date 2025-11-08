from __future__ import annotations

from typing import Any

import logging
import pytest

from vecdb.ttl import ttl_cleanup


class _DummyClientOK:
    def __init__(self, deleted: int = 7) -> None:
        self._deleted = int(deleted)
        self.called = 0

    def ttl_cleanup(self) -> int:
        self.called += 1
        return self._deleted


class _DummyClientFail:
    def ttl_cleanup(self) -> int:  # pragma: no cover - error path verified via logs
        raise RuntimeError("boom")


def test_ttl_cleanup_emits_audit_log(caplog: pytest.LogCaptureFixture) -> None:
    client = _DummyClientOK(deleted=7)
    with caplog.at_level(logging.INFO):
        deleted = ttl_cleanup(client)
    assert deleted == 7
    # Expect an audit log with event=ttl_cleanup and deleted count
    events = [
        (rec.msg, getattr(rec, "event", None), getattr(rec, "deleted", None))
        for rec in caplog.records
    ]
    assert any(msg == "ttl_cleanup" and ev == "ttl_cleanup" and d == 7 for msg, ev, d in events)


def test_ttl_cleanup_error_path_logs_and_raises(caplog: pytest.LogCaptureFixture) -> None:
    client = _DummyClientFail()
    with pytest.raises(RuntimeError):
        with caplog.at_level(logging.ERROR):
            ttl_cleanup(client)
    # Expect an error audit log with event=ttl_cleanup
    assert any(
        rec.levelno >= logging.ERROR and getattr(rec, "event", None) == "ttl_cleanup"
        for rec in caplog.records
    )


