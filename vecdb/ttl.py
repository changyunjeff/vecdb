from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime

from .interfaces import VectorDBClient
from .utils import get_logger

_logger = get_logger(__name__)


def ttl_cleanup(client: VectorDBClient) -> int:
    """Trigger provider-level TTL cleanup via the given client.

    Parameters
    ----------
    client : VectorDBClient
        An initialized vector database client. The client is expected to
        implement ``ttl_cleanup()`` according to the provider's capability.

    Returns
    -------
    int
        Number of records deleted by TTL cleanup. Providers that do not support
        TTL should return 0.

    Raises
    ------
    Any
        Propagates exceptions from the underlying client. Callers may catch and
        translate errors per上层策略。
    """
    trace_id = str(uuid.uuid4())
    start = time.time()
    try:
        deleted = int(client.ttl_cleanup())
        elapsed_ms = int((time.time() - start) * 1000)
        _logger.info(
            "ttl_cleanup",
            extra={
                "event": "ttl_cleanup",
                "trace_id": trace_id,
                "elapsed_ms": elapsed_ms,
                "deleted": deleted,
                "client_class": client.__class__.__name__,
            },
        )
        _write_ttl_audit(
            payload={
                "event": "ttl_cleanup",
                "trace_id": trace_id,
                "elapsed_ms": elapsed_ms,
                "deleted": int(deleted),
                "result": "ok",
            }
        )
        return deleted
    except Exception:
        elapsed_ms = int((time.time() - start) * 1000)
        _logger.error(
            "ttl_cleanup_failed",
            exc_info=True,
            extra={
                "event": "ttl_cleanup",
                "trace_id": trace_id,
                "elapsed_ms": elapsed_ms,
                "client_class": client.__class__.__name__,
            },
        )
        _write_ttl_audit(
            payload={
                "event": "ttl_cleanup",
                "trace_id": trace_id,
                "elapsed_ms": elapsed_ms,
                "result": "error",
            }
        )
        raise


def _write_ttl_audit(*, payload: dict) -> None:
    """Best-effort append-only audit line to ttl/YYYYMMDD.log (JSON Lines).

    The directory can be overridden by ENV ``VECDB_TTL_AUDIT_DIR`` (or lowercase).
    Failures in audit writing are logged and never interrupt the main flow.
    """
    try:
        base_dir = os.getenv("VECDB_TTL_AUDIT_DIR") or os.getenv("vecdb_ttl_audit_dir") or "ttl"
        day = datetime.utcnow().strftime("%Y%m%d")
        os.makedirs(base_dir, exist_ok=True)
        path = os.path.join(base_dir, f"{day}.log")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception:
        _logger.warning("ttl_audit_write_failed", exc_info=True)


__all__ = ["ttl_cleanup"]


