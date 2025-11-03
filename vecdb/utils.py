from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional


_LOGGING_KNOWN_ATTRS = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
}


class JsonLogFormatter(logging.Formatter):
    """Structured JSON log formatter.

    This formatter renders log records as single-line JSON with a consistent
    schema. Any additional fields passed via LoggerAdapter/extra are included
    under the top-level.

    Output fields:
      - ts: ISO-8601 UTC timestamp
      - level: lowercase log level (info/debug/warn/error)
      - logger: logger name
      - message: original message string
      - ...: any extra key/values added to the record
    """

    def format(self, record: logging.LogRecord) -> str:  # noqa: D401
        payload: Dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": str(record.levelname).lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Attach extras (non-standard attributes)
        for key, value in record.__dict__.items():
            if key.startswith("_") or key in _LOGGING_KNOWN_ATTRS:
                continue
            payload[key] = _safe_json_value(value)

        # Attach exception info if present
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)

        try:
            return json.dumps(payload, ensure_ascii=False)
        except TypeError:
            # Fallback: best-effort serialization
            return json.dumps(_stringify_payload(payload), ensure_ascii=False)


def _safe_json_value(value: Any) -> Any:
    """Return a JSON-serializable value; fallback to string for unsupported types."""
    try:
        json.dumps(value)
        return value
    except Exception:  # noqa: BLE001 - limited scope; converted to string
        return str(value)


def _stringify_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    return {k: _safe_json_value(v) for k, v in data.items()}


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """Return a configured logger with JSON formatting.

    Parameters
    ----------
    name: str
        Logger name, typically ``__name__``.
    level: Optional[str]
        Log level name (e.g., "INFO"). If omitted, derived from ``VECDB_LOG_LEVEL``
        environment variable, defaulting to ``INFO``.

    Notes
    -----
    - Uses a global one-time setup: if no handlers exist on the root logger,
      a StreamHandler to stdout is configured.
    - Formatting is JSON by default. Set ``VECDB_LOG_FORMAT=text`` to use a
      human-readable text formatter.
    """

    logger = logging.getLogger(name)

    # One-time basic configuration for root logger
    root = logging.getLogger()
    if not root.handlers:
        # Determine level
        level_name = (level or os.getenv("VECDB_LOG_LEVEL") or "INFO").upper()
        try:
            root.setLevel(getattr(logging, level_name))
        except AttributeError:
            root.setLevel(logging.INFO)

        handler = logging.StreamHandler()
        fmt = (os.getenv("VECDB_LOG_FORMAT") or "json").lower()
        if fmt == "text":
            handler.setFormatter(
                logging.Formatter(
                    fmt=(
                        "%(asctime)s %(levelname)s %(name)s: %(message)s"
                    ),
                    datefmt="%Y-%m-%dT%H:%M:%S%z",
                )
            )
        else:
            handler.setFormatter(JsonLogFormatter())
        root.addHandler(handler)

    return logger


__all__ = [
    "JsonLogFormatter",
    "get_logger",
]


