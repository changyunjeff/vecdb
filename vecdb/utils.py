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


def flatten_metadata(data: Dict[str, Any], *, sep: str = "_") -> Dict[str, Any]:
    """Flatten a nested metadata dict using a simple key-join rule.

    Parameters
    ----------
    data: Dict[str, Any]
        Potentially nested mapping to flatten. Only ``dict`` nodes are
        traversed; non-dict values (including lists) are treated as leaf
        values.
    sep: str
        Separator for joining parent and child keys. Defaults to underscore.

    Returns
    -------
    Dict[str, Any]
        Single-level mapping with joined keys, e.g.,
        {"author": {"name": "A"}} -> {"author_name": "A"}.

    Raises
    ------
    ValueError
        If ``data`` is not a dictionary.
    """
    if not isinstance(data, dict):
        raise ValueError("data must be a dict")

    def _walk(node: Dict[str, Any], prefix: Optional[str], out: Dict[str, Any]) -> None:
        for k, v in node.items():
            if not isinstance(k, str) or not k:
                # skip non-string or empty keys to avoid ambiguous outputs
                continue
            key = f"{prefix}{sep}{k}" if prefix else k
            if isinstance(v, dict):
                _walk(v, key, out)
            else:
                out[key] = v

    flattened: Dict[str, Any] = {}
    _walk(data, None, flattened)
    return flattened


def map_filter_dsl(provider: str, dsl: Dict[str, Any]) -> Dict[str, Any]:
    """Map unified metadata filter DSL to provider-specific structures.

    Minimal supported mapping set:
      - Pinecone: and/or + {eq, ne, gt, gte, lt, lte, in, between, exists}
      - Chroma/Weaviate: pass-through (future iterations will implement)

    Parameters
    ----------
    provider: str
        Target provider name, one of {"chroma", "pinecone", "weaviate"}.
    dsl: Dict[str, Any]
        Unified filter DSL object.

    Returns
    -------
    Dict[str, Any]
        Provider-specific filter structure.

    Raises
    ------
    ValueError
        If ``provider`` is not recognized or ``dsl`` is not a mapping.
    """
    prov = str(provider).strip().lower()
    if prov not in {"chroma", "pinecone", "weaviate"}:
        raise ValueError("unknown provider for filter mapping")
    if not isinstance(dsl, dict):
        raise ValueError("dsl must be a dict")

    if prov == "pinecone":
        return _map_filter_to_pinecone(dsl)
    if prov == "chroma":
        return _map_filter_to_chroma(dsl)
    if prov == "weaviate":
        return _map_filter_to_weaviate(dsl)

    # Default: pass-through for providers without mapping yet
    return dsl


def _map_filter_to_pinecone(dsl: Dict[str, Any]) -> Dict[str, Any]:
    """Translate unified DSL to Pinecone filter JSON.

    Supported leaf ops: eq, ne, gt, gte, lt, lte, in, between, exists
    Supported logical ops: and, or

    Notes
    -----
    - This mapper is best-effort; unknown ops return an empty filter which
      Pinecone will treat as no-op if combined.
    - "between" expects a two-element list/tuple; it maps to $gte/$lte.
    - "in" expects an iterable of values.
    """

    def leaf(field: str, op: str, value: Any) -> Dict[str, Any]:
        op_lc = op.lower()
        if op_lc == "eq":
            return {field: {"$eq": value}}
        if op_lc == "ne":
            return {field: {"$ne": value}}
        if op_lc == "gt":
            return {field: {"$gt": value}}
        if op_lc == "gte":
            return {field: {"$gte": value}}
        if op_lc == "lt":
            return {field: {"$lt": value}}
        if op_lc == "lte":
            return {field: {"$lte": value}}
        if op_lc == "in":
            try:
                return {field: {"$in": list(value)}}
            except Exception:
                return {}
        if op_lc == "between":
            try:
                lo, hi = (list(value) if not isinstance(value, (list, tuple)) else value)[:2]
                return {field: {"$gte": lo, "$lte": hi}}
            except Exception:
                return {}
        if op_lc == "exists":
            flag = True if value is None else bool(value)
            return {field: {"$exists": flag}}
        # unsupported (e.g., prefix/contains) → no-op; to be handled upstream if needed
        return {}

    def walk(node: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(node, dict):
            return {}
        if "op" in node and "filters" in node and isinstance(node["filters"], list):
            op = str(node["op"]).lower()
            mapped = [walk(ch) for ch in node["filters"]]
            # prune empty children
            mapped = [m for m in mapped if m]
            if not mapped:
                return {}
            if op == "and":
                return {"$and": mapped}
            if op == "or":
                return {"$or": mapped}
            return {}
        # leaf condition
        field = node.get("field")
        op = node.get("op")
        value = node.get("value")
        if isinstance(field, str) and isinstance(op, str):
            return leaf(field, op, value)
        return {}

    out = walk(dsl)
    return out if out else {}


def _map_filter_to_chroma(dsl: Dict[str, Any]) -> Dict[str, Any]:
    """Translate unified DSL to Chroma where filter.

    Supported leaf ops: eq, ne, gt, gte, lt, lte, in
    Supported logical ops: and, or

    Notes
    -----
    - Unknown ops (e.g., between/exists/prefix/contains) produce no-op {} here;
      they should be handled upstream if needed.
    """

    def leaf(field: str, op: str, value: Any) -> Dict[str, Any]:
        op_lc = op.lower()
        if op_lc == "eq":
            return {field: {"$eq": value}}
        if op_lc == "ne":
            return {field: {"$ne": value}}
        if op_lc == "gt":
            return {field: {"$gt": value}}
        if op_lc == "gte":
            return {field: {"$gte": value}}
        if op_lc == "lt":
            return {field: {"$lt": value}}
        if op_lc == "lte":
            return {field: {"$lte": value}}
        if op_lc == "in":
            try:
                return {field: {"$in": list(value)}}
            except Exception:
                return {}
        return {}

    def walk(node: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(node, dict):
            return {}
        if "op" in node and "filters" in node and isinstance(node["filters"], list):
            op = str(node["op"]).lower()
            mapped = [walk(ch) for ch in node["filters"]]
            mapped = [m for m in mapped if m]
            if not mapped:
                return {}
            if op == "and":
                return {"$and": mapped}
            if op == "or":
                return {"$or": mapped}
            return {}
        field = node.get("field")
        op = node.get("op")
        value = node.get("value")
        if isinstance(field, str) and isinstance(op, str):
            return leaf(field, op, value)
        return {}

    out = walk(dsl)
    return out if out else {}


def _map_filter_to_weaviate(dsl: Dict[str, Any]) -> Dict[str, Any]:
    """Translate unified DSL to Weaviate GraphQL `where` filter.

    Supported leaf ops: eq, ne, gt, gte, lt, lte, in, between, like, prefix
    Supported logical ops: and, or

    Notes
    -----
    - "in" 将被展开为同一字段下多个 Equal 的 Or 组合。
    - 未支持的操作将返回空对象 `{}`，由上游决定是否进行本地回退。
    """

    def _value_key(v: Any) -> str:
        if isinstance(v, bool):
            return "valueBoolean"
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return "valueNumber"
        # 其他按字符串处理（含日期字符串等）
        return "valueString"

    def leaf(field: str, op: str, value: Any) -> Dict[str, Any]:
        op_lc = op.lower()

        def make_node(operator: str, v: Any) -> Dict[str, Any]:
            key = _value_key(v)
            return {"path": [field], "operator": operator, key: v}

        if op_lc == "eq":
            return make_node("Equal", value)
        if op_lc == "ne":
            return make_node("NotEqual", value)
        if op_lc == "gt":
            return make_node("GreaterThan", value)
        if op_lc == "gte":
            return make_node("GreaterThanEqual", value)
        if op_lc == "lt":
            return make_node("LessThan", value)
        if op_lc == "lte":
            return make_node("LessThanEqual", value)
        if op_lc == "in":
            try:
                values = list(value)
            except Exception:
                return {}
            operands = [make_node("Equal", v) for v in values]
            if not operands:
                return {}
            return {"operator": "Or", "operands": operands}
        if op_lc == "between":
            try:
                seq = value if isinstance(value, (list, tuple)) else list(value)  # type: ignore[list-item]
                lo, hi = list(seq)[:2]
            except Exception:
                return {}
            return {
                "operator": "And",
                "operands": [
                    make_node("GreaterThanEqual", lo),
                    make_node("LessThanEqual", hi),
                ],
            }
        if op_lc == "like":
            # Weaviate GraphQL uses "Like" with valueText
            if not isinstance(value, str):
                return {}
            return {"path": [field], "operator": "Like", "valueText": value}
        if op_lc == "prefix":
            # Map prefix to Like with trailing wildcard
            if not isinstance(value, str):
                return {}
            return {"path": [field], "operator": "Like", "valueText": f"{value}*"}
        return {}

    def walk(node: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(node, dict):
            return {}
        if "op" in node and "filters" in node and isinstance(node["filters"], list):
            op = str(node["op"]).lower()
            mapped = [walk(ch) for ch in node["filters"]]
            mapped = [m for m in mapped if m]
            if not mapped:
                return {}
            if op == "and":
                return {"operator": "And", "operands": mapped}
            if op == "or":
                return {"operator": "Or", "operands": mapped}
            return {}
        field = node.get("field")
        op = node.get("op")
        value = node.get("value")
        if isinstance(field, str) and isinstance(op, str):
            return leaf(field, op, value)
        return {}

    out = walk(dsl)
    return out if out else {}


__all__ = [
    "JsonLogFormatter",
    "get_logger",
    "flatten_metadata",
    "map_filter_dsl",
]


