from __future__ import annotations

import json
import os
from datetime import datetime
from time import time
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

from .factory import create_client
from .interfaces import VectorRecord


def _resolve_backup_dir() -> str:
    """Resolve backup output directory.

    Priority: ENV `VECDB_BACKUP_DIR` (case-insensitive) > default `backup/`.
    The directory will be created if it does not exist.
    """
    env = os.getenv("VECDB_BACKUP_DIR") or os.getenv("vecdb_backup_dir")
    path = env if env else "backup"
    return path


def write_failed_batch(record_ids: Iterable[str], reason: Optional[str] = None) -> None:
    """Append failed record ids to a daily NDJSON backup file.

    Parameters
    ----------
    record_ids: Iterable[str]
        Iterable of record ids to persist. Each id must be a non-empty string.
    reason: Optional[str]
        Optional error summary to include for each record (e.g., dimension mismatch).

    Raises
    ------
    ValueError
        If any id is not a non-empty string.

    Notes
    -----
    - File naming: `failed_upsert_YYYYMMDD.ndjson` under the resolved backup dir.
    - Each line is a JSON object: {"id", "error", "ts"}, where `ts` is ms since epoch.
    - This function is best-effort and does not raise on I/O errors to avoid
      impacting the caller's control flow in failure paths.
    """
    ids = list(record_ids)
    if not ids:
        return None
    if not all(isinstance(i, str) and i for i in ids):
        raise ValueError("each record id must be a non-empty string")

    directory = _resolve_backup_dir()
    try:
        os.makedirs(directory, exist_ok=True)
    except Exception:
        # Best-effort: if directory cannot be created, abandon silently
        return None

    date_str = datetime.utcnow().strftime("%Y%m%d")
    file_path = os.path.join(directory, f"failed_upsert_{date_str}.ndjson")
    now_ms = int(time() * 1000)
    try:
        with open(file_path, "a", encoding="utf-8") as f:
            for rid in ids:
                obj = {"id": rid, "ts": now_ms}
                if isinstance(reason, str) and reason:
                    obj["error"] = reason
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception:
        # Best-effort: swallow I/O errors per spec (library should not crash on backup failure)
        return None


def write_failed_items(items: Iterable[Mapping[str, Any]], reason: Optional[str] = None) -> None:
    """Append failed record items (full payload) to a daily NDJSON backup file.

    This function is complementary to ``write_failed_batch``. It persists a richer
    payload for each failed record so that a future replay can reconstruct and
    perform a real upsert (方案A：备份中包含完整重放所需字段）。

    Parameters
    ----------
    items: Iterable[Mapping[str, Any]]
        Iterable of item mappings. Each item must contain at least a non-empty ``id``.
        Optional fields such as ``text``, ``vector`` (list of floats), ``metadata``
        (dict), ``version`` and ``timestamp_ms`` are passed through as-is.
    reason: Optional[str]
        Optional error summary to include for each item.

    Notes
    -----
    - File naming: `failed_upsert_YYYYMMDD.ndjson` (same as ID-only backup).
    - Each line contains a flat JSON object including core fields:
      {id, text?, vector?, metadata?, version?, timestamp_ms?, ts, error?}
    - Best-effort semantics: I/O errors are swallowed to avoid cascading failures.
    """
    rows: list[dict[str, Any]] = []
    now_ms = int(time() * 1000)
    for raw in items:
        if not isinstance(raw, Mapping):
            continue
        rid = raw.get("id")
        if not isinstance(rid, str) or not rid:
            continue
        row: dict[str, Any] = {"id": rid, "ts": now_ms}
        # pass-through known optional fields if present
        for key in ("text", "vector", "metadata", "version", "timestamp_ms"):
            if key in raw:
                row[key] = raw[key]
        if isinstance(reason, str) and reason:
            row["error"] = reason
        rows.append(row)
    if not rows:
        return None

    directory = _resolve_backup_dir()
    try:
        os.makedirs(directory, exist_ok=True)
    except Exception:
        return None

    date_str = datetime.utcnow().strftime("%Y%m%d")
    file_path = os.path.join(directory, f"failed_upsert_{date_str}.ndjson")
    try:
        with open(file_path, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        return None


def replay_failed_batches(hints: Optional[Mapping[str, str]] = None) -> int:
    """Scan backup NDJSON and return the number of candidate items to replay.

    This minimal implementation performs no write-back to any provider. It only
    reads a backup NDJSON file, applies optional filters and de-duplication, and
    returns the count of items that would be replayed.

    Parameters
    ----------
    hints: Optional[Mapping[str, str]]
        Optional parameters to control scanning behavior. Supported keys:
        - "from" | "path" | "file": path to a specific NDJSON file. If omitted,
          defaults to the daily file under the resolved backup dir.
        - "since": epoch milliseconds; only include records with ts >= since.
        - "dedupe": boolean-like ("1","true","yes"); when truthy, unique by id.

    Returns
    -------
    int
        Number of candidate items after filtering (and optional de-duplication).

    Notes
    -----
    - File naming default: `failed_upsert_YYYYMMDD.ndjson` under the backup dir
      resolved by ENV `VECDB_BACKUP_DIR` (or default `backup/`).
    - Best-effort: malformed lines are skipped; missing file returns 0.
    """
    # Resolve target file path
    file_path: Optional[str] = None
    if hints:
        file_path = (
            hints.get("from")
            or hints.get("path")
            or hints.get("file")
        )

    if not file_path:
        directory = _resolve_backup_dir()
        date_str = datetime.utcnow().strftime("%Y%m%d")
        file_path = os.path.join(directory, f"failed_upsert_{date_str}.ndjson")

    # since filter
    since_ms: Optional[int] = None
    if hints and "since" in hints and hints["since"] is not None:
        try:
            since_ms = int(hints["since"])  # type: ignore[arg-type]
        except (ValueError, TypeError):
            since_ms = None

    # dedupe flag
    def _truthy(v: Optional[str]) -> bool:
        if v is None:
            return False
        s = str(v).strip().lower()
        return s in {"1", "true", "yes", "y", "on"}

    dedupe: bool = _truthy(hints.get("dedupe")) if hints else False

    if not os.path.exists(file_path) or not os.path.isfile(file_path):
        return 0

    count: int = 0
    seen_ids: set[str] = set()
    # Optional: compute minimal valid ts to decide how to treat invalid ts
    min_valid_ts: Optional[int] = None
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                ts_val = obj.get("ts")
                try:
                    ts_int = int(ts_val)
                except Exception:
                    continue
                if min_valid_ts is None or ts_int < min_valid_ts:
                    min_valid_ts = ts_int
    except Exception:
        # Best-effort: if pre-scan fails, proceed as if no valid ts were found
        min_valid_ts = None

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    # Skip malformed lines
                    continue

                rec_id = obj.get("id")
                if not isinstance(rec_id, str) or not rec_id:
                    continue
                ts_val = obj.get("ts")
                if since_ms is not None:
                    try:
                        ts_int = int(ts_val)
                        if ts_int < since_ms:
                            continue
                    except Exception:
                        # If since filter is effectively no-op (since <= min_valid_ts),
                        # include records with invalid ts; otherwise skip.
                        if min_valid_ts is None or since_ms > min_valid_ts:
                            continue

                if dedupe:
                    if rec_id in seen_ids:
                        continue
                    seen_ids.add(rec_id)
                count += 1
    except Exception:
        # Best-effort: return what we have (likely 0 if early failure)
        return count

    return count


def iter_failed_ids(hints: Optional[Mapping[str, str]] = None) -> Iterator[str]:
    """Iterate failed record ids from backup NDJSON with optional filters.

    Parameters
    ----------
    hints: Optional[Mapping[str, str]]
        Optional parameters to control scanning behavior. Supported keys:
        - "from" | "path" | "file": path to a specific NDJSON file. If omitted,
          defaults to the daily file under the resolved backup dir.
        - "since": epoch milliseconds; only include records with ts >= since.
        - "dedupe": boolean-like ("1","true","yes"); when truthy, unique by id.

    Yields
    ------
    str
        Each failed record id that matches filters and de-duplication rule.

    Notes
    -----
    - Best-effort scanning: malformed lines are skipped; missing file yields nothing.
    """
    # Resolve target file path
    file_path: Optional[str] = None
    if hints:
        file_path = (
            hints.get("from")
            or hints.get("path")
            or hints.get("file")
        )

    if not file_path:
        directory = _resolve_backup_dir()
        date_str = datetime.utcnow().strftime("%Y%m%d")
        file_path = os.path.join(directory, f"failed_upsert_{date_str}.ndjson")

    # since filter
    since_ms: Optional[int] = None
    if hints and "since" in hints and hints["since"] is not None:
        try:
            since_ms = int(hints["since"])  # type: ignore[arg-type]
        except (ValueError, TypeError):
            since_ms = None

    # dedupe flag
    def _truthy(v: Optional[str]) -> bool:
        if v is None:
            return False
        s = str(v).strip().lower()
        return s in {"1", "true", "yes", "y", "on"}

    dedupe: bool = _truthy(hints.get("dedupe")) if hints else False

    if not os.path.exists(file_path) or not os.path.isfile(file_path):
        return

    # Pre-scan for minimal valid ts (to decide behavior on invalid ts when since is set)
    min_valid_ts: Optional[int] = None
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                ts_val = obj.get("ts")
                try:
                    ts_int = int(ts_val)
                except Exception:
                    continue
                if min_valid_ts is None or ts_int < min_valid_ts:
                    min_valid_ts = ts_int
    except Exception:
        min_valid_ts = None

    seen_ids: set[str] = set()
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    # Skip malformed lines
                    continue

                rec_id = obj.get("id")
                if not isinstance(rec_id, str) or not rec_id:
                    continue
                ts_val = obj.get("ts")
                if since_ms is not None:
                    try:
                        ts_int = int(ts_val)
                        if ts_int < since_ms:
                            continue
                    except Exception:
                        # If since filter is effectively no-op (since <= min_valid_ts),
                        # include records with invalid ts; otherwise skip.
                        if min_valid_ts is None or since_ms > min_valid_ts:
                            continue

                if dedupe:
                    if rec_id in seen_ids:
                        continue
                    seen_ids.add(rec_id)
                yield rec_id
    except Exception:
        # Best-effort: stop iteration on I/O errors
        return


def iter_failed_items(hints: Optional[Mapping[str, str]] = None) -> Iterator[Mapping[str, Any]]:
    """Iterate failed record items (full payload) from backup NDJSON.

    The iteration respects the same filtering and de-duplication hints as
    :func:`iter_failed_ids`, but yields dictionaries that may include
    ``text``, ``vector``, ``metadata``, ``version`` and ``timestamp_ms``.

    Parameters
    ----------
    hints: Optional[Mapping[str, str]]
        Supported keys are identical to :func:`iter_failed_ids`:
        - "from" | "path" | "file": path to NDJSON
        - "since": epoch milliseconds lower bound
        - "dedupe": boolean-like; when truthy, unique by id

    Yields
    ------
    Mapping[str, Any]
        Each item containing at least ``id`` and optional payload fields.
    """
    # Reuse id iterator to handle filters and dedupe, but we must still parse rows
    file_path: Optional[str] = None
    if hints:
        file_path = (hints.get("from") or hints.get("path") or hints.get("file"))
    if not file_path:
        directory = _resolve_backup_dir()
        date_str = datetime.utcnow().strftime("%Y%m%d")
        file_path = os.path.join(directory, f"failed_upsert_{date_str}.ndjson")
    if not os.path.exists(file_path) or not os.path.isfile(file_path):
        return

    # Build set of ids to include when since filter is provided to avoid double parsing.
    since_only_hints = dict(hints or {})
    # Normalize dedupe handling by delegating to iter_failed_ids to preserve semantics.
    try:
        include_ids: Sequence[str] = list(iter_failed_ids(hints if hints else None))
    except Exception:
        include_ids = []
    include_set = set(include_ids)
    if not include_set:
        return

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            yielded: set[str] = set()
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                rid = obj.get("id")
                if not isinstance(rid, str) or not rid:
                    continue
                if rid not in include_set:
                    continue
                if rid in yielded and (hints and str(hints.get("dedupe", "")).lower() in {"1", "true", "yes", "y", "on"}):
                    continue
                item: dict[str, Any] = {"id": rid}
                for key in ("text", "vector", "metadata", "version", "timestamp_ms", "ts"):
                    if key in obj:
                        item[key] = obj[key]
                yielded.add(rid)
                yield item
    except Exception:
        return


def apply_replay(
    handler: Callable[[str], bool],
    hints: Optional[Mapping[str, str]] = None,
    limit: Optional[int] = None,
) -> Mapping[str, int]:
    """Apply a handler to failed record ids scanned from backup NDJSON.

    Parameters
    ----------
    handler: Callable[[str], bool]
        A callable that processes a failed record id. Should return True on success,
        False on failure. Exceptions are treated as failures.
    hints: Optional[Mapping[str, str]]
        Same as in `iter_failed_ids`.
    limit: Optional[int]
        Optional max number of items to process. None means no explicit limit.

    Returns
    -------
    Mapping[str, int]
        A summary dict: {"candidates", "processed", "succeeded", "failed", "skipped"}.

    Notes
    -----
    - This function does not modify the backup file. Rotation/cleanup is out of scope.
    - To ensure idempotency, callers should design `handler` to be safe on re-run.
    """
    candidates: int = 0
    processed: int = 0
    succeeded: int = 0
    failed: int = 0

    # Count candidates first (under same hints) for consistent reporting
    try:
        candidates = replay_failed_batches(hints if hints else None)
    except Exception:
        # Best-effort: if counting fails, proceed with processing and compute from iteration
        candidates = 0

    for idx, rec_id in enumerate(iter_failed_ids(hints if hints else None)):
        # Respect limit if provided
        if limit is not None and processed >= int(limit):
            break
        try:
            ok = bool(handler(rec_id))
        except Exception:
            ok = False
        processed += 1
        if ok:
            succeeded += 1
        else:
            failed += 1
    # If candidates was 0 due to counting failure, set to processed as a fallback
    if candidates == 0 and processed > 0:
        candidates = processed

    skipped = max(candidates - processed, 0)
    return {
        "candidates": int(candidates),
        "processed": int(processed),
        "succeeded": int(succeeded),
        "failed": int(failed),
        "skipped": int(skipped),
    }


def apply_replay_items(
    handler: Callable[[Mapping[str, Any]], bool],
    hints: Optional[Mapping[str, str]] = None,
    limit: Optional[int] = None,
) -> Mapping[str, int]:
    """Apply a handler to failed record items scanned from backup NDJSON.

    Parameters
    ----------
    handler: Callable[[Mapping[str, Any]], bool]
        A callable that processes a failed record item. Returns True on success,
        False on failure. Exceptions are treated as failures.
    hints: Optional[Mapping[str, str]]
        Same filtering and dedupe semantics as :func:`iter_failed_items`.
    limit: Optional[int]
        Optional max number of items to process.

    Returns
    -------
    Mapping[str, int]
        Summary dict identical to :func:`apply_replay`.
    """
    candidates: int = 0
    processed: int = 0
    succeeded: int = 0
    failed: int = 0

    try:
        candidates = len(list(iter_failed_ids(hints if hints else None)))
    except Exception:
        candidates = 0

    for _idx, item in enumerate(iter_failed_items(hints if hints else None)):
        if limit is not None and processed >= int(limit):
            break
        try:
            ok = bool(handler(item))
        except Exception:
            ok = False
        processed += 1
        if ok:
            succeeded += 1
        else:
            failed += 1

    if candidates == 0 and processed > 0:
        candidates = processed
    skipped = max(candidates - processed, 0)
    return {
        "candidates": int(candidates),
        "processed": int(processed),
        "succeeded": int(succeeded),
        "failed": int(failed),
        "skipped": int(skipped),
    }


__all__ = [
    "write_failed_batch",
    "write_failed_items",
    "replay_failed_batches",
    "iter_failed_ids",
    "iter_failed_items",
    "apply_replay",
    "apply_replay_items",
    "real_replay_upsert",
]


def real_replay_upsert(
    config: Any,
    hints: Optional[Mapping[str, str]] = None,
    limit: Optional[int] = None,
) -> Mapping[str, int]:
    """Perform a real replay by upserting failed items using a provider client.

    Parameters
    ----------
    config: Any
        Provider configuration accepted by the factory (``VectorDBConfig`` or ``dict``).
    hints: Optional[Mapping[str, str]]
        Same scanning filters as :func:`iter_failed_items` (from/path/file, since, dedupe).
    limit: Optional[int]
        Optional max number of items to apply.

    Returns
    -------
    Mapping[str, int]
        Summary identical to :func:`apply_replay_items`:
        {"candidates","processed","succeeded","failed","skipped"}.

    Notes
    -----
    - Minimal implementation uses single-item upsert calls to ensure per-item
      accounting and avoid batch-partial failures. Upstream can evolve to
      batch-aware replay after size/batch policy is stabilized.
    - Timestamp field preference: use ``timestamp_ms`` if present, else ``ts``.
    """
    candidates: int = 0
    processed: int = 0
    succeeded: int = 0
    failed: int = 0

    try:
        candidates = len(list(iter_failed_ids(hints if hints else None)))
    except Exception:
        candidates = 0

    client = create_client(config)
    try:
        client.initialize()
        client.create_or_open_index()
    except Exception:
        # Proceed with best-effort; individual upserts will surface errors
        pass

    try:
        for item in iter_failed_items(hints if hints else None):
            if limit is not None and processed >= int(limit):
                break
            # Map item to VectorRecord
            ts_val = item.get("timestamp_ms")
            if ts_val is None and "ts" in item:
                ts_val = item.get("ts")
            ok: bool
            try:
                record = VectorRecord(
                    id=str(item.get("id")),
                    text=item.get("text"),
                    vector=item.get("vector"),
                    metadata=item.get("metadata"),
                    version=item.get("version"),
                    timestamp_ms=int(ts_val) if isinstance(ts_val, (int, float, str)) and str(ts_val).isdigit() else None,
                )
                _ = client.upsert([record])
                ok = True
            except Exception:
                ok = False
            processed += 1
            if ok:
                succeeded += 1
            else:
                failed += 1
    finally:
        try:
            client.close()
        except Exception:
            pass

    if candidates == 0 and processed > 0:
        candidates = processed
    skipped = max(candidates - processed, 0)
    return {
        "candidates": int(candidates),
        "processed": int(processed),
        "succeeded": int(succeeded),
        "failed": int(failed),
        "skipped": int(skipped),
    }

