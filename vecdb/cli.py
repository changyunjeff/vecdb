from __future__ import annotations

import argparse
import json
import os
from typing import Any, List

from . import load_config_from_file, __version__
from .utils import get_logger
from .factory import _resolve_candidate_k, _resolve_alpha_beta_gamma
logger = get_logger(__name__)


def _default_config_path() -> str:
    env = os.getenv("VECDB_CONFIG")
    if env:
        return env
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "config.yaml")


def cmd_init(args: argparse.Namespace) -> int:
    cfg = load_config_from_file(args.config)
    logger.info("cli_init", extra={"event": "cli_init"})
    payload = {
        "code": 0,
        "message": "未实现",
        "data": {
            "op": "init",
            "provider": cfg.provider,
            "index_name": cfg.index_name,
            "dimension": cfg.dimension,
            "metric": cfg.metric,
        },
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    cfg = load_config_from_file(args.config)
    logger.info(
        "cli_search",
        extra={
            "event": "cli_search",
            "query": args.query,
            "top_k": args.top_k,
        },
    )
    # Determine candidate_k priority: CLI flag → ENV/配置 → 默认=max(5*top_k,200)
    candidate_k: int
    if getattr(args, "candidate_k", None) is not None:
        candidate_k = int(args.candidate_k)
    else:
        default_val = max(5 * int(args.top_k), 200)
        try:
            candidate_k = _resolve_candidate_k(cfg, default=default_val)
        except Exception:
            candidate_k = default_val

    # Enforce invariant candidate_k >= top_k
    if candidate_k < int(args.top_k):
        candidate_k = int(args.top_k)
    # Parse --vector if provided: comma-separated floats
    vector_list: List[float] | None = None
    if args.vector is not None:
        try:
            parts = [p for p in str(args.vector).split(",") if p != ""]
            vector_list = [float(p.strip()) for p in parts]
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "cli_search_vector_parse_error",
                extra={"event": "cli_search", "error": str(exc)},
            )
            print(f"invalid --vector list: {exc}")
            return 2

    # Parse --filter if provided: JSON object
    filter_obj: Any | None = None
    if getattr(args, "filter", None) is not None:
        try:
            filter_obj = json.loads(str(args.filter))
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "cli_search_filter_parse_error",
                extra={"event": "cli_search", "error": str(exc)},
            )
            print(f"invalid --filter JSON: {exc}")
            return 2

    # Parse --params if provided: JSON object
    params_obj: Any | None = None
    if getattr(args, "params", None) is not None:
        try:
            params_obj = json.loads(str(args.params))
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "cli_search_params_parse_error",
                extra={"event": "cli_search", "error": str(exc)},
            )
            print(f"invalid --params JSON: {exc}")
            return 2

    # Resolve alpha/beta/gamma with priority: --params → ENV/配置 → 默认
    def _try_float(obj: Any, key: str) -> float | None:
        if isinstance(obj, dict) and key in obj:
            try:
                return float(obj[key])
            except Exception:  # noqa: BLE001
                return None
        return None

    a_req = _try_float(params_obj, "alpha") if params_obj is not None else None
    b_req = _try_float(params_obj, "beta") if params_obj is not None else None
    g_req = _try_float(params_obj, "gamma") if params_obj is not None else None

    try:
        a_def, b_def, g_def = _resolve_alpha_beta_gamma(cfg, defaults=(0.7, 0.3, 0.0))
    except Exception:
        a_def, b_def, g_def = (0.7, 0.3, 0.0)

    alpha = a_req if a_req is not None else a_def
    beta = b_req if b_req is not None else b_def
    gamma = g_req if g_req is not None else g_def

    payload = {
        "code": 0,
        "message": "未实现",
        "data": {
            "op": "search",
            "query": args.query,
            "keyword": getattr(args, "keyword", None),
            "vector": vector_list,
            "filter": filter_obj,
            "params": params_obj,
            "top_k": args.top_k,
            "candidate_k": candidate_k,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
        },
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    _ = load_config_from_file(args.config)
    # Parse inputs minimally: ids as list, filter as JSON object
    ids_list: List[str] | None = None
    filter_obj: Any | None = None
    if args.ids is not None:
        ids_list = [s for s in str(args.ids).split(",") if s]
    if args.filter is not None:
        try:
            filter_obj = json.loads(str(args.filter))
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "cli_delete_filter_parse_error",
                extra={"event": "cli_delete", "error": str(exc)},
            )
            print(f"invalid --filter JSON: {exc}")
            return 2
    logger.info(
        "cli_delete",
        extra={
            "event": "cli_delete",
            "ids_count": len(ids_list) if ids_list is not None else 0,
            "has_filter": filter_obj is not None,
        },
    )
    payload = {
        "code": 0,
        "message": "未实现",
        "data": {
            "op": "delete",
            "ids": ids_list,
            "filter": filter_obj,
        },
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def cmd_upsert(args: argparse.Namespace) -> int:
    _ = load_config_from_file(args.config)
    items_obj: Any
    try:
        items_obj = json.loads(str(args.items))
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "cli_upsert_items_parse_error",
            extra={"event": "cli_upsert", "error": str(exc)},
        )
        print(f"invalid --items JSON: {exc}")
        return 2
    logger.info(
        "cli_upsert",
        extra={
            "event": "cli_upsert",
            "items_count": len(items_obj) if isinstance(items_obj, list) else 1,
        },
    )
    payload = {
        "code": 0,
        "message": "未实现",
        "data": {
            "op": "upsert",
            "items": items_obj,
        },
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0

def cmd_openapi(args: argparse.Namespace) -> int:
    # 延迟导入以避免服务依赖在纯 CLI 场景下的加载副作用
    try:
        from service.http_app import app  # type: ignore
    except Exception as exc:  # noqa: BLE001
        logger.error("cli_openapi_import_error", extra={"event": "cli_openapi", "error": str(exc)})
        print(f"failed to import service.http_app: {exc}")
        return 2
    schema = app.openapi()
    text = json.dumps(schema, indent=args.indent if args.indent is not None else None, ensure_ascii=False)
    if args.out == "-":
        logger.info("cli_openapi_stdout", extra={"event": "cli_openapi", "out": "-"})
        print(text)
        return 0
    try:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        logger.info("cli_openapi_written", extra={"event": "cli_openapi", "out": args.out})
        print(f"openapi schema written to {args.out}")
        return 0
    except OSError as exc:
        logger.error(
            "cli_openapi_write_error",
            extra={"event": "cli_openapi", "out": args.out, "error": str(exc)},
        )
        print(f"failed to write {args.out}: {exc}")
        return 2


def main(argv: Any = None) -> int:
    parser = argparse.ArgumentParser(prog="vecdb", description="Unified vector DB CLI")
    parser.add_argument("--config", default=_default_config_path(), help="Path to config.yaml/json")
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize and create/open index")
    p_init.set_defaults(func=cmd_init)

    p_search = sub.add_parser("search", help="Search with text or vector")
    p_search.add_argument("--query", help="Query text", default=None)
    p_search.add_argument("--keyword", help="Keyword filter (string)", default=None)
    p_search.add_argument("--vector", help="Comma-separated vector", default=None)
    p_search.add_argument("--filter", help="JSON object as metadata filter", default=None)
    p_search.add_argument("--params", help="JSON object as search params", default=None)
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--candidate-k", type=int, default=None, help="Candidate set size (>= top_k)")
    p_search.set_defaults(func=cmd_search)

    p_delete = sub.add_parser("delete", help="Delete by ids or metadata filter")
    g = p_delete.add_mutually_exclusive_group(required=True)
    g.add_argument("--ids", help="Comma-separated ids to delete", default=None)
    g.add_argument("--filter", help="JSON object as metadata filter", default=None)
    p_delete.set_defaults(func=cmd_delete)

    p_upsert = sub.add_parser("upsert", help="Upsert items (JSON)")
    p_upsert.add_argument("--items", required=True, help="JSON array of items")
    p_upsert.set_defaults(func=cmd_upsert)

    p_openapi = sub.add_parser("openapi", help="Export service OpenAPI schema to a file or stdout")
    p_openapi.add_argument("--out", default="openapi.json", help="Output file path or '-' for stdout")
    p_openapi.add_argument("--indent", type=int, default=2, help="JSON indent (set empty for compact)")
    p_openapi.set_defaults(func=cmd_openapi)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())


