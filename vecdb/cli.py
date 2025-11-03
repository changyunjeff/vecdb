from __future__ import annotations

import argparse
import json
import os
from typing import Any, List

from . import load_config_from_file, __version__
from .utils import get_logger
logger = get_logger(__name__)


def _default_config_path() -> str:
    env = os.getenv("VECDB_CONFIG")
    if env:
        return env
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "config.yaml")


def cmd_init(args: argparse.Namespace) -> int:
    _ = load_config_from_file(args.config)
    logger.info("cli_init", extra={"event": "cli_init"})
    print(json.dumps({"code": 0, "message": "未实现", "data": {"op": "init"}}, ensure_ascii=False))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    _ = load_config_from_file(args.config)
    logger.info(
        "cli_search",
        extra={
            "event": "cli_search",
            "query": args.query,
            "top_k": args.top_k,
        },
    )
    payload = {
        "code": 0,
        "message": "未实现",
        "data": {
            "op": "search",
            "query": args.query,
            "vector": args.vector,
            "top_k": args.top_k,
        },
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    _ = load_config_from_file(args.config)
    logger.info(
        "cli_delete",
        extra={
            "event": "cli_delete",
            "ids": args.ids,
            "has_filter": args.filter is not None,
        },
    )
    payload = {
        "code": 0,
        "message": "未实现",
        "data": {
            "op": "delete",
            "ids": args.ids,
            "filter": args.filter,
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
    p_search.add_argument("--vector", help="Comma-separated vector", default=None)
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.set_defaults(func=cmd_search)

    p_delete = sub.add_parser("delete", help="Delete by ids or metadata filter")
    g = p_delete.add_mutually_exclusive_group(required=True)
    g.add_argument("--ids", help="Comma-separated ids to delete", default=None)
    g.add_argument("--filter", help="JSON object as metadata filter", default=None)
    p_delete.set_defaults(func=cmd_delete)

    p_openapi = sub.add_parser("openapi", help="Export service OpenAPI schema to a file or stdout")
    p_openapi.add_argument("--out", default="openapi.json", help="Output file path or '-' for stdout")
    p_openapi.add_argument("--indent", type=int, default=2, help="JSON indent (set empty for compact)")
    p_openapi.set_defaults(func=cmd_openapi)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())


