from __future__ import annotations

import argparse
import json
import os
from typing import Any, List

from . import create_client, load_config_from_file, SearchQuery, __version__


def _default_config_path() -> str:
    env = os.getenv("VECDB_CONFIG")
    if env:
        return env
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "config.yaml")


def cmd_init(args: argparse.Namespace) -> int:
    cfg = load_config_from_file(args.config)
    client = create_client(cfg)
    client.initialize()
    client.create_or_open_index()
    print("initialized")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    if not args.query and not args.vector:
        print("either --query or --vector is required")
        return 2
    cfg = load_config_from_file(args.config)
    client = create_client(cfg)
    client.initialize()
    client.create_or_open_index()
    query_vec = None
    if args.vector:
        try:
            # comma-separated floats
            query_vec = [float(x) for x in args.vector.split(",") if x.strip()]
        except Exception:
            print("--vector must be comma-separated floats")
            return 2
    hits = client.search(
        SearchQuery(
            query_text=args.query,
            query_vector=query_vec,
            top_k=args.top_k,
        )
    )
    for h in hits:
        print(h.id, f"{h.similarity_score:.4f}")
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    cfg = load_config_from_file(args.config)
    client = create_client(cfg)
    client.initialize()
    client.create_or_open_index()

    if args.ids is not None:
        ids_list: List[str] = [x.strip() for x in str(args.ids).split(",") if x.strip()]
        if not ids_list:
            print("--ids must contain at least one id")
            return 2
        deleted = client.delete(ids_list)
    else:
        try:
            filt_obj = json.loads(args.filter)
        except json.JSONDecodeError:
            print("--filter must be valid JSON, e.g. '{\"source\": \"docs\"}'")
            return 2
        if not isinstance(filt_obj, dict):
            print("--filter JSON must be an object mapping")
            return 2
        deleted = client.delete_by_filter(filt_obj)

    print(f"deleted {deleted}")
    return 0


def cmd_openapi(args: argparse.Namespace) -> int:
    # 延迟导入以避免服务依赖在纯 CLI 场景下的加载副作用
    try:
        from service.http_app import app  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print(f"failed to import service.http_app: {exc}")
        return 2
    schema = app.openapi()
    text = json.dumps(schema, indent=args.indent if args.indent is not None else None, ensure_ascii=False)
    if args.out == "-":
        print(text)
        return 0
    try:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"openapi schema written to {args.out}")
        return 0
    except OSError as exc:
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


