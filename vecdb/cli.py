from __future__ import annotations

import argparse
import os
from typing import Any

from . import create_client, load_config_from_file, SearchQuery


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


def main(argv: Any = None) -> int:
    parser = argparse.ArgumentParser(prog="vecdb", description="Unified vector DB CLI")
    parser.add_argument("--config", default=_default_config_path(), help="Path to config.yaml/json")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize and create/open index")
    p_init.set_defaults(func=cmd_init)

    p_search = sub.add_parser("search", help="Search with text or vector")
    p_search.add_argument("--query", help="Query text", default=None)
    p_search.add_argument("--vector", help="Comma-separated vector", default=None)
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.set_defaults(func=cmd_search)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())


