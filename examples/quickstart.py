from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional

from vecdb import (
    load_config_from_file,
    create_client,
    VectorDBClient,
    SearchQuery,
    VectorRecord,
    VectorDBError,
    ConfigError,
)
from vecdb.config import VectorDBConfig
from vecdb.embeddings.provider import create_text_embedder


def _config_path() -> str:
    """Resolve example config path with ENV override."""
    env = os.getenv("VECDB_CONFIG")
    if env:
        return env
    return os.path.join(os.path.dirname(__file__), "config.yaml")


def _print_title(title: str) -> None:
    print(f"\n=== {title} ===")


def _best_effort(client: VectorDBClient, fn_name: str, call):
    """Run an operation and swallow provider 'NotImplemented/VectorDBError'."""
    try:
        return call()
    except (VectorDBError, NotImplementedError, ValueError) as exc:  # noqa: PERF203
        print(f"[{fn_name}] 跳过（{exc.__class__.__name__}: {exc})")
        return None


def _long_text_path() -> str:
    """Resolve the bundled long text path inside examples/."""
    return os.path.join(os.path.dirname(__file__), "long_text.txt")


def demo_initialize_and_index(client: VectorDBClient) -> None:
    _print_title("初始化与索引管理")
    _best_effort(client, "initialize", lambda: client.initialize())
    _best_effort(client, "create_or_open_index", lambda: client.create_or_open_index())


def demo_upsert_texts(client: VectorDBClient) -> None:
    _print_title("写入：纯文本（内部或上游生成向量）")
    now = int(time.time() * 1000)
    ids = ["id1", "id2", "id3"]
    texts = [
        "Jay Chou's concert is going to hold! don't miss it!",
        "Sam announced that GPT-5 is the most powerful language model in the world.",
        "German's workers is unsatisfied with the salary.",
    ]
    metadata: List[Dict[str, Any]] = [
        {"lang": "zh", "tag": "quickstart", "expire_at_ts": now + 60_000},
        {"lang": "zh", "tag": "quickstart", "expire_at_ts": now - 1_000},  # 过期示例
        {"lang": "zh", "tag": "quickstart"},
    ]
    res = _best_effort(
        client,
        "upsert_texts",
        lambda: client.upsert_texts(ids=ids, texts=texts, metadata=metadata),
    )
    if res is not None:
        print(f"upsert_texts → inserted={res.inserted} updated={res.updated} failed={res.failed}")


def demo_upsert_long_text(client: VectorDBClient, cfg: VectorDBConfig) -> None:
    """Read examples/long_text.txt and upsert with chunking enabled, printing diagnostics."""
    _print_title("长文本写入（验证分块插入）")
    path = _long_text_path()
    if not os.path.isfile(path):
        print(f"[long_text] 未找到文件：{path}")
        return
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    # 粗略 token 估计（仅用于展示），真实分块由库内部依据 cfg.chunking 决定
    est_tokens = len(text.split())
    ch = getattr(cfg, "chunking", None)
    enabled = bool(getattr(ch, "enabled", False)) if ch is not None else False
    csize = getattr(ch, "chunk_size_tokens", None) if ch is not None else None
    cover = getattr(ch, "overlap_tokens", None) if ch is not None else None
    tokenizer = getattr(ch, "tokenizer", None) if ch is not None else None
    print(f"[long_text] path={os.path.basename(path)} chars={len(text)} est_tokens={est_tokens}")
    print(f"[long_text] chunking.enabled={enabled} size={csize} overlap={cover} tokenizer={tokenizer}")

    rid = "doc-long-1"
    meta = {"lang": "en", "tag": "long"}
    res = _best_effort(
        client,
        "upsert_texts(long)",
        lambda: client.upsert_texts(ids=[rid], texts=[text], metadata=[meta]),
    )
    if res is not None:
        print(f"[long_text] upsert_texts → inserted_chunks={res.inserted}")
        print("[long_text] 说明：子块 id 形如 'doc-long-1#c0', metadata 包含 parent_id/chunk_index/num_chunks")


def demo_upsert_vectors(
    client: VectorDBClient, cfg: VectorDBConfig, dimension: Optional[int]
) -> List[str]:
    _print_title("写入：显式向量（外部已生成）")
    ids = ["vec-1", "vec-2", "vec-3"]
    texts = [
        "示例向量-零",
        "示例向量-微小偏移",
        "示例向量-稍大偏移",
    ]
    vectors: Optional[List[List[float]]] = None

    # 优先尝试使用内置 Embedding；失败则回退到常量向量
    try:
        embedder = create_text_embedder(cfg)
    except ConfigError:
        embedder = None
    if embedder is not None:
        try:
            vectors = embedder.embed(texts)
        except Exception:
            vectors = None

    if vectors is None:
        if not isinstance(dimension, int) or dimension <= 0:
            print("[upsert_vectors] 未提供有效维度且未配置可用 Embedding，跳过")
            return []
        vectors = [
            [0.0] * dimension,
            [0.001] * dimension,
            [0.002] * dimension,
        ]

    items = [
        VectorRecord(id=ids[0], text=texts[0], vector=vectors[0], metadata={"lang": "zh", "kind": "vec"}),
        VectorRecord(id=ids[1], text=texts[1], vector=vectors[1], metadata={"lang": "zh", "kind": "vec"}),
        VectorRecord(id=ids[2], text=texts[2], vector=vectors[2], metadata={"lang": "zh", "kind": "vec"}),
    ]
    res = _best_effort(client, "upsert", lambda: client.upsert(items))
    if res is not None:
        print(f"upsert(vectors) → inserted={res.inserted} updated={res.updated} failed={res.failed}")
    return [i.id for i in items]


def demo_search(client: VectorDBClient, cfg: VectorDBConfig, dimension: Optional[int]) -> None:
    _print_title("检索：向量检索 + 过滤/关键词")
    query_text = "Where is the concert?"
    query_vec = None
    # 优先使用内置 Embedding（若配置可用）；否则回退为非零常量向量
    try:
        embedder = create_text_embedder(cfg)
    except ConfigError:
        embedder = None
    if embedder is not None:
        try:
            query_vec = embedder.embed_one(query_text)
        except Exception:
            query_vec = None
    if query_vec is None and isinstance(dimension, int) and dimension > 0:
        query_vec = [0.001] * dimension
    # 统一 SearchQuery；当不支持文本检索时，需提供 query_vector
    q = SearchQuery(
        query_text=query_text,
        query_vector=query_vec,
        top_k=5,
        metadata_filter={
            "op": "and",
            "filters": [
                {"field": "lang", "op": "eq", "value": "zh"},
            ],
        },
        keyword_filter="向量",
        search_params={"candidate_k": 200, "alpha": 0.7, "beta": 0.3},
    )
    hits = _best_effort(client, "search", lambda: client.search(q))
    if hits is not None:
        print(f"search → hits={len(hits)}")
        for h in hits[:5]:
            print(f"  - id={h.id} score={h.similarity_score:.4f} text={h.raw_content}")


def demo_search_long_text(client: VectorDBClient, cfg: VectorDBConfig) -> None:
    """Search for a phrase known to exist in long_text to verify localization."""
    _print_title("检索（验证长文本定位）")
    query_text = "accurate localization during search"
    # 在 Weaviate 未启用服务端向量器时，显式提供 query_vector 以走向量检索路径
    query_vec = None
    try:
        embedder = create_text_embedder(cfg)
    except ConfigError:
        embedder = None
    if embedder is not None:
        try:
            query_vec = embedder.embed_one(query_text)
        except Exception:
            query_vec = None
    if query_vec is None and isinstance(getattr(cfg, "dimension", None), int) and int(cfg.dimension) > 0:
        # 保底：非零常量向量，避免余弦与零向量退化
        query_vec = [0.001] * int(cfg.dimension)  # type: ignore[arg-type]
    # 过滤 tag=long 定位长文分块；当后端支持文本检索时将优先使用 query_text
    q = SearchQuery(
        query_text=query_text,
        query_vector=query_vec,
        top_k=5,
        metadata_filter={"op": "and", "filters": [{"field": "tag", "op": "eq", "value": "long"}]},
    )
    hits = _best_effort(client, "search(long)", lambda: client.search(q))
    if hits is None:
        return
    print(f"[long_text] search → hits={len(hits)} for query='{query_text}'")
    for h in hits[:5]:
        meta = getattr(h, "metadata", {}) or {}
        pid = meta.get("parent_id")
        cidx = meta.get("chunk_index")
        n = meta.get("num_chunks")
        preview = (h.raw_content or "")[:96].replace("\n", " ")
        print(f"  - id={h.id} score={h.similarity_score:.4f} parent_id={pid} chunk={cidx}/{n} text=\"{preview}\"")


def demo_delete(client: VectorDBClient, ids: List[str]) -> None:
    _print_title("删除：按 id 与按过滤条件")
    if ids:
        cnt = _best_effort(client, "delete(ids)", lambda: client.delete(ids[:1]))
        if isinstance(cnt, int):
            print(f"delete(ids) → deleted={cnt}")
    cnt2 = _best_effort(
        client,
        "delete_by_filter",
        lambda: client.delete_by_filter({"op": "and", "filters": [{"field": "tag", "op": "eq", "value": "quickstart"}]}),
    )
    if isinstance(cnt2, int):
        print(f"delete_by_filter → deleted={cnt2}")


def demo_ttl_and_stats(client: VectorDBClient) -> None:
    _print_title("TTL 清理与统计")
    deleted = _best_effort(client, "ttl_cleanup", lambda: client.ttl_cleanup())
    if isinstance(deleted, int):
        print(f"ttl_cleanup → deleted={deleted}")
    st = _best_effort(client, "stats", lambda: client.stats())
    if st is not None:
        print(f"stats → vectors={st.vectors} provider={st.provider} size={st.index_size_bytes}")


def demo_index_ops(client: VectorDBClient) -> None:
    _print_title("索引优化与删除")
    _best_effort(client, "optimize_index", lambda: client.optimize_index())
    _best_effort(client, "drop_index", lambda: client.drop_index())


def main() -> None:
    """Quickstart：演示常用同步接口的最小可运行示例。

    覆盖能力：
    - 配置加载、客户端创建
    - 初始化与索引管理（create/open, optimize, drop）
    - 写入：纯文本与显式向量
    - 检索：向量检索 + 过滤/关键词参数
    - 删除：按 id 与按过滤
    - TTL 清理与统计
    """
    cfg = load_config_from_file(_config_path())
    print(f"[vecdb] provider={cfg.provider} index={cfg.index_name} metric={cfg.metric} dim={cfg.dimension}")
    try:
        client = create_client(cfg)
    except VectorDBError as exc:
        print(f"[create_client] 无法创建客户端：{exc}")
        return

    try:
        demo_initialize_and_index(client)
        demo_upsert_texts(client)
        demo_upsert_long_text(client, cfg)
        vec_ids = demo_upsert_vectors(client, cfg, getattr(cfg, "dimension", None))
        demo_search(client, cfg, getattr(cfg, "dimension", None))
        demo_search_long_text(client, cfg)
        demo_delete(client, vec_ids)
        demo_ttl_and_stats(client)
        demo_index_ops(client)
    finally:
        # 某些适配器没有显式 close，此处兼容处理
        try:
            client.close()  # type: ignore[func-returns-value]
        except Exception:
            pass


if __name__ == "__main__":
    main()


