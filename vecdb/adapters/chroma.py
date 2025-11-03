from __future__ import annotations

from typing import Any, Dict, List, Optional
import time

from ..config import VectorDBConfig
from ..interfaces import (
    VectorDBClient,
    VectorRecord,
    SearchQuery,
    SearchResult,
    UpsertResult,
    Stats,
)
from ..hybrid_search import rerank_candidates


class ChromaAdapter:
    """Chroma 适配器最小骨架。

    仅用于通过导入与工厂映射；具体实现将在后续里程碑补全。
    """

    def __init__(self, config: VectorDBConfig) -> None:
        self._config = config
        self._client: Any = None
        self._collection: Any = None
        self._collection_name: str = self._resolve_collection_name()
        self._embedder: Any = None  # lazy EmbeddingProvider

    def _resolve_collection_name(self) -> str:
        # 优先使用 extras.collection 或 extras.chroma.collection，其次回退到 index_name
        extras = self._config.extras or {}
        if isinstance(extras, dict):
            chroma_cfg = extras.get("chroma", {}) if isinstance(extras.get("chroma", {}), dict) else {}
            if isinstance(extras.get("collection"), str) and extras.get("collection"):
                return extras["collection"]
            if isinstance(chroma_cfg.get("collection"), str) and chroma_cfg.get("collection"):
                return chroma_cfg["collection"]
        return self._config.index_name

    def initialize(self) -> None:  # type: ignore[override]
        # 懒加载 chromadb，避免未安装时导入报错
        try:
            import chromadb  # type: ignore
        except Exception as exc:  # noqa: BLE001
            from ..errors import ConnectionError

            raise ConnectionError(
                "chromadb is required for ChromaAdapter. Please install 'chromadb'."
            ) from exc

        # 读取 extras 以决定使用 PersistentClient 或 HttpClient
        extras = self._config.extras or {}
        chroma_cfg = extras.get("chroma", {}) if isinstance(extras, dict) else {}

        persist_path = None
        host = None
        port = None
        ssl = None

        if isinstance(chroma_cfg, dict):
            persist_path = chroma_cfg.get("persist_path")
            host = chroma_cfg.get("host")
            port = chroma_cfg.get("port")
            ssl = chroma_cfg.get("ssl")

        try:
            if host:
                # HTTP 客户端路径
                self._client = chromadb.HttpClient(
                    host=str(host),
                    port=int(port) if port is not None else 8000,
                    ssl=bool(ssl) if ssl is not None else False,
                )
            else:
                # 本地持久化路径（默认 ./chroma-data）
                self._client = chromadb.PersistentClient(
                    path=str(persist_path) if persist_path else "./chroma-data"
                )
        except Exception as exc:  # noqa: BLE001
            from ..errors import ConnectionError

            raise ConnectionError(f"Failed to initialize Chroma client: {exc}") from exc

    def _get_embedder(self) -> Optional[Any]:
        # Lazy-create EmbeddingProvider from extras.embedding
        if self._embedder is not None:
            return self._embedder
        extras = self._config.extras or {}
        embed_cfg = extras.get("embedding") if isinstance(extras, dict) else None
        if not isinstance(embed_cfg, dict):
            return None
        try:
            # Local import to avoid hard dependency if unused
            from ..embeddings import EmbeddingProvider  # type: ignore

            model_name = embed_cfg.get("model_name") or "sentence-transformers/all-MiniLM-L6-v2"
            device = embed_cfg.get("device") or "auto"
            batch_size = int(embed_cfg.get("batch_size") or 64)
            normalize = bool(embed_cfg.get("normalize") if embed_cfg.get("normalize") is not None else True)
            dimension = embed_cfg.get("dimension") or self._config.dimension
            self._embedder = EmbeddingProvider(
                model_name=model_name,
                device=device,
                batch_size=batch_size,
                normalize=normalize,
                dimension=dimension,
            )
            return self._embedder
        except Exception:
            return None

    def create_or_open_index(self) -> None:  # type: ignore[override]
        if self._client is None:
            self.initialize()
        try:
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                embedding_function=None,  # 由上层统一生成向量
            )
        except Exception as exc:  # noqa: BLE001
            from ..errors import ConnectionError

            raise ConnectionError(f"Failed to get_or_create_collection: {exc}") from exc

    def drop_index(self) -> None:  # type: ignore[override]
        if self._client is None:
            self.initialize()
        try:
            # 删除集合并清理本地句柄
            self._client.delete_collection(self._collection_name)
            self._collection = None
        except Exception as exc:  # noqa: BLE001
            from ..errors import ConnectionError

            raise ConnectionError(f"Failed to delete_collection: {exc}") from exc

    def optimize_index(self) -> None:  # type: ignore[override]
        # Chroma 无显式 optimize 操作，留空即可
        return None

    def upsert(self, records: List[VectorRecord]) -> UpsertResult:  # type: ignore[override]
        if self._collection is None:
            self.create_or_open_index()

        start = time.time()

        ids: List[str] = []
        embeddings: List[List[float]] = []
        metadatas: List[Optional[Dict[str, Any]]] = []

        failed = 0
        dim_hint = self._config.dimension
        for r in records:
            if r.vector is None:
                # 当前最小实现仅支持外部向量直写
                failed += 1
                continue
            # 维度校验（若配置给定）
            if dim_hint is not None and len(r.vector) != int(dim_hint):
                failed += 1
                continue
            ids.append(r.id)
            embeddings.append(list(r.vector))
            metadatas.append(r.metadata or None)

        if not ids:
            elapsed_ms = int((time.time() - start) * 1000)
            return UpsertResult(inserted=0, updated=0, failed=failed, elapsed_ms=elapsed_ms)

        # 若全部 metadata 皆为 None，则不传 metadatas 参数
        has_any_metadata = any(m is not None for m in metadatas)

        try:
            if has_any_metadata:
                self._collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    metadatas=[m or {} for m in metadatas],
                )
            else:
                self._collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                )
            ok = len(ids)
        except Exception as exc:  # noqa: BLE001
            # 失败视为本批全部失败（最小实现）
            ok = 0
            failed += len(ids)

        elapsed_ms = int((time.time() - start) * 1000)
        # 无区分 inserted/updated 的可靠方式，先按总成功计入 inserted
        return UpsertResult(inserted=ok, updated=0, failed=failed, elapsed_ms=elapsed_ms)

    def upsert_texts(
        self,
        ids: List[str],
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        version: Optional[int] = None,
    ) -> UpsertResult:  # type: ignore[override]
        # 生成嵌入（若 extras.embedding 配置存在），否则退回 documents 路径
        if self._collection is None:
            self.create_or_open_index()

        start = time.time()
        if len(ids) != len(texts):
            elapsed_ms = int((time.time() - start) * 1000)
            return UpsertResult(inserted=0, updated=0, failed=max(len(ids), len(texts)), elapsed_ms=elapsed_ms)

        try:
            embedder = self._get_embedder()
            if embedder is not None:
                vectors: List[List[float]] = embedder.encode_texts(texts)
                # 维度校验（若配置给定）
                if self._config.dimension is not None and vectors:
                    if len(vectors[0]) != int(self._config.dimension):
                        from ..errors import DimensionMismatchError

                        raise DimensionMismatchError(
                            f"Embedding dimension {len(vectors[0])} != configured {self._config.dimension}"
                        )
                kwargs: Dict[str, Any] = {"ids": ids, "embeddings": vectors}
                # 同时存储原文，便于后续混合检索/回显
                kwargs["documents"] = texts
                if metadata is not None and any(m is not None for m in metadata):
                    kwargs["metadatas"] = metadata
                self._collection.upsert(**kwargs)
                ok = len(ids)
                failed = 0
            else:
                # 无嵌入配置时，退回 documents 写入路径（要求底层具备 embedding_function）
                kwargs = {"ids": ids, "documents": texts}
                if metadata is not None and any(m is not None for m in metadata):
                    kwargs["metadatas"] = metadata
                self._collection.upsert(**kwargs)
                ok = len(ids)
                failed = 0
        except Exception:
            ok = 0
            failed = len(ids)

        elapsed_ms = int((time.time() - start) * 1000)
        return UpsertResult(inserted=ok, updated=0, failed=failed, elapsed_ms=elapsed_ms)

    def delete(self, ids: List[str]) -> int:  # type: ignore[override]
        if self._collection is None:
            self.create_or_open_index()
        try:
            res = self._collection.delete(ids=ids)
            if isinstance(res, dict):
                returned_ids = res.get("ids")
                if isinstance(returned_ids, list):
                    return len(returned_ids)
            # 未返回具体删除 id 时，保守返回请求数量
            return len(ids)
        except Exception as exc:  # noqa: BLE001
            from ..errors import ConnectionError

            raise ConnectionError(f"Failed to delete by ids: {exc}") from exc

    def delete_by_filter(self, metadata_filter: Dict[str, Any]) -> int:  # type: ignore[override]
        if self._collection is None:
            self.create_or_open_index()
        try:
            # 为保证返回精确删除数量，先拉取匹配的 id 再删除
            # Chroma 的 delete(where=...) 在不同版本可能不返回 ids，这里统一为按 ids 删除
            to_delete_ids: list[str] = []
            try:
                # 注意：Chroma 的 include 不支持 "ids"，ids 总是包含在返回中
                got = self._collection.get(where=metadata_filter)  # type: ignore[arg-type]
                ids = got.get("ids") if isinstance(got, dict) else None
                if isinstance(ids, list):
                    to_delete_ids = [str(i) for i in ids if i is not None]
            except Exception:
                # 获取失败则退化为直接调用 where 删除，但返回 0（未知）
                res = self._collection.delete(where=metadata_filter)
                if isinstance(res, dict):
                    returned_ids = res.get("ids")
                    if isinstance(returned_ids, list):
                        return len(returned_ids)
                return 0

            if not to_delete_ids:
                return 0

            res = self._collection.delete(ids=to_delete_ids)
            # 无论 delete 返回什么，这里都按我们已知的 ids 数量返回
            return len(to_delete_ids)
        except Exception as exc:  # noqa: BLE001
            from ..errors import ConnectionError

            raise ConnectionError(f"Failed to delete by filter: {exc}") from exc

    def search(self, query: SearchQuery) -> List[SearchResult]:  # type: ignore[override]
        if self._collection is None:
            self.create_or_open_index()

        if query.query_vector is None:
            # 若未提供查询向量，尝试用本地嵌入将 query_text 编码为向量
            if isinstance(query.query_text, str) and query.query_text:
                embedder = self._get_embedder()
                if embedder is not None:
                    try:
                        query.query_vector = embedder.encode_texts([query.query_text])[0]
                    except Exception:
                        return []
                else:
                    return []
            else:
                return []

        top_k = int(query.top_k or 10)
        where = query.metadata_filter if isinstance(query.metadata_filter, dict) else None

        # 混合检索参数（候选与权重），若未提供按默认值
        params = query.search_params or {}
        try:
            candidate_k = int(params.get("candidate_k", max(5 * top_k, 200)))
        except Exception:
            candidate_k = max(5 * top_k, 200)
        try:
            alpha = float(params.get("alpha", 0.7))
            beta = float(params.get("beta", 0.3))
        except Exception:
            alpha, beta = 0.7, 0.3

        keyword = query.keyword_filter if isinstance(query.keyword_filter, str) else None

        try:
            # 先进行向量近邻初筛（candidate_k）
            res = self._collection.query(
                query_embeddings=[list(query.query_vector)],
                n_results=int(candidate_k),
                where=where,
                include=["distances", "metadatas", "documents"],
            )
        except Exception as exc:  # noqa: BLE001
            from ..errors import ConnectionError

            raise ConnectionError(f"Failed to query: {exc}") from exc

        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]

        # 组装候选并重排（若提供关键词）
        candidates: List[tuple] = []
        for idx, id_ in enumerate(ids):
            if id_ is None:
                continue
            dist = float(dists[idx]) if idx < len(dists) else 0.0
            meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
            doc = docs[idx] if idx < len(docs) else None
            candidates.append((str(id_), dist, doc, meta))

        ranked = rerank_candidates(candidates, alpha=alpha, beta=beta, keyword=keyword)
        ranked = ranked[:top_k]

        results: List[SearchResult] = []
        for _id, score, meta, doc in ranked:
            results.append(SearchResult(id=_id, similarity_score=float(score), metadata=meta, raw_content=doc))
        return results

    def ttl_cleanup(self) -> int:  # type: ignore[override]
        if self._collection is None:
            self.create_or_open_index()
        now_ms = int(time.time() * 1000)
        try:
            res = self._collection.delete(where={"expire_at_ts": {"$lte": now_ms}})
            if isinstance(res, dict):
                returned_ids = res.get("ids")
                if isinstance(returned_ids, list):
                    return len(returned_ids)
            return 0
        except Exception as exc:  # noqa: BLE001
            from ..errors import ConnectionError

            raise ConnectionError(f"Failed to run TTL cleanup: {exc}") from exc

    def stats(self) -> Stats:  # type: ignore[override]
        if self._collection is None:
            self.create_or_open_index()
        start = time.time()
        try:
            total = int(self._collection.count())
        except Exception as exc:  # noqa: BLE001
            from ..errors import ConnectionError

            raise ConnectionError(f"Failed to get stats: {exc}") from exc
        elapsed_ms = int((time.time() - start) * 1000)
        return Stats(vectors=total, index_size_bytes=None, elapsed_ms=elapsed_ms, provider="chroma")

    def close(self) -> None:  # type: ignore[override]
        self._collection = None
        self._client = None


__all__ = ["ChromaAdapter"]


