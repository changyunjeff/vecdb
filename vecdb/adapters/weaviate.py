from __future__ import annotations

from typing import Any, Dict, List, Optional
import uuid

from .base import BaseAdapter
from ..config import VectorDBConfig
from ..errors import ConfigError, VectorDBError
from .. import utils
from ..embeddings.provider import create_embedding_provider

# Module logger (JSON/text controlled by VECDB_LOG_FORMAT/LEVEL)
LOGGER = utils.get_logger(__name__)
from ..interfaces import VectorRecord, UpsertResult, SearchQuery, SearchResult, Stats


class WeaviateAdapter(BaseAdapter):
    """Weaviate 适配器：在提供主机配置时使用 SDK，未配置时保持占位行为。

    行为约定：
    - 当未提供 `extras.weaviate.host`（或 ENV `WEAVIATE_HOST`）时：方法保持最小 no-op（与既有用例兼容）。
    - 当提供主机配置时：通过 weaviate-client 建立连接并执行真实操作；失败时抛出 `VectorDBError`/`ConfigError`。
    - 过滤映射：统一 DSL → Weaviate v3 GraphQL where 或 v4 Filters 对象；优先使用 v4，失败回退 v3。
    """

    def __init__(self, config: VectorDBConfig) -> None:  # type: ignore[override]
        super().__init__(config)
        self._class_name: str = self._resolve_class_name()
        self._client: Any = None
        self._collection: Any = None

    # ---- Filter helpers (DSL → v4 Filters) -------------------------------
    def _build_v4_filters_from_dsl(self, dsl: Dict[str, Any]) -> Any:
        """将统一 DSL 转换为 Weaviate v4 Filters 对象。

        优先返回 v4 Filters；若运行环境缺少 v4 Filter 类或映射失败，抛出异常以便上层回退
        到 v3 GraphQL where 路径。

        Parameters
        ----------
        dsl: Dict[str, Any]
            统一元数据过滤 DSL。

        Returns
        -------
        Any
            weaviate.classes.query.Filter 实例或符合 v4 期望的 Filters 表达式。
        """
        try:
            from weaviate.classes.query import Filter as _Filter  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise exc

        def value_key(v: Any) -> str:
            if isinstance(v, bool):
                return "boolean"
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return "number"
            return "string"

        def leaf(field: str, op: str, value: Any) -> Any:
            f = _Filter.by_property(field)
            op_lc = op.lower()
            if op_lc == "eq":
                return f.equal(value)
            if op_lc == "ne":
                return f.not_equal(value)
            if op_lc == "gt":
                return f.greater_than(value)
            if op_lc == "gte":
                return f.greater_or_equal(value)
            if op_lc == "lt":
                return f.less_than(value)
            if op_lc == "lte":
                return f.less_or_equal(value)
            if op_lc == "between":
                try:
                    lo, hi = (list(value) if not isinstance(value, (list, tuple)) else value)[:2]
                    # between 使用 and 组合
                    return _Filter.all_of([f.greater_or_equal(lo), f.less_or_equal(hi)])
                except Exception as _:
                    return _Filter.is_empty()  # type: ignore[attr-defined]
            if op_lc == "in":
                try:
                    vals = list(value)
                except Exception:
                    vals = []
                # 多个 Equal 的 OR 组合
                return _Filter.any_of([f.equal(v) for v in vals]) if vals else _Filter.is_empty()  # type: ignore[attr-defined]
            if op_lc == "exists":
                flag = True if value is None else bool(value)
                return f.is_not_null() if flag else f.is_null()
            # 简化：like/prefix/containsAny/containsAll 在 v4 下常通过 text 操作或 array 操作，暂不直接映射
            return _Filter.is_empty()  # type: ignore[attr-defined]

        def walk(node: Dict[str, Any]) -> Any:
            if not isinstance(node, dict):
                return _Filter.is_empty()  # type: ignore[attr-defined]
            if "op" in node and "filters" in node and isinstance(node["filters"], list):
                op = str(node["op"]).lower()
                children = [walk(ch) for ch in node["filters"]]
                # 过滤掉空过滤器（若 _Filter.is_empty 不可用则保留）
                try:
                    children = [c for c in children if c is not None]
                except Exception:
                    pass
                if not children:
                    return _Filter.is_empty()  # type: ignore[attr-defined]
                if op == "and":
                    return _Filter.all_of(children)
                if op == "or":
                    return _Filter.any_of(children)
                return _Filter.is_empty()  # type: ignore[attr-defined]
            field = node.get("field")
            op = node.get("op")
            value = node.get("value")
            if isinstance(field, str) and isinstance(op, str):
                return leaf(field, op, value)
            return _Filter.is_empty()  # type: ignore[attr-defined]

        return walk(dsl)

    # ---- ID helpers --------------------------------------------------------
    def _normalize_id(self, raw_id: str) -> str:
        """Return a UUID string for Weaviate.

        - If ``raw_id`` is already a valid UUID string, return it unchanged.
        - Otherwise, derive a deterministic UUIDv5 using a stable namespace
          and the pair ``f"{self._class_name}:{raw_id}"``.

        Parameters
        ---------
        raw_id: str
            Original identifier from public API.

        Returns
        -------
        str
            A UUID string acceptable by Weaviate.
        """
        try:
            _ = uuid.UUID(str(raw_id))
            return str(raw_id)
        except Exception:
            name = f"{self._class_name}:{str(raw_id)}"
            return str(uuid.uuid5(uuid.NAMESPACE_DNS, name))

    # ---- Config helpers ---------------------------------------------------
    def _resolve_class_name(self) -> str:
        extras = self._config.extras or {}
        if isinstance(extras, dict):
            weaviate_cfg = (
                extras.get("weaviate", {}) if isinstance(extras.get("weaviate", {}), dict) else {}
            )
            if isinstance(extras.get("class_name"), str) and extras.get("class_name"):
                return str(extras["class_name"])
            if isinstance(weaviate_cfg.get("class_name"), str) and weaviate_cfg.get("class_name"):
                return str(weaviate_cfg["class_name"])
        return str(self._config.index_name)

    def _resolve_host(self) -> Optional[str]:
        import os

        extras = self._config.extras or {}
        weaviate_cfg = extras.get("weaviate", {}) if isinstance(extras.get("weaviate", {}), dict) else {}
        host = weaviate_cfg.get("host")
        if not host:
            host = os.getenv("WEAVIATE_HOST") or os.getenv("weaviate_host")
        return str(host) if host else None

    def _resolve_api_key(self) -> Optional[str]:
        import os

        return (
            self._config.api_key
            or os.getenv("WEAVIATE_API_KEY")
            or os.getenv("weaviate_api_key")
            or None
        )

    def _using_real_backend(self) -> bool:
        return bool(self._resolve_host())

    # ---- Capability flags ---------------------------------------------------
    def _has_server_vectorizer(self) -> bool:
        """Detect whether backend is configured with server-side text vectorizer.

        Detection uses configuration/ENV only; it does not contact the backend.
        Priority: ENV > extras.weaviate > default(False).
        """
        import os

        if not self._using_real_backend():
            return False
        # ENV hints from typical Weaviate deployments
        env_vec = os.getenv("DEFAULT_VECTORIZER_MODULE") or os.getenv("default_vectorizer_module")
        if env_vec and str(env_vec).strip().lower() not in {"", "none", "null"}:
            return True
        env_mods = os.getenv("ENABLE_MODULES") or os.getenv("enable_modules")
        if env_mods and ("text2vec" in str(env_mods).lower() or "text2vec-" in str(env_mods).lower()):
            return True
        # Config hints under extras.weaviate
        extras = self._config.extras or {}
        weaviate_cfg = extras.get("weaviate", {}) if isinstance(extras.get("weaviate", {}), dict) else {}
        vectorizer = str(weaviate_cfg.get("vectorizer", "")).strip().lower()
        if vectorizer and vectorizer not in {"", "none", "null"}:
            return True
        default_vec = str(weaviate_cfg.get("default_vectorizer_module", "")).strip().lower()
        if default_vec and default_vec not in {"", "none", "null"}:
            return True
        enable_modules = str(weaviate_cfg.get("enable_modules", "")).strip().lower()
        if enable_modules and ("text2vec" in enable_modules or "text2vec-" in enable_modules):
            return True
        return False

    def supports_server_embedding(self) -> bool:  # type: ignore[override]
        """Return True if Weaviate is configured with a server-side vectorizer module."""
        return self._has_server_vectorizer()

    def supports_text_search(self) -> bool:  # type: ignore[override]
        """Return True if backend can accept text-only search (nearText/Hybrid)."""
        # Text-only search requires a server-side vectorizer (or explicit BM25 path).
        # Current adapter does not expose BM25-only query; keep conservative.
        return self._has_server_vectorizer()

    # ---- Lazy backend helpers --------------------------------------------
    def _import_weaviate(self):
        try:
            import weaviate  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise ConfigError(
                "weaviate-client is required for WeaviateAdapter. Please install 'weaviate-client'."
            ) from exc
        return weaviate

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        host = self._resolve_host()
        if not host:
            # 未配置主机：保持占位
            return None
        weaviate = self._import_weaviate()
        api_key = self._resolve_api_key()
        # 尝试 v4 连接方式（优先）；在 v4 环境下不回退到 v3
        try:
            # 提前解析 URL
            from urllib.parse import urlparse  # stdlib

            parsed = urlparse(str(host))
            hostname = parsed.hostname or "localhost"
            port = parsed.port or (443 if (parsed.scheme == "https") else 8080)

            # 优先本机 Docker：connect_to_local（最稳健，避免参数不兼容）
            if hasattr(weaviate, "connect_to_local") and hostname in ("localhost", "127.0.0.1"):
                # 1) 尝试默认参数（8080/50051）
                try:
                    self._client = weaviate.connect_to_local()
                    LOGGER.info(
                        "weaviate_client_initialized",
                        extra={
                            "host": str(hostname),
                            "port": int(port),
                            "method": "local_default",
                            "has_api_key": bool(api_key is not None),
                        },
                    )
                    return self._client
                except Exception:
                    pass
                # 2) 明确 HTTP 端口（不传 grpc 参数，兼容纯 HTTP 部署）
                try:
                    self._client = weaviate.connect_to_local(host=hostname, port=port)
                    LOGGER.info(
                        "weaviate_client_initialized",
                        extra={
                            "host": str(hostname),
                            "port": int(port),
                            "method": "local_host_port",
                            "has_api_key": bool(api_key is not None),
                        },
                    )
                    return self._client
                except Exception:
                    pass

            # 其次：connect_to_custom，兼容多签名
            if hasattr(weaviate, "connect_to_custom"):
                try:
                    from weaviate.auth import AuthApiKey as _AuthApiKey  # type: ignore

                    auth = _AuthApiKey(api_key) if api_key else None
                except Exception:
                    auth = None

                # 3) URL 直连（若该签名存在）
                for kwargs in (
                    {"url": str(host), "auth_credentials": auth},
                    {"url": str(host), "auth_client_secret": auth},  # type: ignore[call-arg]
                    {"url": str(host)},
                ):
                    try:
                        self._client = weaviate.connect_to_custom(**kwargs)  # type: ignore[arg-type]
                        LOGGER.info(
                            "weaviate_client_initialized",
                            extra={
                                "host": str(hostname),
                                "port": int(port),
                                "method": "custom_url",
                                "has_api_key": bool(api_key is not None),
                            },
                        )
                        return self._client
                    except Exception:
                        continue

                # 4) host/port 直连：尝试不同参数名组合
                host_port_variants = (
                    {"http_host": hostname, "http_port": port, "auth_credentials": auth},
                    {"http_host": hostname, "http_port": port},
                    {"host": hostname, "port": port, "auth_credentials": auth},
                    {"host": hostname, "port": port},
                )
                for kwargs in host_port_variants:
                    try:
                        self._client = weaviate.connect_to_custom(**kwargs)  # type: ignore[arg-type]
                        LOGGER.info(
                            "weaviate_client_initialized",
                            extra={
                                "host": str(hostname),
                                "port": int(port),
                                "method": "custom_host_port",
                                "has_api_key": bool(api_key is not None),
                            },
                        )
                        return self._client
                    except Exception:
                        continue
        except Exception:
            # 继续尝试其他构造方式
            pass

        # 若到此仍未返回，则视为 v4 连接失败；不再尝试 v3 客户端（已在 v4 中移除）。
        LOGGER.error(
            "weaviate_client_init_failed",
            extra={"host": str(host), "has_api_key": bool(api_key is not None)},
        )
        raise ConfigError(f"Failed to initialize Weaviate v4 client for host: {host}")

    def _ensure_collection(self) -> Any:
        if self._collection is not None:
            return self._collection
        client = self._ensure_client()
        if client is None:
            return None
        class_name = self._class_name
        # 优先 v4 Collections API
        try:
            collections = getattr(client, "collections", None)
            if collections is not None:
                try:
                    self._collection = collections.get(class_name)
                    LOGGER.debug(
                        "weaviate_collection_get",
                        extra={"class": class_name, "path": "v4"},
                    )
                except Exception:
                    # 若不存在则尝试创建（最小创建：仅名称；依赖后端默认向量器/索引配置）
                    try:
                        create_fn = getattr(collections, "create", None)
                        if callable(create_fn):
                            create_fn(class_name)
                            LOGGER.info(
                                "weaviate_collection_created",
                                extra={"class": class_name, "path": "v4"},
                            )
                    except Exception:
                        pass
                    self._collection = collections.get(class_name)
                return self._collection
        except Exception:
            # 回退到 v3 Schema API
            LOGGER.debug(
                "weaviate_collection_fallback_v3",
                extra={"class": class_name},
            )
            pass
        try:
            schema_api = getattr(client, "schema", None)
            if schema_api is not None:
                schema = schema_api.get()
                classes = (
                    [c.get("class") for c in schema.get("classes", [])]
                    if isinstance(schema, dict)
                    else []
                )
                if class_name not in classes:
                    # 最小 schema：外部向量（vectorizer:none）+ HNSW（距离度量依配置）
                    # 默认启用服务端向量器（若可用/已配置）：
                    # - 优先使用 extras.weaviate.vectorizer / default_vectorizer_module
                    # - 若检测到服务端向量器存在，则省略 vectorizer 字段以采用服务器默认
                    # - 否则显式设为 "none"
                    vec_value: Optional[str] = None
                    try:
                        extras = self._config.extras or {}
                        weav_cfg = (
                            extras.get("weaviate", {})
                            if isinstance(extras.get("weaviate", {}), dict)
                            else {}
                        )
                        cand = str(weav_cfg.get("vectorizer", "")).strip()
                        if not cand:
                            cand = str(weav_cfg.get("default_vectorizer_module", "")).strip()
                        if cand and cand.lower() not in {"none", "null"}:
                            vec_value = cand
                        elif self._has_server_vectorizer():
                            # 让服务器默认生效（不设置 vectorizer 字段）
                            vec_value = None
                        else:
                            vec_value = "none"
                    except Exception:
                        vec_value = "none"

                    class_obj: Dict[str, Any] = {
                        "class": class_name,
                        "vectorIndexType": "hnsw",
                        "vectorIndexConfig": {"distance": str(getattr(self._config, "metric", "cosine"))},
                        "properties": [
                            {"name": "text", "dataType": ["text"]},
                        ],
                    }
                    if vec_value is not None:
                        class_obj["vectorizer"] = vec_value
                    schema_api.create_class(class_obj)
                    LOGGER.info(
                        "weaviate_schema_created",
                        extra={"class": class_name, "path": "v3"},
                    )
                self._collection = class_name  # v3 路径下使用类名占位
                return self._collection
        except Exception as exc:  # noqa: BLE001
            raise VectorDBError(str(exc)) from exc
        return None

    # ---- Lifecycle --------------------------------------------------------
    def initialize(self) -> None:  # type: ignore[override]
        if not self._using_real_backend():
            return None
        LOGGER.info(
            "weaviate_initialize",
            extra={"index": self._class_name, "host": str(self._resolve_host() or "")},
        )
        _ = self._ensure_client()
        return None

    def create_or_open_index(self) -> None:  # type: ignore[override]
        if not self._using_real_backend():
            return None
        LOGGER.info("weaviate_create_or_open_index", extra={"class": self._class_name})
        _ = self._ensure_collection()
        LOGGER.info("weaviate_index_ready", extra={"class": self._class_name})
        return None

    def drop_index(self) -> None:  # type: ignore[override]
        if not self._using_real_backend():
            return None
        client = self._ensure_client()
        class_name = self._class_name
        try:
            # v4
            cols = getattr(client, "collections", None)
            if cols is not None:
                delete_fn = getattr(cols, "delete", None)
                if callable(delete_fn):
                    delete_fn(class_name)
                self._collection = None
                return None
        except Exception:
            pass
        try:
            # v3
            schema_api = getattr(client, "schema", None)
            if schema_api is not None:
                delete_class_fn = getattr(schema_api, "delete_class", None)
                if callable(delete_class_fn):
                    delete_class_fn(class_name)
            self._collection = None
        except Exception:
            # 最小容错：忽略删除失败
            self._collection = None
        return None

    def optimize_index(self) -> None:  # type: ignore[override]
        # Weaviate 无显式 optimize API；此处保留 no-op。
        return None

    # ---- Write APIs -------------------------------------------------------
    def upsert(self, records: List[VectorRecord]) -> UpsertResult:  # type: ignore[override]
        super()._validate_upsert_records(records)
        # 未配置后端：保持占位返回
        if not self._using_real_backend():
            from time import time
            start = time()
            elapsed_ms = int((time() - start) * 1000)
            return UpsertResult(inserted=len(records), updated=0, failed=0, elapsed_ms=elapsed_ms)

        col = self._ensure_collection()
        if col is None:
            raise ConfigError("Weaviate collection is not available")

        # 写入（逐条最小实现；后续可批量化）
        allow_nested = bool((getattr(self._config, "extras", {}) or {}).get("metadata", {}).get("allow_nested", False))
        inserted = 0
        from time import time

        start = time()
        updated = 0
        LOGGER.info(
            "weaviate_upsert_begin",
            extra={
                "count": int(len(records)),
                "class": self._class_name,
                "allow_nested": bool(allow_nested),
            },
        )
        try:
            # v4: collection.data.*
            data_api = getattr(col, "data", None)
            if data_api is not None and hasattr(data_api, "insert"):
                for r in records:
                    props: Dict[str, Any] = {}
                    if r.metadata:
                        props.update(r.metadata if allow_nested else utils.flatten_metadata(r.metadata))
                    if r.version is not None:
                        try:
                            props.setdefault("vector_version", int(r.version))
                        except Exception:
                            props["vector_version"] = r.version
                    if r.text is not None:
                        props.setdefault("text", r.text)
                    vec = list(r.vector) if r.vector is not None else None
                    oid = self._normalize_id(r.id)
                    try:
                        if vec is not None:
                            data_api.insert(properties=props, uuid=oid, vector=vec)
                        else:
                            data_api.insert(properties=props, uuid=oid)
                        inserted += 1
                    except Exception:
                        # 冲突时回退为 update/replace
                        did_update = False
                        try:
                            if hasattr(data_api, "replace") and vec is not None:
                                data_api.replace(properties=props, uuid=oid, vector=vec)
                                did_update = True
                            elif hasattr(data_api, "update"):
                                # update 可能不接受 vector；先更新属性
                                data_api.update(uuid=oid, properties=props)
                                # 若存在 replace 且需要更新向量，再尝试覆盖
                                if vec is not None and hasattr(data_api, "replace"):
                                    data_api.replace(properties=props, uuid=oid, vector=vec)
                                did_update = True
                            elif hasattr(data_api, "replace"):
                                if vec is not None:
                                    data_api.replace(properties=props, uuid=oid, vector=vec)
                                else:
                                    data_api.replace(properties=props, uuid=oid)
                                did_update = True
                        except Exception:
                            did_update = False
                        if did_update:
                            updated += 1
                        else:
                            # 该条失败
                            pass
            else:
                # v3: client.data_object.*
                client = self._ensure_client()
                data_obj = getattr(client, "data_object", None)
                if data_obj is None:
                    raise VectorDBError("Weaviate client does not expose data insertion API")
                for r in records:
                    props: Dict[str, Any] = {}
                    if r.metadata:
                        props.update(r.metadata if allow_nested else utils.flatten_metadata(r.metadata))
                    if r.version is not None:
                        try:
                            props.setdefault("vector_version", int(r.version))
                        except Exception:
                            props["vector_version"] = r.version
                    if r.text is not None:
                        props.setdefault("text", r.text)
                    vec = list(r.vector) if r.vector is not None else None
                    oid = self._normalize_id(r.id)
                    try:
                        if hasattr(data_obj, "create"):
                            data_obj.create(props, self._class_name, uuid=oid, vector=vec)  # type: ignore[arg-type]
                            inserted += 1
                        else:
                            raise VectorDBError("Weaviate client does not expose data insertion API")
                    except Exception:
                        # 冲突时回退 replace/update
                        did_update = False
                        try:
                            if hasattr(data_obj, "replace"):
                                if vec is not None:
                                    data_obj.replace(props, self._class_name, uuid=oid, vector=vec)  # type: ignore[arg-type]
                                else:
                                    data_obj.replace(props, self._class_name, uuid=oid)  # type: ignore[arg-type]
                                did_update = True
                            elif hasattr(data_obj, "update"):
                                data_obj.update(props, self._class_name, uuid=oid)  # type: ignore[arg-type]
                                did_update = True
                        except Exception:
                            did_update = False
                        if did_update:
                            updated += 1
                        else:
                            pass
        except Exception as exc:  # noqa: BLE001
            raise VectorDBError(str(exc)) from exc

        elapsed_ms = int((time() - start) * 1000)
        failed = max(0, len(records) - inserted - updated)
        LOGGER.info(
            "weaviate_upsert_end",
            extra={
                "inserted": int(inserted),
                "updated": int(updated),
                "failed": int(failed),
                "elapsed_ms": int(elapsed_ms),
                "class": self._class_name,
            },
        )
        return UpsertResult(inserted=inserted, updated=updated, failed=failed, elapsed_ms=elapsed_ms)

    def upsert_texts(
        self,
        ids: List[str],
        texts: List[str],
        metadata: Optional[List[Dict[str, Any]]] = None,
        version: Optional[int] = None,
    ) -> UpsertResult:  # type: ignore[override]
        super()._validate_upsert_texts(ids, texts, metadata)
        # Expand via chunking prior to any backend checks to ensure consistent counts
        try:
            ids, texts, metadata = utils.chunk_texts_for_upsert(ids, texts, metadata, self._config)
        except Exception:
            pass
        # 未配置后端：保持占位返回
        if not self._using_real_backend():
            from time import time
            start = time()
            elapsed_ms = int((time() - start) * 1000)
            return UpsertResult(inserted=len(ids), updated=0, failed=0, elapsed_ms=elapsed_ms)

        # 当后端未启用服务端向量器时，若本地已配置 Embedding，则先本地向量化后随对象写入
        local_vectors: Optional[List[List[float]]] = None
        if not self._has_server_vectorizer():
            try:
                provider = create_embedding_provider(self._config)
            except Exception:
                provider = None
            if provider is not None:
                try:
                    local_vectors = provider.encode_texts(texts)
                except Exception:
                    local_vectors = None

        col = self._ensure_collection()
        if col is None:
            raise ConfigError("Weaviate collection is not available")

        allow_nested = bool((getattr(self._config, "extras", {}) or {}).get("metadata", {}).get("allow_nested", False))
        metas = metadata if metadata is not None else [{} for _ in ids]
        inserted = 0
        updated = 0
        from time import time

        start = time()
        LOGGER.info(
            "weaviate_upsert_texts_begin",
            extra={"count": int(len(ids)), "class": self._class_name},
        )
        try:
            data_api = getattr(col, "data", None)
            if data_api is not None and hasattr(data_api, "insert"):
                for idx, (i, t) in enumerate(zip(ids, texts)):
                    md = dict(metas.pop(0) if metas else {})
                    md = md if allow_nested else utils.flatten_metadata(md)
                    if version is not None:
                        try:
                            md.setdefault("vector_version", int(version))
                        except Exception:
                            md["vector_version"] = version
                    md.setdefault("text", t)
                    oid = self._normalize_id(i)
                    vec = None
                    if local_vectors is not None and idx < len(local_vectors):
                        vec = list(local_vectors[idx])
                    try:
                        if vec is not None:
                            data_api.insert(properties=md, uuid=oid, vector=vec)
                        else:
                            data_api.insert(properties=md, uuid=oid)
                        inserted += 1
                    except Exception:
                        did_update = False
                        try:
                            if hasattr(data_api, "update"):
                                data_api.update(uuid=oid, properties=md)
                                # v4 data.update 可能不接受 vector；若需要覆盖向量且支持 replace，再尝试
                                if vec is not None and hasattr(data_api, "replace"):
                                    data_api.replace(properties=md, uuid=oid, vector=vec)
                                did_update = True
                            elif hasattr(data_api, "replace"):
                                if vec is not None:
                                    data_api.replace(properties=md, uuid=oid, vector=vec)
                                else:
                                    data_api.replace(properties=md, uuid=oid)
                                did_update = True
                        except Exception:
                            did_update = False
                        if did_update:
                            updated += 1
            else:
                client = self._ensure_client()
                data_obj = getattr(client, "data_object", None)
                if data_obj is None:
                    raise VectorDBError("Weaviate client does not expose data insertion API")
                for idx, (i, t) in enumerate(zip(ids, texts)):
                    md = dict(metas.pop(0) if metas else {})
                    md = md if allow_nested else utils.flatten_metadata(md)
                    if version is not None:
                        try:
                            md.setdefault("vector_version", int(version))
                        except Exception:
                            md["vector_version"] = version
                    md.setdefault("text", t)
                    oid = self._normalize_id(i)
                    vec = None
                    if local_vectors is not None and idx < len(local_vectors):
                        vec = list(local_vectors[idx])
                    try:
                        if hasattr(data_obj, "create"):
                            if vec is not None:
                                data_obj.create(md, self._class_name, uuid=oid, vector=vec)  # type: ignore[arg-type]
                            else:
                                data_obj.create(md, self._class_name, uuid=oid)  # type: ignore[arg-type]
                            inserted += 1
                        else:
                            raise VectorDBError("Weaviate client does not expose data insertion API")
                    except Exception:
                        did_update = False
                        try:
                            if hasattr(data_obj, "replace"):
                                if vec is not None:
                                    data_obj.replace(md, self._class_name, uuid=oid, vector=vec)  # type: ignore[arg-type]
                                else:
                                    data_obj.replace(md, self._class_name, uuid=oid)  # type: ignore[arg-type]
                                did_update = True
                            elif hasattr(data_obj, "update"):
                                data_obj.update(md, self._class_name, uuid=oid)
                                did_update = True
                        except Exception:
                            did_update = False
                        if did_update:
                            updated += 1
        except Exception as exc:  # noqa: BLE001
            raise VectorDBError(str(exc)) from exc

        elapsed_ms = int((time() - start) * 1000)
        failed = max(0, len(ids) - inserted - updated)
        LOGGER.info(
            "weaviate_upsert_texts_end",
            extra={
                "inserted": int(inserted),
                "updated": int(updated),
                "failed": int(failed),
                "elapsed_ms": int(elapsed_ms),
                "class": self._class_name,
            },
        )
        return UpsertResult(inserted=inserted, updated=updated, failed=failed, elapsed_ms=elapsed_ms)

    # ---- Delete APIs ------------------------------------------------------
    def delete(self, ids: List[str]) -> int:  # type: ignore[override]
        if not isinstance(ids, list) or not all(isinstance(x, str) and x for x in ids):
            raise ValueError("ids must be a list of non-empty strings")

        if not self._using_real_backend():
            # 占位路径：按既有约定返回 0
            return 0

        client = self._ensure_client()
        col = self._ensure_collection()
        if client is None or col is None:
            return 0
        deleted = 0
        try:
            # v4: collection.data.delete_by_id
            data_api = getattr(col, "data", None)
            if data_api is not None and hasattr(data_api, "delete_by_id"):
                for _id in ids:
                    try:
                        data_api.delete_by_id(self._normalize_id(_id))
                        deleted += 1
                    except Exception:
                        # best-effort 删除
                        pass
                LOGGER.info(
                    "weaviate_delete_end",
                    extra={
                        "class": self._class_name,
                        "count": int(len(ids)),
                        "deleted": int(deleted),
                        "path": "v4",
                    },
                )
                return deleted
        except Exception:
            pass
        # v3: client.data_object.delete
        try:
            data_obj_api = getattr(client, "data_object", None)
            if data_obj_api is not None and hasattr(data_obj_api, "delete"):
                for _id in ids:
                    try:
                        data_obj_api.delete(self._normalize_id(_id), self._class_name)
                        deleted += 1
                    except Exception:
                        pass
        except Exception as exc:  # noqa: BLE001
            raise VectorDBError(str(exc)) from exc
        LOGGER.info(
            "weaviate_delete_end",
            extra={
                "class": self._class_name,
                "count": int(len(ids)),
                "deleted": int(deleted),
                "path": "v3",
            },
        )
        return deleted

    def delete_by_filter(self, metadata_filter: Dict[str, Any]) -> int:  # type: ignore[override]
        if not isinstance(metadata_filter, dict):
            raise ValueError("metadata_filter must be a dict")
        mapped = utils.map_filter_dsl(str(self._config.provider), metadata_filter)

        if not self._using_real_backend():
            # 仍保持最小返回：未知影响条数 → 0
            return 0

        col = self._ensure_collection()
        if col is None:
            return 0
        LOGGER.info(
            "weaviate_delete_by_filter_begin",
            extra={"class": self._class_name},
        )
        # v4: collection.data.delete_many(filters/where)
        try:
            data_api = getattr(col, "data", None)
            if data_api is not None and hasattr(data_api, "delete_many"):
                try:
                    # 尝试不同参数名以兼容版本差异
                    res = None
                    try:
                        res = data_api.delete_many(where=mapped)
                    except Exception:
                        res = data_api.delete_many(filters=mapped)
                    if isinstance(res, dict):
                        for key in ("objectsDeleted", "count", "matches", "successful"):
                            if key in res and isinstance(res.get(key), int):
                                cnt = int(res.get(key))
                                LOGGER.info(
                                    "weaviate_delete_by_filter_end",
                                    extra={"class": self._class_name, "deleted": int(cnt), "path": "v4"},
                                )
                                return cnt
                    # 无法从返回结构获得数量；继续走回退删除
                except Exception:
                    # 继续回退删除
                    pass

                # 回退方案（v4优先）：通过 Collections.query.fetch_objects 分页拉取 id 后逐个删除
                try:
                    query_api = getattr(col, "query", None)
                    if query_api is not None and hasattr(query_api, "fetch_objects"):
                        total_deleted = 0
                        offset = 0
                        page_size = 200
                        while True:
                            q_kwargs: Dict[str, Any] = {"limit": page_size}
                            try:
                                q_kwargs["filters"] = mapped
                            except Exception:
                                pass
                            # 若支持 offset，则启用分页
                            try:
                                if "offset" in getattr(query_api.fetch_objects, "__code__").co_varnames:  # type: ignore[attr-defined]
                                    q_kwargs["offset"] = offset
                            except Exception:
                                pass
                            res_q = query_api.fetch_objects(**q_kwargs)
                            objs = getattr(res_q, "objects", []) if res_q is not None else []
                            if not objs:
                                break
                            ids_to_delete: List[str] = []
                            for obj in objs:
                                try:
                                    oid = str(getattr(obj, "uuid", None) or getattr(obj, "id", ""))
                                    if oid:
                                        ids_to_delete.append(oid)
                                except Exception:
                                    continue
                            if hasattr(data_api, "delete_by_id"):
                                for oid in ids_to_delete:
                                    try:
                                        data_api.delete_by_id(oid)
                                        total_deleted += 1
                                    except Exception:
                                        continue
                            offset += len(objs)
                        if total_deleted > 0:
                            return total_deleted
                except Exception:
                    pass

                # 回退方案（v3 GraphQL）：通过 GraphQL where 拉取 id 后逐个删除
                try:
                    client = self._ensure_client()
                    query_builder = getattr(getattr(client, "query", client), "get", None)
                    if callable(query_builder):
                        total_deleted = 0
                        offset = 0
                        page_size = 200
                        while True:
                            qb = query_builder(self._class_name, ["_additional { id }"])
                            if hasattr(qb, "with_where"):
                                qb = qb.with_where(mapped)
                            if hasattr(qb, "with_limit"):
                                qb = qb.with_limit(page_size)
                            if hasattr(qb, "with_offset"):
                                qb = qb.with_offset(offset)
                            res = qb.do() if hasattr(qb, "do") else None
                            data = (
                                ((res or {}).get("data", {}).get("Get", {}).get(self._class_name, []))
                                if isinstance(res, dict)
                                else []
                            )
                            if not data:
                                break
                            ids_to_delete = []
                            for item in data:
                                addi = item.get("_additional", {}) if isinstance(item, dict) else {}
                                oid = str(addi.get("id")) if addi.get("id") is not None else ""
                                if oid:
                                    ids_to_delete.append(oid)
                            if hasattr(data_api, "delete_by_id"):
                                for oid in ids_to_delete:
                                    try:
                                        data_api.delete_by_id(oid)
                                        total_deleted += 1
                                    except Exception:
                                        continue
                            offset += len(data)
                        if total_deleted > 0:
                            LOGGER.info(
                                "weaviate_delete_by_filter_end",
                                extra={
                                    "class": self._class_name,
                                    "deleted": int(total_deleted),
                                    "path": "v4_fallback_query_delete",
                                },
                            )
                            return total_deleted
                except Exception:
                    # 最终回退失败
                    pass
                return 0
        except Exception:
            pass
        # v3: batch.delete_objects
        try:
            client = self._ensure_client()
            batch_api = getattr(client, "batch", None)
            if batch_api is not None and hasattr(batch_api, "delete_objects"):
                res = batch_api.delete_objects(self._class_name, where=mapped, output="verbose")
                if isinstance(res, dict):
                    results = res.get("results") or {}
                    for key in ("objectsDeleted", "count", "matches", "successful"):
                        if key in results and isinstance(results.get(key), int):
                            cnt = int(results.get(key))
                            LOGGER.info(
                                "weaviate_delete_by_filter_end",
                                extra={"class": self._class_name, "deleted": int(cnt), "path": "v3"},
                            )
                            return cnt
                return 0
        except Exception:
            return 0
        return 0

    # ---- Read APIs --------------------------------------------------------
    def search(self, query: SearchQuery) -> List[SearchResult]:  # type: ignore[override]
        if not isinstance(query, SearchQuery):
            raise ValueError("query must be a SearchQuery instance")
        has_filter = isinstance(query.metadata_filter, dict)
        if has_filter:
            _ = utils.map_filter_dsl(str(self._config.provider), query.metadata_filter)

        if not self._using_real_backend():
            return []

        # Text-first path when backend supports server-side vectorizer
        try:
            if self._has_server_vectorizer() and isinstance(query.query_text, str) and query.query_text.strip():
                col = self._ensure_collection()
                if col is None:
                    return []
                # Prefer v4 Collections near_text
                try:
                    query_api = getattr(col, "query", None)
                    if query_api is not None and hasattr(query_api, "near_text"):
                        kwargs: Dict[str, Any] = {"near_text": str(query.query_text), "limit": int(query.top_k)}
                        if has_filter:
                            try:
                                v4_filters = self._build_v4_filters_from_dsl(query.metadata_filter or {})
                                try:
                                    kwargs["filters"] = v4_filters
                                except Exception:
                                    kwargs["where"] = v4_filters  # type: ignore[assignment]
                            except Exception:
                                # 回退到 v3
                                raise
                        # Try to request returning "text" property for nicer examples
                        res = None
                        # 同时尽量请求 distance 元数据，便于正确映射相似度
                        meta_variants: List[Any] = []
                        try:
                            from weaviate.collections.classes.grpc import MetadataQuery as _MQ  # type: ignore

                            meta_variants.append(_MQ(distance=True))
                        except Exception:
                            try:
                                from weaviate.classes.query import MetadataQuery as _MQ2  # type: ignore

                                meta_variants.append(_MQ2(distance=True))
                            except Exception:
                                pass
                        meta_variants.extend([{"distance": True}, ["distance"]])
                        for key in ("return_properties", "properties"):
                            try:
                                for meta_key in ("return_metadata", "metadata"):
                                    for mv in meta_variants:
                                        tmp = dict(kwargs)
                                        tmp[key] = ["text"]
                                        tmp[meta_key] = mv
                                        try:
                                            res = query_api.near_text(**tmp)
                                            raise StopIteration
                                        except Exception:
                                            continue
                                # 若所有 metadata 形态均失败，仅传 properties
                                if res is None:
                                    tmp = dict(kwargs)
                                    tmp[key] = ["text"]
                                    res = query_api.near_text(**tmp)
                                    raise StopIteration
                            except Exception:
                                res = None
                                continue
                            except StopIteration:
                                pass
                        if res is None:
                            res = query_api.near_text(**kwargs)
                        objects = getattr(res, "objects", [])
                        hits: List[SearchResult] = []
                        debug_rows: List[Dict[str, Any]] = []
                        for obj in objects or []:
                            try:
                                oid = str(getattr(obj, "uuid", None) or getattr(obj, "id", ""))
                                # 兼容多形态：顶层/metadata 内的 distance/certainty
                                dist = getattr(obj, "vector_distance", None)
                                if dist is None:
                                    dist = getattr(obj, "distance", None)
                                certainty = getattr(obj, "certainty", None)
                                meta = getattr(obj, "metadata", None)
                                if dist is None and meta is not None:
                                    try:
                                        dist = getattr(meta, "distance", None)
                                    except Exception:
                                        pass
                                    try:
                                        if dist is None and isinstance(meta, dict):
                                            dist = meta.get("distance")
                                    except Exception:
                                        pass
                                if certainty is None and meta is not None:
                                    try:
                                        certainty = getattr(meta, "certainty", None)
                                    except Exception:
                                        pass
                                    try:
                                        if certainty is None and isinstance(meta, dict):
                                            certainty = meta.get("certainty")
                                    except Exception:
                                        pass
                                sim: float
                                if dist is not None:
                                    try:
                                        d = float(dist)
                                        if d < 0.0:
                                            d = 0.0
                                        # v4 metadata.distance → similarity = 1 - distance
                                        sim = 1.0 - d
                                    except Exception:
                                        sim = 0.0
                                elif certainty is not None:
                                    try:
                                        sim = float(certainty)
                                    except Exception:
                                        sim = 0.0
                                else:
                                    sim = 0.0
                                if sim < 0.0:
                                    sim = 0.0
                                props = getattr(obj, "properties", {}) or {}
                                raw = props.get("text") if isinstance(props, dict) else None
                                # 收集调试项（仅首 10 条）
                                if len(debug_rows) < 10:
                                    debug_rows.append(
                                        {
                                            "id": oid,
                                            "dist": float(dist) if isinstance(dist, (int, float)) else dist,
                                            "certainty": float(certainty) if isinstance(certainty, (int, float)) else certainty,
                                            "sim": float(sim),
                                            "meta_type": type(meta).__name__ if meta is not None else None,
                                        }
                                    )
                                hits.append(
                                    SearchResult(
                                        id=oid,
                                        similarity_score=float(sim),
                                        metadata=props if isinstance(props, dict) else {},
                                        raw_content=raw if isinstance(raw, str) else None,
                                    )
                                )
                            except Exception:
                                continue
                        if debug_rows:
                            try:
                                LOGGER.info(
                                    "weaviate_search_text_v4_scores",
                                    extra={"class": self._class_name, "rows": debug_rows},
                                )
                            except Exception:
                                pass
                        LOGGER.info(
                            "weaviate_search_text_v4_end",
                            extra={"class": self._class_name, "hits": int(len(hits))},
                        )
                        return hits
                except Exception:
                    # Fallback to v3 GraphQL nearText
                    pass
                try:
                    client = self._ensure_client()
                    query_builder = getattr(getattr(client, "query", client), "get", None)
                    if callable(query_builder):
                        qb = query_builder(self._class_name, ["text", "_additional { id distance }"])
                        if hasattr(qb, "with_near_text"):
                            qb = qb.with_near_text({"concepts": [str(query.query_text)]})
                        if has_filter and hasattr(qb, "with_where"):
                            mapped = utils.map_filter_dsl(str(self._config.provider), query.metadata_filter)  # type: ignore[arg-type]
                            qb = qb.with_where(mapped)
                        if hasattr(qb, "with_limit"):
                            qb = qb.with_limit(int(query.top_k))
                        res = qb.do() if hasattr(qb, "do") else None
                        data = (
                            ((res or {}).get("data", {}).get("Get", {}).get(self._class_name, []))
                            if isinstance(res, dict)
                            else []
                        )
                        hits: List[SearchResult] = []
                        for item in data:
                            addi = item.get("_additional", {}) if isinstance(item, dict) else {}
                            oid = str(addi.get("id")) if addi.get("id") is not None else ""
                            try:
                                dist = float(addi.get("distance", 0.0))
                            except Exception:
                                dist = 0.0
                        if dist < 0.0:
                            dist = 0.0
                        sim = 1.0 / (1.0 + dist)
                        if sim < 0.0:
                            sim = 0.0
                            props = {k: v for k, v in item.items() if k != "_additional"}
                            raw = props.get("text") if isinstance(props, dict) else None
                            hits.append(
                                SearchResult(
                                    id=oid,
                                    similarity_score=float(sim),
                                    metadata=props if isinstance(props, dict) else {},
                                    raw_content=raw if isinstance(raw, str) else None,
                                )
                            )
                        LOGGER.info(
                            "weaviate_search_text_v3_end",
                            extra={"class": self._class_name, "hits": int(len(hits))},
                        )
                        return hits
                except Exception:
                    return []
        except Exception:
            # If text path errors, continue to vector path fallbacks.
            pass

        # 仅支持向量检索（文本检索/HYBRID 需在上游提供 embedding 或专用调用）
        if query.query_vector is None:
            return []

        col = self._ensure_collection()
        if col is None:
            return []

        # v4 Collections 查询优先
        try:
            query_api = getattr(col, "query", None)
            if query_api is not None and hasattr(query_api, "near_vector"):
                kwargs: Dict[str, Any] = {
                    "near_vector": list(query.query_vector),  # type: ignore[arg-type]
                    "limit": int(query.top_k),
                }
                # v4 Filters：尝试构建并传入；失败回退 v3 GraphQL
                if has_filter:
                    try:
                        v4_filters = self._build_v4_filters_from_dsl(query.metadata_filter or {})
                        # 兼容不同签名（filters / where）
                        try:
                            kwargs["filters"] = v4_filters
                        except Exception:
                            kwargs["where"] = v4_filters  # type: ignore[assignment]
                    except Exception:
                        # 回退到 v3
                        raise
                try:
                    vec_len = len(list(query.query_vector)) if query.query_vector is not None else 0
                except Exception:
                    vec_len = 0
                LOGGER.info(
                    "weaviate_search_v4_begin",
                    extra={
                        "class": self._class_name,
                        "top_k": int(query.top_k),
                        "vector_dim": int(vec_len),
                    },
                )
                # 暂不在 v4 路径传递过滤条件（GraphQL 映射与 v4 Filter 对象不兼容，避免回退）
                # 依次尝试两种返回属性参数名；若均失败则退回默认调用
                res = None
                # 准备 return_metadata 变体以请求 distance
                meta_variants: List[Any] = []
                try:  # v4 首选类型
                    from weaviate.collections.classes.grpc import MetadataQuery as _MQ  # type: ignore

                    meta_variants.append(_MQ(distance=True))
                except Exception:
                    try:  # 早期命名空间
                        from weaviate.classes.query import MetadataQuery as _MQ2  # type: ignore

                        meta_variants.append(_MQ2(distance=True))
                    except Exception:
                        pass
                # 容错回退
                meta_variants.extend([{"distance": True}, ["distance"]])

                for key in ("return_properties", "properties"):
                    try:
                        for meta_key in ("return_metadata", "metadata"):
                            for mv in meta_variants:
                                tmp = dict(kwargs)
                                tmp[key] = ["text"]
                                tmp[meta_key] = mv
                                try:
                                    res = query_api.near_vector(**tmp)
                                    raise StopIteration
                                except Exception:
                                    continue
                        # 若所有 metadata 形态均失败，仅传 properties
                        if res is None:
                            tmp = dict(kwargs)
                            tmp[key] = ["text"]
                            res = query_api.near_vector(**tmp)
                            raise StopIteration
                    except Exception:
                        res = None
                        continue
                    except StopIteration:
                        pass
                if res is None:
                    res = query_api.near_vector(**kwargs)
                objects = getattr(res, "objects", [])
                hits: List[SearchResult] = []
                debug_rows: List[Dict[str, Any]] = []
                for obj in objects or []:
                    try:
                        oid = str(getattr(obj, "uuid", None) or getattr(obj, "id", ""))
                        # 兼容多形态：顶层/metadata 内的 distance/certainty
                        dist = getattr(obj, "vector_distance", None)
                        if dist is None:
                            dist = getattr(obj, "distance", None)
                        certainty = getattr(obj, "certainty", None)
                        meta = getattr(obj, "metadata", None)
                        if dist is None and meta is not None:
                            try:
                                dist = getattr(meta, "distance", None)
                            except Exception:
                                pass
                            try:
                                if dist is None and isinstance(meta, dict):
                                    dist = meta.get("distance")
                            except Exception:
                                pass
                        if certainty is None and meta is not None:
                            try:
                                certainty = getattr(meta, "certainty", None)
                            except Exception:
                                pass
                            try:
                                if certainty is None and isinstance(meta, dict):
                                    certainty = meta.get("certainty")
                            except Exception:
                                pass
                        sim: float
                        if dist is not None:
                            try:
                                d = float(dist)
                                if d < 0.0:
                                    d = 0.0
                                # v4 metadata.distance → similarity = 1 - distance
                                sim = 1.0 - d
                            except Exception:
                                sim = 0.0
                        elif certainty is not None:
                            try:
                                sim = float(certainty)
                            except Exception:
                                sim = 0.0
                        else:
                            # 若服务端未返回任何相似性信息，避免误导性 1.0，使用 0.0 作为保守值
                            sim = 0.0
                        # ReLU: ensure non-negative
                        if sim < 0.0:
                            sim = 0.0
                        props = getattr(obj, "properties", {}) or {}
                        raw = props.get("text") if isinstance(props, dict) else None
                        # 收集调试项（仅首 10 条）
                        if len(debug_rows) < 10:
                            debug_rows.append(
                                {
                                    "id": oid,
                                    "dist": float(dist) if isinstance(dist, (int, float)) else dist,
                                    "certainty": float(certainty) if isinstance(certainty, (int, float)) else certainty,
                                    "sim": float(sim),
                                    "meta_type": type(meta).__name__ if meta is not None else None,
                                }
                            )
                        hits.append(
                            SearchResult(
                                id=oid,
                                similarity_score=float(sim),
                                metadata=props if isinstance(props, dict) else {},
                                raw_content=raw if isinstance(raw, str) else None,
                            )
                        )
                    except Exception:
                        continue
                if debug_rows:
                    try:
                        LOGGER.info(
                            "weaviate_search_v4_scores",
                            extra={"class": self._class_name, "rows": debug_rows},
                        )
                    except Exception:
                        pass
                try:
                    num_with_text = sum(1 for h in hits if h.raw_content is not None)
                except Exception:
                    num_with_text = 0
                LOGGER.info(
                    "weaviate_search_v4_end",
                    extra={
                        "class": self._class_name,
                        "hits": int(len(hits)),
                        "hits_with_text": int(num_with_text),
                    },
                )
                return hits
        except Exception:
            # 回退到 v3 GraphQL
            pass

        # v3 GraphQL 回退
        try:
            client = self._ensure_client()
            query_builder = getattr(getattr(client, "query", client), "get", None)
            if callable(query_builder):
                # 字段：返回 text + _additional{id distance}
                qb = query_builder(self._class_name, ["text", "_additional { id distance }"])
                near = {"vector": list(query.query_vector)}
                if hasattr(qb, "with_near_vector"):
                    qb = qb.with_near_vector(near)
                if isinstance(query.metadata_filter, dict) and hasattr(qb, "with_where"):
                    mapped = utils.map_filter_dsl(str(self._config.provider), query.metadata_filter)
                    qb = qb.with_where(mapped)
                if hasattr(qb, "with_limit"):
                    qb = qb.with_limit(int(query.top_k))
                LOGGER.info(
                    "weaviate_search_v3_begin",
                    extra={"class": self._class_name, "top_k": int(query.top_k)},
                )
                res = qb.do() if hasattr(qb, "do") else None
                data = (
                    ((res or {}).get("data", {}).get("Get", {}).get(self._class_name, []))
                    if isinstance(res, dict)
                    else []
                )
                hits: List[SearchResult] = []
                for item in data:
                    addi = item.get("_additional", {}) if isinstance(item, dict) else {}
                    oid = str(addi.get("id")) if addi.get("id") is not None else ""
                    try:
                        dist = float(addi.get("distance", 0.0))
                    except Exception:
                        dist = 0.0
                    if dist < 0.0:
                        dist = 0.0
                    sim = 1.0 / (1.0 + dist)
                    if sim < 0.0:
                        sim = 0.0
                    props = {k: v for k, v in item.items() if k != "_additional"}
                    raw = props.get("text") if isinstance(props, dict) else None
                    hits.append(
                        SearchResult(
                            id=oid,
                            similarity_score=float(sim),
                            metadata=props if isinstance(props, dict) else {},
                            raw_content=raw if isinstance(raw, str) else None,
                        )
                    )
                try:
                    num_with_text = sum(1 for h in hits if h.raw_content is not None)
                except Exception:
                    num_with_text = 0
                LOGGER.info(
                    "weaviate_search_v3_end",
                    extra={
                        "class": self._class_name,
                        "hits": int(len(hits)),
                        "hits_with_text": int(num_with_text),
                    },
                )
                return hits
        except Exception:
            return []
        return []

    def ttl_cleanup(self) -> int:  # type: ignore[override]
        ttl_cfg = getattr(self._config, "ttl", None)
        if ttl_cfg is None or not getattr(ttl_cfg, "enabled", False):
            return 0
        if not self._using_real_backend():
            return 0
        try:
            import time as _t

            field = getattr(ttl_cfg, "field", None) or "expire_at_ts"
            now_ms = int(_t.time() * 1000)
            # 利用统一 DSL → where 映射执行删除
            dsl = {"field": str(field), "op": "lte", "value": now_ms}
            deleted = int(self.delete_by_filter(dsl))
            LOGGER.info(
                "weaviate_ttl_cleanup",
                extra={"class": self._class_name, "field": str(field), "deleted": int(deleted)},
            )
            return deleted
        except Exception:
            return 0

    def stats(self) -> Stats:  # type: ignore[override]
        if not self._using_real_backend():
            return super().stats()
        try:
            col = self._ensure_collection()
            from time import time

            start = time()
            # v4 aggregate.over_all(total_count)
            try:
                aggregate_api = getattr(col, "aggregate", None)
                if aggregate_api is not None and hasattr(aggregate_api, "over_all"):
                    agg_res = aggregate_api.over_all(total_count=True)
                    total = int(getattr(agg_res, "total_count", 0) or 0)
                    elapsed_ms = int((time() - start) * 1000)
                    stats = Stats(
                        vectors=total,
                        index_size_bytes=None,
                        elapsed_ms=elapsed_ms,
                        provider=str(self._config.provider),
                    )
                    LOGGER.info(
                        "weaviate_stats",
                        extra={
                            "class": self._class_name,
                            "vectors": int(stats.vectors),
                            "elapsed_ms": int(stats.elapsed_ms or 0),
                            "path": "v4",
                        },
                    )
                    return stats
            except Exception:
                pass
            # v3 GraphQL 聚合回退
            try:
                client = self._ensure_client()
                agg_builder = getattr(getattr(client, "query", client), "aggregate", None)
                if callable(agg_builder):
                    qb = agg_builder(self._class_name)
                    if hasattr(qb, "with_meta_count"):
                        qb = qb.with_meta_count()
                    res = qb.do() if hasattr(qb, "do") else None
                    total = 0
                    if isinstance(res, dict):
                        agg = (res.get("data", {}).get("Aggregate", {}).get(self._class_name, []))
                        if isinstance(agg, list) and agg:
                            meta = agg[0].get("meta", {})
                            if isinstance(meta, dict) and meta.get("count") is not None:
                                total = int(meta.get("count"))
                    elapsed_ms = int((time() - start) * 1000)
                    stats = Stats(
                        vectors=total,
                        index_size_bytes=None,
                        elapsed_ms=elapsed_ms,
                        provider=str(self._config.provider),
                    )
                    LOGGER.info(
                        "weaviate_stats",
                        extra={
                            "class": self._class_name,
                            "vectors": int(stats.vectors),
                            "elapsed_ms": int(stats.elapsed_ms or 0),
                            "path": "v3",
                        },
                    )
                    return stats
            except Exception:
                return super().stats()
        except Exception:
            return super().stats()
        return super().stats()

    def close(self) -> None:  # type: ignore[override]
        # v4 客户端提供 close；容错调用
        try:
            if self._client is not None and hasattr(self._client, "close"):
                self._client.close()
        except Exception:
            pass
        finally:
            self._client = None
            self._collection = None
        return None


__all__ = ["WeaviateAdapter"]

