# Chroma 使用手册参考（面向《概要与架构设计.md》）

本文结合 ChromaDB 官方文档（参考 chromadb>=0.5.x）与《概要与架构设计.md》中的统一接口与能力清单，给出在 Chroma 提供端到端能力的落地用法与注意事项，涵盖安装、初始化、集合管理、写入/检索/删除、过滤与 TTL、统计与可观测性、混合检索（关键词回退）、错误与重试、配置示例、HTTP 服务映射与常见问题排障。

—— 如果你遵循《概要与架构设计.md》的统一接口，此文档可作为 Chroma 适配层实现与运维的“对照表 + 实操指南”。

## 1. 版本与安装

- 适用版本：chromadb>=0.5.0（本文以 0.5.x 为参考基线）。
- 推荐环境：Python >=3.9。

```bash
pip install chromadb>=0.5.0
# 可选：如需本地生成向量
pip install sentence-transformers>=2.2.2
```

客户端形态：
- PersistentClient（本地嵌入式持久化，DuckDB/HNSW，适合开发/单机）
- HttpClient（远程服务，适合多进程/容器化/集中式服务）

## 2. 快速开始：客户端与集合

```python
import time
import chromadb
from chromadb.utils import embedding_functions

# 方式 A：本地持久化（推荐开发/单机）
client = chromadb.PersistentClient(path="./chroma-data")

# 方式 B：HTTP 客户端（远程服务）
# client = chromadb.HttpClient(host="localhost", port=8000, ssl=False, headers={"x-api-key": "<token>"})
# 使用 HttpClient 前需先启动 Chroma Server，例如：
#   chroma run --host 0.0.0.0 --port 8000
#   注：服务端数据目录配置因版本而异（ENV/启动参数），建议指向持久路径（如 ./chroma-data）
# 选择嵌入（如由框架统一提供，亦可不在 Chroma 侧配置 embedding_function）
embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 创建或打开集合（collection）
collection = client.get_or_create_collection(
    name="demo_collection",
    embedding_function=None  # 若由上层生成向量，这里置为 None；否则可传 embedder
)

# 写入（文本+元数据；向量由上层生成或交给 collection 的 embedding_function）
ids = ["1", "2"]
docs = ["什么是人工智能？", "深度学习简介"]
metas = [{"lang": "zh"}, {"lang": "zh"}]

collection.upsert(ids=ids, documents=docs, metadatas=metas)

# 检索（基于文本；若未配置 embedding_function，应传 query_embeddings）
results = collection.query(query_texts=["AI 定义"], n_results=5, include=["distances", "metadatas", "documents"]) 
print(results["ids"], results["distances"])  # 返回结构见第 6 节
```

要点：
- Chroma 的“索引”对应《概要》中 `collection` 概念；无 `namespace` 概念。
- 若不在 Chroma 侧配置 `embedding_function`，应由适配层先生成向量，再通过 `upsert(..., embeddings=[...])` 与 `query(..., query_embeddings=[...])` 直接传入。

## 3. 与统一接口的映射

| 统一接口（《概要》） | Chroma API | 说明 |
|---|---|---|
| initialize() | 创建客户端（PersistentClient/HttpClient） | 可调用 `client.heartbeat()`/`client.get_version()` 验连 |
| create_or_open_index() | `client.get_or_create_collection(name, ...)` | 集合等价于索引 |
| drop_index() | `client.delete_collection(name)` | 谨慎操作，删除整个集合 |
| optimize_index() | 无显式操作 | 一般无需手动优化（HNSW/持久化由引擎管理） |
| upsert(records) | `collection.upsert(...)` | 幂等写入；支持 `documents` 或 `embeddings` |
| upsert_texts(ids,texts,...) | `collection.upsert(ids, documents, ...)` | 如需向量，由上层统一嵌入后走 `embeddings` |
| delete(ids) | `collection.delete(ids=...)` | 返回删除计数（适配层统计） |
| delete_by_filter(filter) | `collection.delete(where=...)` | 见第 5 节过滤 DSL |
| search(query) | `collection.query(...)` | 支持 `query_embeddings` 或 `query_texts`，配合 `where/where_document` |
| ttl_cleanup() | `collection.delete(where=...)` | 以 `expire_at_ts<=now` 为条件清理 |
| stats() | `collection.count()` | 可补充 `client.heartbeat()`、版本信息 |
| close() | 无显式 | Python 进程结束或对象释放即可 |

## 4. 过滤与 DSL 映射（where/where_document）

Chroma 支持在 `query/get/delete` 中使用 `where` 对元数据过滤（推荐的基本操作符子集）：
- 逻辑：`$and`, `$or`
- 比较：`$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`

文档过滤：`where_document={"$contains": "子串"}` 做简单关键词包含匹配。

注意：
- `$contains` 为简单子串匹配；不支持正则、前缀匹配、分词/词法级检索，不能替代 BM25。
- 默认区分大小写（case-sensitive），官方不做文本归一化/分词。
- 大小写与标点归一化需由调用方负责（建议在适配层统一 lower/去标点）。
- 对复杂文本过滤，建议采用“向量候选集 + 本地关键词二次打分”。

示例：
```python
# 元数据过滤：lang=zh 且 score>=0.8
where = {"$and": [{"lang": {"$eq": "zh"}}, {"score": {"$gte": 0.8}}]}

hits = collection.query(
    query_embeddings=[q_vec],
    n_results=10,
    where=where,
    include=["distances", "metadatas", "documents"]
)

# 文档子串匹配（轻量关键词）
hits2 = collection.query(
    query_embeddings=[q_vec],
    n_results=10,
    where_document={"$contains": "深度学习"}
)
```

与《概要》附录 B 的统一 DSL 对齐建议：
- 可直接将 `and/or/eq/ne/gt/gte/lt/lte/in` 映射为 Chroma 的 `$and/$or/$op` 结构；`prefix/contains` 中 `contains` 可映射到 `where_document.$contains`，`prefix` 建议在候选集上本地回退。

## 5. 写入与更新（add/upsert/update）

Chroma 常用写入 API：
- `add(...)`：仅新增，`ids` 已存在会报错；
- `update(...)`：仅更新已存在的 `ids`；
- `upsert(...)`：存在则更新，不存在则新增（推荐与《概要》幂等语义对齐）。

补充说明：
- `update(...)` 仅对已存在的 `id` 生效；若 `id` 不存在将抛错或返回空更新（不同 SDK 小版本行为可能差异）。
- 返回结构依赖 SDK 版本，建议在适配层标准化为 `inserted/updated/failed` 统计并记录失败明细。

字段规则：
- `ids`: List[str]
- `documents`: List[str]（可选）
- `embeddings`: List[List[float]]（可选）
- `metadatas`: List[Dict[str, Any]]（可选）

示例（外部向量直写，维度需与集合一致）：
```python
vectors = embedder(["什么是人工智能？", "深度学习简介"])  # 来自上层嵌入提供者
collection.upsert(ids=["1", "2"], embeddings=vectors, metadatas=[{"lang": "zh"}, {"lang": "zh"}])
```

批量建议：
- 每批 64~256 条，结合本机/服务端资源与 QPS 目标按需调优。
- 对于 HttpClient，建议在适配层做并发控制与重试（指数退避）。

## 6. 检索与返回结构

核心 API：`collection.query(...)`

关键参数：
- `query_embeddings` 或 `query_texts`
- `n_results`：返回 TopK
- `where` / `where_document`
- `include`：`["distances", "metadatas", "documents", "embeddings"]`

返回结构（示意）：
```python
res = collection.query(query_embeddings=[q_vec], n_results=5, include=["distances","metadatas","documents"]) 
# res: {
#   "ids": [["1","2",...]],
#   "distances": [[0.08, 0.12, ...]],  # 默认余弦距离（数值越小越相似）
#   "metadatas": [[{"lang":"zh"}, ...]],
#   "documents": [["...", "..."]]
# }
```

距离度量：Chroma 默认以余弦度量（cosine）组织索引；统一接口中的 `distance` 字段在 Chroma 侧无需显式设置（适配层兼容即可）。

注意：小版本可能调整字段结构或 `include` 默认项。建议在适配层使用强类型解析并通过单元测试锁定返回契约。

## 7. 混合检索（语义 + 关键词）

Chroma 不原生提供 BM25 排序；建议采用“向量近邻初筛 + 本地关键词二次打分”的回退策略，与《概要》6.3/附录 E 对齐：

```python
from collections import Counter

def rerank_with_keywords(candidates, query_tokens, alpha=0.7, beta=0.3):
    def bm25_like(text):
        # 轻量示意：用 tf 计分；生产可接入 BM25 模块
        tokens = text.lower().split()
        bag = Counter(tokens)
        return sum(bag.get(t, 0) for t in query_tokens)

    reranked = []
    for id_, sim_dist, doc in candidates:  # dist 越小越相似
        sim = 1.0 - sim_dist  # 将距离转相似度（示意）
        kw = bm25_like(doc)
        score = alpha * sim + beta * kw
        reranked.append((id_, score))
    return sorted(reranked, key=lambda x: x[1], reverse=True)

# 流程：先取候选，再重排
raw = collection.query(query_embeddings=[q_vec], n_results=200, include=["distances","documents"]) 
cands = list(zip(raw["ids"][0], raw["distances"][0], raw["documents"][0]))
final = rerank_with_keywords(cands, query_tokens=["ai", "定义"])[:10]
```

建议：
- `candidate_k >= top_k`（如 200:10）以保证二次打分空间。
- 若不需关键词，可直接返回向量相似度结果。

## 8. 删除与 TTL 清理

按 ID 删除：
```python
collection.delete(ids=["1", "2"])  # 返回值为摘要；适配层统计影响条数
```

说明：不同版本 SDK 的返回结构可能略有差异，常见为返回被删除 `ids` 列表或包含摘要字段。建议以返回体中的 `ids` 长度作为影响条数的默认统计口径，并保持与日志/指标一致。

```python
res = collection.delete(ids=["1","2"])
# 例如：{"ids": ["1","2"]} 或 {"ids": ["1"], "error": "..."}
affected = len(res.get("ids", []))
```

按过滤删除（TTL）：
```python
import time
now_ms = int(time.time() * 1000)
deleted_summary = collection.delete(where={"expire_at_ts": {"$lte": now_ms}})
```

TTL 策略：
- 在元数据中维护 `expire_at_ts`（毫秒）。
- 定时任务周期执行 `delete(where=...)`；无法服务端 TTL 的场景由适配层实现（与《概要》6.4/附录 N 一致）。

## 9. 统计与健康检查

```python
total = collection.count()         # 向量条数
hb = client.heartbeat()            # 心跳（HTTP 模式更有意义）
version = getattr(client, "get_version", lambda: "unknown")()  # 有些版本提供 get_version
```

说明：
- Chroma 未直接暴露“索引字节大小”；适配层可仅回传 `vectors` 与操作耗时等基础统计。

## 10. 错误处理与重试建议

- 可恢复错误（网络抖动、HTTP 5xx）：适配层按《概要》退避重试（如 100ms→300ms→1s→3s）。
- 不可恢复错误：
  - 维度不匹配（上层校验并落失败备份）
  - `add` 重复 ID（改用 `upsert` 或切分为 `update`/`add`）
  - 过滤语法错误（清洗/扁平化元数据）
- HttpClient 连接失败：检查 `host/port/ssl` 与服务端运行状态；记录 `trace_id` 与请求参数摘要。

## 11. 配置模板（YAML）与 ENV 建议

本地持久化：
```yaml
provider: chroma
index_name: demo
collection: demo_collection
distance: cosine
embedding:
  model_name: sentence-transformers/all-MiniLM-L6-v2
chroma:
  persist_path: ./chroma-data
```

说明：在 Chroma 侧距离度量不可配置，固定为余弦；`distance` 字段仅用于与统一接口/其他 Provider 配置对齐，不影响 Chroma 实际行为。

HTTP 模式：
```yaml
provider: chroma
index_name: demo
collection: demo_collection
distance: cosine
embedding:
  model_name: sentence-transformers/all-MiniLM-L6-v2
chroma:
  host: 127.0.0.1
  port: 8000
  ssl: false
```

说明：使用 HTTP 客户端前需先启动 Chroma Server（如 `chroma run --host 0.0.0.0 --port 8000`），并确保网络连通与防火墙放行。

ENV 约定（可选）：`CHROMA_HOST`, `CHROMA_PORT`, `CHROMA_SSL`, `CHROMA_PERSIST_PATH`。

## 12. 与 HTTP 服务映射（可选 FastAPI）

将《概要》附录 A 的端点映射到 Chroma：
- POST /initialize → 创建客户端并 `get_or_create_collection`
- POST /upsert → 调用 `collection.upsert`
- POST /search → 调用 `collection.query`（必要时执行混合重排）
- POST /delete → `collection.delete(ids=...)` 或 `delete(where=...)`
- POST /index/create|drop|optimize → `get_or_create_collection` / `delete_collection` /（optimize 无操作）
- POST /ttl/cleanup → `delete(where=...)`
- GET /stats → `collection.count()` + `heartbeat`

FastAPI 路由核心（示意）：
```python
from fastapi import APIRouter
router = APIRouter()

@router.post("/upsert")
def upsert(req: UpsertRequest):
    collection.upsert(ids=[i.id for i in req.items],
                      documents=[i.text for i in req.items if i.text is not None] or None,
                      embeddings=[i.vector for i in req.items if i.vector is not None] or None,
                      metadatas=[i.metadata for i in req.items] if any(i.metadata for i in req.items) else None)
    return {"code": 0, "message": "ok"}
```

## 13. 兼容性与限制清单（Chroma 侧）

- 无 `namespace` 概念；以 `collection` 作为命名与隔离单元。
- 元数据过滤支持基本逻辑/比较操作；复杂 `prefix/contains` 限制较多，`contains` 仅支持文档子串。
- 嵌入维度：集合中的向量维度应一致（首次写入后应保持稳定）。
- 关键词检索需在适配层回退（BM25/倒排可选）。
- 并发写入在本地持久化模式下受限于宿主 IO；HTTP 模式下受远端配额与 QPS 限制。

## 14. 性能建议

- 写入：批量 64~256，适度并发（4~16）更优。
- 检索：`candidate_k` 200~1000（若需混合重排），`top_k` 5~50。
- 嵌入：提前预热模型，`device=auto`，长文本可截断/归一化。
- 监控：统计 P95、错误率、重试次数与向量总数，结合 `trace_id` 排障。

## 15. 常见问题（FAQ）

- 使用 `query_texts` 报嵌入相关错误：未给 collection 配置 `embedding_function` 且上层未提供 `query_embeddings`。解决：启用上层嵌入或为集合配置嵌入函数。
- `add` 提示重复 `id`：使用 `upsert`（幂等）或改用 `update`。
- 维度不匹配：校验 `len(embedding) == dimension`；保持集合内维度一致。
- 过滤无效：检查 `where` 操作符拼写、类型（字符串/数值/布尔），或回退到候选集上的本地过滤。
- HTTP 连接失败：确认服务端监听地址/端口/SSL；检查容器网络与防火墙。

## 16. API 速查（精选）

```python
# 客户端
chromadb.PersistentClient(path)
chromadb.HttpClient(host, port, ssl=False, headers=None)

# 集合管理
client.get_or_create_collection(name, embedding_function=None, metadata=None)
client.get_collection(name)
client.list_collections()
client.delete_collection(name)

# 数据操作
collection.add(ids, documents=None, embeddings=None, metadatas=None)
collection.update(ids, documents=None, embeddings=None, metadatas=None)
collection.upsert(ids, documents=None, embeddings=None, metadatas=None)
collection.delete(ids=None, where=None)
collection.count()
collection.peek(limit=10)
collection.get(ids=None, where=None, limit=None, include=None)
collection.query(query_embeddings=None, query_texts=None, n_results=10, where=None, where_document=None, include=None)
```

— 完 —


