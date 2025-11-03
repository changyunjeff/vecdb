# Pinecone 使用手册参考（面向《概要与架构设计.md》）

本文结合 Pinecone 官方客户端（参考 pinecone-client>=5.x）与《概要与架构设计.md》的统一接口与能力清单，给出在 Pinecone 的端到端实现用法与注意事项，涵盖安装、初始化、索引/命名空间、写入/检索/删除、过滤与 TTL、统计与可观测性、混合检索（关键词回退）、错误与重试、配置示例、HTTP 服务映射与常见问题排障。

—— 如果你遵循《概要与架构设计.md》的统一接口，此文档可作为 Pinecone 适配层实现与运维的“对照表 + 实操指南”。

## 1. 版本与安装

- 适用版本：pinecone-client>=5.0.0（本文以 5.x 为参考基线）。
- 推荐环境：Python >=3.9。

```bash
pip install 'pinecone-client>=5.0.0'
# 可选：如需本地生成向量
pip install 'sentence-transformers>=2.2.2'
```

客户端形态：
- Python SDK（本文主要说明）
- 远程托管服务（Serverless 或 Dedicated/pods），通过 API Key 与区域配置访问

## 2. 快速开始：客户端、索引与命名空间

```python
import os
import time
from pinecone import Pinecone, ServerlessSpec

# 环境变量方式注入 API Key（推荐）
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])  # 不要将密钥写入代码或日志

# 创建索引（Serverless 示例）—— 首次需要指定维度与度量，后续不可更改
index_name = "demo-index"
dimension = 384

if index_name not in [x.name for x in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=dimension,
        metric="cosine",  # cosine | euclidean | dotproduct
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    # 等待就绪（简化示例）
    while not pc.describe_index(index_name).status["ready"]:
        time.sleep(1)

# 获取索引句柄
index = pc.Index(index_name)

# 命名空间（可选，不传默认为空命名空间）
namespace = "default"

# 上层统一嵌入生成向量（也可外部提供）
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
vecs = model.encode(["什么是人工智能？", "深度学习简介"], normalize_embeddings=True).tolist()

# 写入（upsert 幂等）
index.upsert(
    vectors=[
        {"id": "1", "values": vecs[0], "metadata": {"lang": "zh"}},
        {"id": "2", "values": vecs[1], "metadata": {"lang": "zh"}},
    ],
    namespace=namespace,
)

# 检索（向量查询）
q = model.encode(["AI 定义"], normalize_embeddings=True)[0].tolist()
res = index.query(
    vector=q,
    top_k=5,
    namespace=namespace,
    filter={"lang": {"$eq": "zh"}},
    include_metadata=True,
)
for m in res.get("matches", []):
    print(m["id"], m["score"])  # 余弦相似度（分值越大越相似）
```

要点：
- Pinecone 的“索引 index”在创建时固定 `dimension` 与 `metric`；如需变更，需新建索引并迁移。
- 命名空间 `namespace` 是逻辑分区，适用于多租户或环境隔离；所有写入/检索/删除均可带 `namespace`。
- 统一接口中的 `distance` 映射到 Pinecone 的 `metric`（`cosine`/`euclidean`/`dotproduct`）。
 - 当 `distance=dot` 时，内部应映射为 `metric="dotproduct"`。

## 3. 与统一接口的映射

| 统一接口（《概要》） | Pinecone API | 说明 |
|---|---|---|
| initialize() | `Pinecone(api_key)` | 通过 ENV 注入密钥，校验连通可调用 `pc.list_indexes()` |
| create_or_open_index() | `pc.create_index(...)` + `pc.Index(name)` | 首次创建；存在则直接 `Index(name)` |
| drop_index() | `pc.delete_index(name)` | 删除索引，谨慎操作 |
| optimize_index() | 无显式优化 | 可通过扩缩容/规格（pods 形态）实现性能维护 |
| upsert(records) | `index.upsert(vectors=[...], namespace=...)` | 幂等写入；维度需完全匹配 |
| upsert_texts(...) | 上层先嵌入再 `upsert` | Pinecone 不负责文本嵌入 |
| delete(ids) | `index.delete(ids=[...], namespace=...)` | 返回摘要；适配层统计影响条数 |
| delete_by_filter(filter) | `index.delete(filter=..., namespace=...)` | 用过滤条件批量删除（含 TTL） |
| search(query) | `index.query(vector=..., top_k=..., filter=..., namespace=...)` | 可选 `include_metadata/values` |
| ttl_cleanup() | `index.delete(filter=...)` | 以 `expire_at_ts<=now` 条件清理 |
| stats() | `index.describe_index_stats()` | 返回向量数等统计；可结合 `pc.describe_index(name)` |
| close() | 无显式 | SDK 资源由运行时托管 |

## 4. 过滤与统一 DSL 映射

Pinecone 支持在 `query` 和 `delete` 中使用 `filter` 对元数据过滤：
- 逻辑：`$and`, `$or`（嵌套）
- 比较：`$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`, `$exists`

注意：
- 不支持 `prefix`、正则或全文关键词匹配；`contains` 语义不支持。此类能力应回退到“向量候选集上的本地关键词二次打分”（见第 7 节）。
- 元数据需为扁平结构（`object` 不支持嵌套复杂结构）。在进入适配器前建议做扁平化与类型约束（与《概要》一致）。

统一 DSL（《概要·附录 B》）映射建议：
- `and/or/eq/ne/gt/gte/lt/lte/in` → 直接映射为 Pinecone `filter` 运算。
- `exists` → 对应 `$exists: true/false`。
- `prefix/contains` → 回退本地：先向量近邻初筛，再在候选集上执行关键词匹配与重排。

示例：
```python
# 过滤：lang=zh 且 score>=0.8
p_filter = {"$and": [{"lang": {"$eq": "zh"}}, {"score": {"$gte": 0.8}}]}
res = index.query(vector=q, top_k=10, filter=p_filter, namespace=namespace)
```

## 5. 写入与更新（upsert）

Pinecone 常用数据写入 API：
- `upsert(vectors=[...], namespace=...)`：存在则更新，不存在则新增（幂等，推荐）。

字段规则：
- `vectors`: `List[Dict]`，元素形如 `{id: str, values: List[float], metadata: Dict[str, Any]}`
- `namespace`: `str | None`

示例（外部向量直写，维度需与索引一致）：
```python
vectors = [
    {"id": "1", "values": vecs[0], "metadata": {"lang": "zh"}},
    {"id": "2", "values": vecs[1], "metadata": {"lang": "zh"}},
]
index.upsert(vectors=vectors, namespace=namespace)
```

批量建议：
- 每批 64~256 条，并发 4~16，结合配额/QPS 与延迟目标调优。
- 网络失败等可恢复错误由适配层负责重试（指数退避）。

维度校验：
- `len(values) == dimension`，不匹配应在适配层快速失败并落地失败备份（与《概要》一致）。

## 6. 检索与返回结构

核心 API：`index.query(...)`

关键参数：
- `vector` 或 `id`（基于已存向量的相似检索）
- `top_k`：返回 TopK
- `namespace` / `filter`
- `include_metadata`, `include_values`

返回结构（示意）：
```python
res = index.query(vector=q, top_k=5, namespace=namespace, include_metadata=True)
# res: {
#   "matches": [
#       {"id": "1", "score": 0.87, "metadata": {"lang": "zh"}},
#       ...
#   ],
#   "namespace": "default"
# }
```

分值语义：
- `cosine` 度量下的 `score` 为相似度（越大越相似）。
- 统一接口中的 `similarity_score` 可直接使用该分值。
 - `euclidean` 度量下的 `score` 为距离（越小越近）；如需与统一 `similarity_score` 同向，可做归一化（如 min-max）或取负后再参与线性加权。
 - `dotproduct` 度量下的 `score` 为点积（越大越相似）。

示例：按已存向量的 id 进行查询

```python
res = index.query(id="1", top_k=5, namespace=namespace, include_metadata=True)
```

## 7. 混合检索（语义 + 关键词）

Pinecone 不原生提供 BM25 排序或全文检索；建议采用“向量近邻初筛 + 本地关键词二次打分”的回退策略，与《概要》6.3/附录 E 对齐：

```python
from collections import Counter

def rerank_with_keywords(candidates, query_tokens, alpha=0.7, beta=0.3):
    def kw_score(text):
        tokens = text.lower().split()
        bag = Counter(tokens)
        return sum(bag.get(t, 0) for t in query_tokens)

    reranked = []
    for m in candidates:  # m: {id, score(sim), metadata, ...}
        sim = m.get("score", 0.0)
        doc = (m.get("metadata") or {}).get("text", "")  # 需上层缓存/存储原文
        score = alpha * sim + beta * kw_score(doc)
        reranked.append((m["id"], score))
    return sorted(reranked, key=lambda x: x[1], reverse=True)

# 流程示意：
raw = index.query(vector=q, top_k=200, namespace=namespace, include_metadata=True)
cands = raw.get("matches", [])
final = rerank_with_keywords(cands, query_tokens=["ai", "定义"])[:10]
```

建议：
- `candidate_k >= top_k`（如 200:10），以保证二次打分空间。
- 若不需关键词，可直接返回向量相似度结果。

## 8. 删除与 TTL 清理

按 ID 删除：
```python
index.delete(ids=["1", "2"], namespace=namespace)
```

按过滤删除（TTL）：
```python
import time
now_ms = int(time.time() * 1000)
index.delete(filter={"expire_at_ts": {"$lte": now_ms}}, namespace=namespace)
```

说明：
- Pinecone 不提供服务端 TTL；需通过元数据维护 `expire_at_ts` 并由框架周期触发删除（与《概要》一致）。

清空命名空间（谨慎）：

```python
index.delete(delete_all=True, namespace=namespace)
```

## 9. 统计与健康检查

```python
stats = index.describe_index_stats()
# 常见字段：{
#   "namespaces": {"default": {"vector_count": 123}},
#   "total_vector_count": 123,
#   "dimension": 384
# }

desc = pc.describe_index(index_name)   # 状态/规格、是否 ready
ready = desc.status["ready"]
```

说明：
- Pinecone 不直接暴露“索引字节大小”；适配层可仅回传向量总数、操作耗时与基础统计（与《概要》一致）。

## 10. 错误处理与重试建议

- 可恢复错误（网络抖动、5xx）：按《概要》退避重试（如 100ms→300ms→1s→3s）。
- 不可恢复错误：
  - 维度不匹配（在写入前校验并进入失败备份）
  - 过滤语法/类型错误（预清洗与扁平化）
  - 索引未就绪/不存在（先 `describe_index`/`list_indexes` 校验与创建）
- 限流与配额：遵循账户/索引级限制；监控 QPS/延迟并调小并发或批量。

## 11. 配置模板（YAML）与 ENV 建议

最小本地配置（通过统一配置适配）：
```yaml
provider: pinecone
index_name: demo-index
namespace: default
distance: cosine  # 对应 metric；'dot' 将映射为 'dotproduct'
embedding:
  model_name: sentence-transformers/all-MiniLM-L6-v2
pinecone:
  cloud: aws
  region: us-east-1
```

说明：
- 初次创建索引需指定 `dimension`（来自 `embedding.dimension` 或模型推断）；适配层在 `create_index` 时带上。
- 运行时通过 ENV 注入 API Key：`PINECONE_API_KEY`。
- 配置项 `distance` 支持 `cosine`/`euclidean`/`dot`；其中 `dot` 将被映射为 Pinecone 的 `metric="dotproduct"`（与官方参数名一致）。

HTTP 模式（服务端无感，SDK 直连托管服务）：
```yaml
provider: pinecone
index_name: demo-index
namespace: default
distance: cosine  # 对应 metric；'dot' 将映射为 'dotproduct'
embedding:
  model_name: sentence-transformers/all-MiniLM-L6-v2
limits:
  max_qps: 100
timeouts:
  connect_ms: 2000
  read_ms: 5000
```

ENV 约定：`PINECONE_API_KEY`（必需），以及按需区域/云提供商在创建索引时指定。

扩展配置字段（限流/超时/大小校验，与《概要》对齐）：
```yaml
limits:
  max_qps: 100
  provider:
    pinecone: {max_qps: 100, max_concurrency: 16}
timeouts:
  connect_ms: 2000
  read_ms: 5000
size_limits:
  http_body_mb: 10
  metadata_kb: 32
  upsert_batch_max: 1000
validation:
  require_dimension_match: true
```

## 12. 与 HTTP 服务映射（可选 FastAPI）

将《概要·附录 A》的端点映射到 Pinecone：
- POST /initialize → 读取配置、校验索引是否存在，不存在则创建；构造 `Index` 句柄
- POST /upsert → `index.upsert(vectors=[...], namespace=...)`
- POST /search → `index.query(vector=..., top_k=..., filter=..., namespace=...)`（必要时执行混合重排）
- POST /delete → `index.delete(ids=..., namespace=...)` 或 `index.delete(filter=..., namespace=...)`
- POST /index/create|drop|optimize → `create_index` / `delete_index` /（optimize 无操作，可扩展为扩缩容）
- POST /ttl/cleanup → `index.delete(filter={expire_at_ts<=now})`
- GET /stats → `index.describe_index_stats()` + `describe_index`

路由核心（示意）：
```python
from fastapi import APIRouter
router = APIRouter()

@router.post("/upsert")
def upsert(req: UpsertRequest):
    vectors = []
    for i in req.items:
        if i.vector is None and i.text is not None:
            # 由上层嵌入提供者生成向量（此处略）
            pass
        vectors.append({"id": i.id, "values": i.vector, "metadata": i.metadata})
    index.upsert(vectors=vectors, namespace=req.namespace or "default")
    return {"code": 0, "message": "ok"}
```

## 13. 兼容性与限制清单（Pinecone 侧）

- 维度与度量在索引创建时固定；变更需新建索引并迁移。
- 元数据需扁平结构；不支持嵌套 JSON、全文前缀、contains 等运算。
- 命名空间 `namespace` 建议显式传递，避免混淆。
- 索引规格（服务器无状态 Serverless 或 pods 专用）影响吞吐与成本。
- 返回结构小版本可能演进；适配层应做强类型解析与单测约束。

迁移（灰度变更）建议流程：
1) 创建新索引 `index_v2`（新维度/度量/区域等变更）
2) 短期双写 `index_v1` + `index_v2`
3) 对账（向量数/抽样查询一致性）
4) 切流到 `index_v2`
5) 冻结并回收 `index_v1`

## 14. 性能建议

- 写入：批量 64~256，适度并发 4~16；合并元数据大小控制在配置阈值内。
- 检索：`candidate_k` 200~1000（若需混合重排），`top_k` 5~50。
- 嵌入：提前预热模型，`device=auto`，规范化与截断长文本。
- 观察：P95、错误率、重试次数、向量总数与读写用量（成本）。

## 15. 常见问题（FAQ）

- 维度不匹配：检查 `len(values)==dimension`；新索引或更换模型需保持一致。
- 查询无结果：`namespace` 不一致或过滤过严；检查 `filter` 类型与大小写。
- 过滤无效：检查操作符拼写与类型；复杂条件回退到候选集本地过滤。
- 索引未就绪：创建后需等待 `describe_index(...).status.ready=True`。
- 配额/限流：降低并发与批量；引入退避重试与速率限制。

## 16. API 速查（精选）

```python
# 客户端
Pinecone(api_key)

# 索引管理
pc.create_index(name, dimension, metric, spec=ServerlessSpec(...))
pc.list_indexes()
pc.describe_index(name)
pc.delete_index(name)
pc.Index(name)

# 数据操作
index.upsert(vectors=[{"id": "1", "values": [...], "metadata": {...}}], namespace=None)
index.query(vector=[...], top_k=10, filter=None, namespace=None, include_metadata=False, include_values=False)
index.query(id="1", top_k=10, filter=None, namespace=None, include_metadata=False, include_values=False)
index.delete(ids=None, filter=None, namespace=None)
index.describe_index_stats()
```

— 完 —


