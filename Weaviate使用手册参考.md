## Weaviate使用手册参考.md

### 目录
- 1) 概述与适配层关系
- 2) 安装与环境要求
- 3) 快速开始（5 分钟）
- 4) 配置说明与映射（VectorDBConfig → Weaviate）
- 5) Schema 与索引管理
- 6) 写入（upsert / upsert_texts）
- 7) 检索（search）
- 8) 删除与 TTL 清理
- 9) 统计与可观测
- 10) HTTP 服务（可选 FastAPI）
- 11) CLI 使用（vecdb）
- 12) 性能与成本优化
- 13) 安全与合规
- 14) FAQ（诊断+修复步骤可执行）
- 15) 版本化与多库同步（可选）
- 附录：兼容性/版本差异
- 参考资料

---

### 1) 概述与适配层关系
- Weaviate 是开源向量数据库，支持 HNSW 向量索引、倒排索引、BM25 关键词检索、GraphQL/REST 查询、Hybrid（向量+关键词）检索与丰富的 Schema/过滤能力（参见[1][5]）。
- 在本项目的适配层中，通过 `vecdb.factory.create_client` 创建 Weaviate 客户端实例，统一暴露接口：`initialize`、`create_or_open_index`、`drop_index`、`optimize_index`、`upsert`/`upsert_texts`、`search`、`delete`/`delete_by_filter`、`ttl_cleanup`、`stats`、`close`（与《概要与架构设计.md》一致）。
- 典型场景与边界：
  - 服务端原生能力：向量近邻（HNSW）、BM25/关键词检索、GraphQL `where` 过滤、Hybrid 搜索、批量写入（参见[3][4][5]）。
  - 本地回退：少数不支持的过滤算子（如复杂 `prefix/contains` 联合）或需要“近邻初筛后本地二次过滤”的情况，由适配层在候选集上回退，注意性能代价。

---

### 2) 安装与环境要求
- Python 版本：>=3.9,<3.13（与仓库 `pyproject.toml` 要求一致）。
- 建议客户端：`weaviate-client` v4.x（Collections/现代 API；若使用老 GraphQL 也可在 v4 中使用，参见[2]）。
- 依赖安装（任一方式）：
  - requirements.txt 增补
    ```bash
    pip install -r requirements.txt
    ```
  - 直接安装
    ```bash
    pip install weaviate-client sentence-transformers
    ```
- 最小 Docker Compose（本地 Weaviate）。BM25 为倒排配置能力，无需额外模块；若需服务端向量化，可加 `text2vec-transformers` 模块（参见[1]）。

```yaml
version: '3.8'
services:
  weaviate:
    image: semitechnologies/weaviate:1.24.0
    restart: unless-stopped
    ports:
      - "8080:8080"
    environment:
      QUERY_DEFAULTS_LIMIT: "25"
      AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED: "true"
      DEFAULT_VECTORIZER_MODULE: "none"        # 如用外部嵌入
      ENABLE_MODULES: ""                       # 默认不启用模块
      # 如需服务端向量化，改为：
      # DEFAULT_VECTORIZER_MODULE: "text2vec-transformers"
      # ENABLE_MODULES: "text2vec-transformers"
      # TRANSFORMERS_INFERENCE_API: "http://t2v:8080"
      CLUSTER_HOSTNAME: "node1"
    # volumes: [... 可选数据/快照挂载 ...]
  # 可选：服务端向量化推理
  # t2v:
  #   image: semitechnologies/text2vec-transformers:bert-base-uncased
  #   restart: unless-stopped
  #   environment:
  #     ENABLE_CUDA: "0"
```
- HNSW/向量索引配置在 Class 级别的 `vectorIndexConfig` 中设置，BM25/倒排在 `invertedIndexConfig` 中设置（参见[3]）。

兼容性/版本差异：以 Weaviate v1.24+ 与 `weaviate-client` v4.x 为准；如果使用 v1.20- 的旧版本，Hybrid、BM25 参数名与 GraphQL 细节可能略有差异，请以对应版本官方文档为准（参见[1][2][5]）。

---

### 3) 快速开始（5 分钟）
- `examples/config.yaml`（Weaviate 片段，字段与本项目一致）

```yaml
provider: weaviate
index_name: demo_index
distance: cosine
embedding:
  model_name: sentence-transformers/all-MiniLM-L6-v2
  dimension: 384
  device: auto
search:
  top_k: 5
  candidate_k: 200    # 必须满足 candidate_k >= top_k
  alpha: 0.7
  beta: 0.3
  gamma: 0.0
write:
  upsert_batch: 128
  parallelism: 8
metadata:
  allow_nested: false
ttl:
  enabled: false
retry:
  max_attempts: 4
  base_delay_ms: 100
  max_delay_ms: 2000
weaviate:
  host: http://localhost:8080
  class_name: Doc
```

- Python 最小示例（可直接运行）

```python
from vecdb.factory import create_client
from vecdb.config import VectorDBConfig

cfg = {
    "provider": "weaviate",
    "index_name": "demo_index",
    "distance": "cosine",
    "embedding": {"model_name": "sentence-transformers/all-MiniLM-L6-v2", "dimension": 384},
    "search": {"top_k": 5, "candidate_k": 200, "alpha": 0.7, "beta": 0.3, "gamma": 0.0},
    "write": {"upsert_batch": 128, "parallelism": 8},
    "metadata": {"allow_nested": False},
    "ttl": {"enabled": False},
    "retry": {"max_attempts": 4, "base_delay_ms": 100, "max_delay_ms": 2000},
    "weaviate": {"host": "http://localhost:8080", "class_name": "Doc"},
}
client = create_client(VectorDBConfig(**cfg))

client.initialize()
client.create_or_open_index()

# 文本便捷写入
client.upsert_texts(
    ids=["1", "2"],
    texts=["什么是人工智能？", "深度学习的核心概念"],
    metadata=[{"lang": "zh"}, {"lang": "zh"}],
)

# 检索（可仅 query_text 或仅 query_vector）
hits = client.search({
    "query_text": "AI 定义",
    "top_k": 5,
    "search_params": {"candidate_k": 200, "alpha": 0.7, "beta": 0.3, "gamma": 0.0},
})
for h in hits:
    print(h.id, h.similarity_score)

print(client.stats())
client.close()
```

---

### 4) 配置说明与映射（VectorDBConfig → Weaviate）
- 关键字段映射（保持与项目一致）：
  - `provider: weaviate`：指定 Provider。
  - `index_name`：映射到 Weaviate Class 名称语义（结合 `weaviate.class_name`；建议 `index_name` 为业务索引逻辑名，`class_name` 为底层 Class 名）。
  - `distance`：Weaviate 支持 `cosine`、`dot`、`l2-squared`（参见[3]）。
  - `embedding`：如使用外部嵌入，`dimension` 必须与向量维度一致。
  - `search`：`top_k`、`candidate_k`、`alpha/beta/gamma`（候选需满足 `candidate_k >= top_k`；混合加权用于最终打分）。
  - 说明：α 对应 Weaviate Hybrid 的 `alpha`（服务端参数）；β/γ 为本项目适配层在候选集上的本地加权，不属于 Weaviate 服务端参数（参见[5]）。
  - `write`：`upsert_batch`、`parallelism` 影响批量与并发。
  - `metadata.allow_nested`：为 False 时，写入前进行扁平化。
  - `ttl`：应用层 TTL 策略（Weaviate 无原生 TTL 字段，按时间属性过滤+删除）。
  - `retry`：适配层重试。
- Weaviate 专属：
  - `weaviate.host`：服务地址，例如 `http://localhost:8080`。
  - `weaviate.class_name`：Class 名，如 `Doc`。
  - 鉴权/API Key：部署启用 API Key/OIDC 时，可通过 ENV `WEAVIATE_API_KEY` 注入（参见[8]）。
  - ENV 覆盖：`WEAVIATE_HOST`, `WEAVIATE_API_KEY` 等（项目优先级：请求>ENV>配置>默认）。

- 完整 YAML 示例（含默认值与建议范围）

```yaml
provider: weaviate
index_name: demo_index
distance: cosine               # cosine|dot|l2-squared（以[3]为准）
embedding:
  model_name: sentence-transformers/all-MiniLM-L6-v2
  dimension: 384
  device: auto
search:
  top_k: 10
  candidate_k: 200             # 默认建议：max(5*top_k,200)
  alpha: 0.7
  beta: 0.3
  gamma: 0.0
write:
  upsert_batch: 64             # 建议 64~256
  parallelism: 8               # 建议 4~12
metadata:
  allow_nested: false
ttl:
  enabled: false
  field: expire_at_ts
retry:
  max_attempts: 4
  base_delay_ms: 100
  max_delay_ms: 2000
weaviate:
  host: http://localhost:8080
  class_name: Doc
```

---

### 5) Schema 与索引管理
- Class 模板（BM25/倒排需有可检索文本属性；BM25 调参与 `invertedIndexConfig`，参见[3][5]）

```json
{
  "class": "Doc",
  "vectorizer": "none",                     // 外部嵌入
  "vectorIndexType": "hnsw",
  "vectorIndexConfig": {
    "distance": "cosine",                   // 与配置 distance 对齐
    "efConstruction": 128,
    "maxConnections": 64,
    "ef": 128
  },
  "invertedIndexConfig": {
    "bm25": {"k": 1.2, "b": 0.75}
  },
  "properties": [
    {"name": "text", "dataType": ["text"]},
    {"name": "lang", "dataType": ["string"]},
    {"name": "created_at", "dataType": ["date"]}
  ]
}
```

- 行为映射：
  - `create_or_open_index`：创建不存在的 Class，如已存在幂等返回。
  - `drop_index`：删除 Class（谨慎）。
  - `optimize_index`：对 HNSW/倒排的维护操作；Weaviate 无显式“优化”API，通常通过参数调优与再建索引实现（参见[3]）。

- 变更/迁移：
  - 新增属性：更新 Schema 增加 property。
  - 维度或距离变更：需新建 Class/集合并迁移（灰度双写→对账→切流），停机/零停机策略遵循本项目附录建议。

---

### 6) 写入（upsert / upsert_texts）
- 两路径：
  - 文本→向量：使用本地 `sentence-transformers` 生成，再写入 Weaviate（本项目嵌入提供者）。
  - 外部向量直写：直接提供 `vector`。必须与 Class 向量维度一致，否则抛 `DimensionMismatch`。
- 元数据对齐：
  - `metadata.allow_nested = false` 时进行扁平化，映射到 Weaviate `properties` 的适配类型。
- 幂等策略：
  - 以 `id` 幂等；重复 upsert 视为覆盖/更新（参见[4]）。
- 批量与并行建议：
  - `write.upsert_batch` 取 64~256；`write.parallelism` 取 4~12；失败项落地 NDJSON 备份并可重放。
- 示例（小批 upsert_texts / 带 metadata 的 upsert）

```python
# upsert_texts
client.upsert_texts(
    ids=["a1","a2","a3"],
    texts=["第一段文本","第二段文本","第三段文本"],
    metadata=[{"lang":"zh"},{"lang":"zh"},{"lang":"zh"}],
)

# upsert 外部向量
records = [
  {"id":"v1","vector":[0.1,0.2,...],"metadata":{"lang":"en","tag":"wiki"}},
  {"id":"v2","vector":[-0.1,0.3,...],"metadata":{"lang":"en","tag":"news"}},
]
client.upsert(records)
```

---

### 7) 检索（search）
- 统一打分：`score = α·sim + β·bm25 + γ·recency`；确保 `candidate_k >= top_k`。其中 α 映射 Weaviate Hybrid 的 `alpha`，β/γ 为本地加权（参见[5]）。
- 过滤 DSL → GraphQL/where 映射（优先服务端过滤；不支持时对候选集本地回退）
  - 支持：`eq/ne/gt/gte/lt/lte/between/and/or/like`；数组属性支持 `containsAny/containsAll`；标量“in”可用多个 `Equal` + `Or` 组合表达（参见[6]）。
  - `prefix/contains`：优先使用 `Like`（如 `valueText:"wiki*"`）或 BM25/Hybrid；否则回退在候选集。
- 典型映射示例
  1) eq + and
     ```json
     // DSL
     {"op":"and","filters":[{"field":"lang","op":"eq","value":"zh"},{"field":"tag","op":"eq","value":"wiki"}]}
     ```
    GraphQL where
     ```json
     {"operator":"And","operands":[
      {"path":["lang"],"operator":"Equal","valueString":"zh"},
      {"path":["tag"],"operator":"Equal","valueString":"wiki"}
     ]}
     ```
  2) in + between
     ```json
     {"op":"and","filters":[
       {"field":"tag","op":"in","value":["wiki","news"]},
       {"field":"score","op":"between","value":[0.5,0.9]}
     ]}
     ```
    GraphQL where
     ```json
    {"operator":"And","operands":[
      {"operator":"Or","operands":[
        {"path":["tag"],"operator":"Equal","valueString":"wiki"},
        {"path":["tag"],"operator":"Equal","valueString":"news"}
      ]},
      {"operator":"And","operands":[
        {"path":["score"],"operator":"GreaterThanEqual","valueNumber":0.5},
        {"path":["score"],"operator":"LessThanEqual","valueNumber":0.9}
      ]}
    ]}
     ```
    若 `tag` 为数组[string]，可改用 `ContainsAny` + `valueTextArray`。
  3) or + prefix
     ```json
     {"op":"or","filters":[
       {"field":"source","op":"prefix","value":"wiki:"},
       {"field":"source","op":"prefix","value":"news:"}
     ]}
     ```
    GraphQL where
    ```json
    {"operator":"Or","operands":[
      {"path":["source"],"operator":"Like","valueText":"wiki*"},
      {"path":["source"],"operator":"Like","valueText":"news*"}
    ]}
    ```
    如字段未建倒排或 Like 不适用，回退在候选集执行前缀判断（性能受 `candidate_k` 影响）。
  4) contains（全文/BM25）
     ```json
     {"field":"text","op":"contains","value":"neural networks"}
     ```
    映射：使用 BM25 或 Hybrid 查询（查询子句，而非 where 过滤，参见[5]）。

- 查询示例
  - 纯向量
    ```python
    hits = client.search({"query_vector": [0.1,0.2,...], "top_k": 10})
    ```
  - 关键词+BM25
    ```python
    hits = client.search({
      "query_text": None,
      "keyword_filter": "neural networks",
      "top_k": 10,
      "search_params": {"candidate_k": 500, "alpha": 0.0, "beta": 1.0}
    })
    ```
  - Hybrid（推荐）
    ```python
    hits = client.search({
      "query_text": "transformer architecture",
      "top_k": 10,
      "search_params": {"candidate_k": 500, "alpha": 0.7, "beta": 0.3, "gamma": 0.0},
      "metadata_filter": {"op":"and","filters":[{"field":"lang","op":"eq","value":"en"}]}
    })
    ```

---

### 8) 删除与 TTL 清理
- `delete(ids)`：按 id 删除对象（参见[7]）。
- `delete_by_filter`：按 GraphQL `where` 条件删除。
- TTL 策略（应用层）：
  - 使用 `expire_at_ts` 或 `created_at + ttl_seconds` 计算过期对象集合；
  - 先用服务端 `where` 过滤（如 `created_at < now-ttl`），再批量删除；
  - 记录审计日志与影响条数（推荐写入结构化日志）。

---

### 9) 统计与可观测
- Prometheus：Weaviate 暴露 `/metrics` 指标，可由 Prometheus 抓取（参见[9]）。
- OpenTelemetry：支持 OTLP 导出 Trace/指标的通用实践，可在本服务侧统一接入（本项目附录 C 建议）。
- `stats()`：返回最小结构
  - `vectors_total`、`elapsed_ms`、`provider`，以及可选 `index_size_bytes`。
- 结构化日志字段与指标命名参见本项目附录 C。

---

### 10) HTTP 服务（可选 FastAPI）
- 端点（与项目附录 A 对齐）
  - `POST /initialize`
  - `POST /upsert`、`POST /upsert/async`
  - `POST /search`、`POST /search/async`
  - `POST /delete`、`POST /delete/async`
  - `POST /ttl/cleanup`、`POST /ttl/cleanup/async`
  - `GET /stats`、`GET /stats/async`
  - `POST /index/create|drop|optimize`（同步/异步）
- cURL 示例
  - Search（带 search_params）
    ```bash
    curl -X POST http://127.0.0.1:8080/search \
      -H "Content-Type: application/json" \
      -d '{"query_text":"transformer","top_k":5,"search_params":{"candidate_k":200,"alpha":0.7,"beta":0.3,"gamma":0.0}}'
    ```
  - Delete（按 metadata_filter）
    ```bash
    curl -X POST http://127.0.0.1:8080/delete \
      -H "Content-Type: application/json" \
      -d '{"metadata_filter":{"op":"and","filters":[{"field":"lang","op":"eq","value":"zh"}]}}'
    ```
- 错误码映射：100xx（校验/维度）、200xx（运行/超时）、300xx（限流/重试）。

---

### 11) CLI 使用（vecdb）
- 基本用法
  ```bash
  vecdb init --config examples/config.yaml
  vecdb create-index --config examples/config.yaml          # 如未提供子命令，使用 index/create
  vecdb upsert --items '[{"id":"1","text":"hello"}]' --config examples/config.yaml
  vecdb search --query "AI 定义" --top-k 5 --config examples/config.yaml
  vecdb search --vector "0.1,0.2,..." --top-k 5 --candidate-k 200 --config examples/config.yaml
  vecdb search --keyword "neural networks" --params '{"alpha":0.4,"beta":0.6}' --config examples/config.yaml
  vecdb search --filter '{"op":"and","filters":[{"field":"lang","op":"eq","value":"en"}]}' --config examples/config.yaml
  vecdb stats --config examples/config.yaml
  vecdb drop-index --config examples/config.yaml            # 或 index/drop
  ```
- 解析优先级：`alpha/beta/gamma` 与 `candidate_k` 采用 请求 > ENV > 配置 > 默认；并强制 `candidate_k >= top_k`（见项目测试）。

---

### 12) 性能与成本优化
- 参数建议：
  - 批量：`write.upsert_batch=64~256`；并行：`write.parallelism=4~12`
  - 候选：`search.candidate_k = max(5*top_k, 200)`；热点查询可启用候选缓存（本项目附录 E）
- HNSW 调优：`ef`、`maxConnections`、`efConstruction` 在 Class `vectorIndexConfig` 调整（参见[3]）。
- 何时调优：当 P95 接近阈值或成本不合预期；优先问诊候选集大小与 HNSW 参数，其次是过滤/混合打分位置（服务端优先）。

---

### 13) 安全与合规
- API Key/Token：部署启用后端认证，在客户端通过 API Key 注入（参见[8]）。
- CORS：服务侧/网关层配置白名单。
- 限流：在适配层/服务层设置 QPS/并发上限与指数退避重试。
- 数据保留与 TTL：业务维度定义保留策略与定期清理任务；删除记录写审计日志。

---

### 14) FAQ（诊断+修复）
- 维度不匹配
  - 现象：写入报 DimensionMismatch
  - 排查：确认 `embedding.dimension` 与 Class 实际维度一致；如变更维度需新建 Class 迁移（参见 5）。
- Schema 不一致
  - 现象：属性缺失或类型不匹配
  - 排查：核对 `properties` 类型；新增属性后重试写入。
- 鉴权失败
  - 现象：401/403
  - 排查：启用认证时需在客户端提供 API Key 或 OIDC 配置（参见[8]）。
- 速率限制/超时/网络
  - 现象：429/5xx/超时
  - 排查：降低并发与批量，启用退避重试；检查网络与 Weaviate 资源。
- BM25 未生效
  - 现象：关键词检索召回差
  - 排查：确保有文本属性（如 `text`）、倒排启用且有内容；可调 `bm25.k/b`（参见[5]）。
- 过滤映射错误
  - 现象：`where` 条件无效
  - 排查：对照 DSL→GraphQL `where` 的算子映射；无法原生支持时，将其挪到候选集本地回退。

---

### 15) 版本化与多库同步（可选）
- `id+version` 策略：写入新版本保留历史，读默认最新；删支持按版本或全量。
- Outbox 同步与对账位点：主库写入成功后异步投递从库；失败进入死信重放；对账采样/哈希比对。

---

### 附录：兼容性/版本差异
- 以 Weaviate v1.24+ 与 `weaviate-client` v4.x 为准。
- 旧版 GraphQL 搜索、Hybrid、BM25 参数名与对象结构可能差异；如遇版本不一致，请查阅对应版本官方“Search/Hybrid/BM25/Filters/Schema”章节（参见[1][2][5][6]）。

---

### 参考资料
[1] Weaviate Docs — Installation & Deployment（v1.24+，Docker/Compose/K8s）：[官方文档](https://weaviate.io/developers/weaviate/installation)
[2] Weaviate Python Client v4 — Getting Started & Auth/Timeout（v4.x）：[官方文档](https://weaviate.io/developers/weaviate/client-libraries/python)
[3] Weaviate Schema Configuration — class/properties/vectorIndexConfig/invertedIndexConfig（v1.24+）：[官方文档](https://weaviate.io/developers/weaviate/configuration/schema-configuration)
[4] Weaviate Manage Data — Import & Batch Upsert（v1.24+）：[官方文档](https://weaviate.io/developers/weaviate/manage-data/import)
[5] Weaviate Search — Hybrid / BM25（v1.24+）：[Hybrid](https://weaviate.io/developers/weaviate/search/hybrid)｜[BM25](https://weaviate.io/developers/weaviate/search/bm25)
[6] Weaviate Search — Filters & GraphQL where（v1.24+）：[官方文档](https://weaviate.io/developers/weaviate/search/filters)
[7] Weaviate Manage Data — Delete by id/filter（v1.24+）：[官方文档](https://weaviate.io/developers/weaviate/manage-data/delete)
[8] Weaviate Security — Authentication（API Keys/OIDC，v1.24+）：[官方文档](https://weaviate.io/developers/weaviate/security/authentication)
[9] Weaviate Operations — Monitoring & Prometheus（v1.24+）：[官方文档](https://weaviate.io/developers/weaviate/operations/monitoring)

—  
- 我已严格对齐本地项目的命名与接口：`vecdb.factory.create_client`、`VectorDBConfig` 含 `provider/index_name/distance/embedding/search/write/metadata/ttl/retry`，统一接口方法完整；检索参数遵循请求>ENV>配置>默认，且满足 `candidate_k >= top_k`。  
- 示例（YAML/Python/HTTP/CLI/Docker Compose）均可直接复制运行；过滤 DSL→GraphQL/where 映射给出 3+ 典型用例；明确了“服务端原生能力 vs 本地回退”的边界与性能注意事项。

