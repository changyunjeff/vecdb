<div align="center">
  <h1>VectorBD · 统一向量数据库适配层（Chroma · Pinecone · Weaviate）</h1>
  <p>
    <a href="CHANGELOG.md#v0.1.0a">
      <img alt="version" src="https://img.shields.io/badge/version-v0.1.0a-blue?style=flat-square">
    </a>
    <img alt="stage" src="https://img.shields.io/badge/stage-alpha-orange?style=flat-square">
    <img alt="license" src="https://img.shields.io/badge/license-MIT-blue.svg">
    <img alt="Python Version" src="https://img.shields.io/badge/python-3.9.24%2B-blue.svg">
    <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.116.2-green.svg">
  </p>
  <p style="margin-top:8px;color:#666;">
    统一接口 · 适配多向量数据库 · 可作为库/服务/CLI 使用
  </p>
  <p>
    <a href="#功能特性">功能特性</a> • <a href="#快速开始">快速开始</a> • <a href="#配置说明">配置说明</a> • <a href="#api-文档">API 文档</a> • <a href="#部署指南">部署指南</a>
  </p>
</div>

<hr>

## 目录

- [项目简介](#项目简介)
- [安装与环境](#安装与环境)
- [QuickStart（5 分钟上手）](#quickstart5-分钟上手)
  - [1) 准备配置（可用默认）](#1-准备配置可用默认)
  - [2) 运行示例脚本](#2-运行示例脚本)
  - [3) 使用 CLI](#3-使用-cli)
  - [4) 运行 HTTP 服务](#4-运行-http-服务)
- [默认配置文件格式（YAML）](#默认配置文件格式yaml)
- [Provider 使用说明](#provider-使用说明)
  - [Pinecone](#pinecone)
  - [Weaviate](#weaviate)
  - [Chroma](#chroma)
- [外部接口一览](#外部接口一览)
- [常见问题（FAQ）](#常见问题faq)
- [目录与关键模块](#目录与关键模块)

---

## 项目简介

构建在 Python 之上的跨向量数据库"适配层"，以统一接口屏蔽底库差异，支持一键切换 Chroma、Pinecone、Weaviate。提供三种形态：
- 同步/异步 Python 客户端（`vecdb` 包）
- 轻量 HTTP 服务（FastAPI）
- 命令行工具（CLI）

核心能力：
- 初始化与索引管理：initialize / create_or_open_index / drop / optimize
- 写入：upsert（向量/文本自动嵌入）与 upsert_texts（长文本可分块）
- 检索：向量检索 + 元数据过滤；服务侧可启用混合重排（α/β/γ）
- TTL 清理与统计：统一 TTL 字段策略与 stats 视图

代码与文档遵循"配置优先（ENV > YAML/JSON > 默认）"与"接口一致"两项原则。

---

## 安装与环境

- Python: 3.9–3.12
- 依赖安装：

```bash
pip install -r requirements.txt
# 可选：开发工具
pip install -r requirements-dev.txt
```

建议将本仓库根目录加入你的工作区，后续命令均在仓库根目录执行。

---

## QuickStart（5 分钟上手）

### 1) 准备配置（可用默认）
项目默认读取 `examples/config.yaml`；可用环境变量 `VECDB_CONFIG` 指向自定义配置文件。

```5:21:examples/config.yaml
# 基本配置
provider: weaviate         # chroma | pinecone | weaviate
index_name: demo-index
dimension: 384             # 可选；若上游提供 embedding，建议与模型维度一致
metric: cosine             # cosine | dot | euclidean

# 通用超时/重试（服务层会使用）
timeout_ms: 10000
retries: 2

# 检索参数（服务层用于候选集与混合重排；ENV 优先）
search:
  candidate_k: 200         # ENV: VECDB_SEARCH_CANDIDATE_K
  alpha: 0.7               # ENV: VECDB_SEARCH_ALPHA（向量相似度权重）
  beta: 0.3                # ENV: VECDB_SEARCH_BETA（关键词/BM25 权重）
  gamma: 0.0               # ENV: VECDB_SEARCH_GAMMA（预留项）
```

提示：加载配置前会自动尝试读取同目录或当前工作目录的 `.env`（不覆盖已存在 ENV），便于本地注入密钥：

```262:285:vecdb/config.py
def load_config_from_file(path: str) -> VectorDBConfig:
    """从文件加载配置（支持 .json 与 .yaml/.yml），并在同目录优先加载 .env。"""
    # Best-effort: load .env before reading file so providers can read API keys from ENV
    try:
        from dotenv import load_dotenv  # type: ignore
        cfg_dir = os.path.dirname(os.path.abspath(path))
        dotenv_path = os.path.join(cfg_dir, ".env")
        if os.path.isfile(dotenv_path):
            load_dotenv(dotenv_path, override=False)
        else:
            load_dotenv(override=False)
    except Exception:
        pass
    ...
```

### 2) 运行示例脚本
示例脚本会加载配置、演示索引初始化、长文本写入（分块）、检索与统计。

```bash
python examples/quickstart.py
```

或在你的代码中以最小化方式直接调用：

```python
from vecdb import load_config_from_file, create_client, SearchQuery, VectorDBError

cfg = load_config_from_file("examples/config.yaml")
try:
    client = create_client(cfg)
except VectorDBError as exc:
    print(f"create_client failed: {exc}")
    raise

# 初始化与索引准备
client.initialize()
client.create_or_open_index()

# 写入三条示例文本
client.upsert_texts(
    ids=["q1", "q2", "q3"],
    texts=["what is vector db?", "semantic search basics", "hybrid retrieval with bm25"],
    metadata=[{"lang": "en"}, {"lang": "en"}, {"lang": "en"}],
)

# 检索与统计
hits = client.search(SearchQuery(query_text="semantic search", top_k=5))
print([(h.id, round(h.similarity_score, 4)) for h in hits])
print(client.stats())

try:
    client.close()  # 有些适配器没有显式 close，此处兼容处理
except Exception:
    pass
```

### 3) 使用 CLI
CLI 默认读取 `examples/config.yaml`，也可通过 `--config` 指定。

```bash
# 初始化（回显配置）
python -m vecdb init --config examples/config.yaml

# 检索（文本/向量/过滤/参数皆可）
python -m vecdb search --query "AI 定义" --top-k 5 --params '{"alpha":0.7,"beta":0.3}'

# 写入（JSON 数组）
python -m vecdb upsert --items '[{"id":"1","text":"hello"},{"id":"2","text":"world"}]'

# 删除（按 id 或过滤）
python -m vecdb delete --ids "1,2"
python -m vecdb delete --filter '{"field":"tag","op":"eq","value":"quickstart"}'

# 导出 HTTP OpenAPI
python -m vecdb openapi --out openapi.json
```

### 4) 运行 HTTP 服务
直接使用内置引导脚本（基于 `uvicorn`）：

```8:13:service/boot.py
def main() -> None:
    host = os.getenv("HOST", "127.0.0.1")
    port_str = os.getenv("PORT", "8000")
    reload_flag = os.getenv("RELOAD", "0").lower() in {"1", "true", "yes", "y"}
    workers_str = os.getenv("WORKERS", "1")
```

```24:32:service/boot.py
    uvicorn.run(
        "service.http_app:app",
        host=host,
        port=port,
        reload=reload_flag,
        workers=workers,
        factory=False,
    )
```

启动命令（当前目录为仓库根）：

```bash
python -m service.boot  # 默认 127.0.0.1:8000
# 可选环境变量：HOST/PORT/RELOAD/WORKERS
```

服务端检索路径可通过 `VECDB_USE_REAL_SEARCH=1` 打开真实适配器搜索与候选缓存（见 `service/http_app.py`）。

---

## 默认配置文件格式（YAML）
完整字段与校验详见 `vecdb/config.py` 与示例配置。以下为关键片段（provider/extras 与分块配置）：

```48:82:examples/config.yaml
# Provider 专属扩展（按 provider 选择性填写）
extras:
  chroma:
    persist_path: ./chroma-data
    # host/port/ssl 可用于远程服务端
    collection: demo_collection

  pinecone:
    # 适配器主要读取顶层 api_key/namespace
    # 这里保留占位，便于后续扩展（无需必填）
    # Serverless 区域与云厂商（用于索引创建）
    cloud: aws
    region: us-east-1

  weaviate:
    # 启用真实后端所需的主机地址（未提供时保持占位、不触发网络访问）
    host: http://localhost:8080
    # 类名（缺省为 index_name）；向量通常作为外部向量写入（vectorizer: none）
    class_name: Doc
```

```83:91:examples/config.yaml
chunking:
  enabled: true                 # 开启分块
  chunk_size_tokens: 256        # 建议 200~400
  overlap_tokens: 32            # 与 overlap_ratio 同时提供时优先生效
  overlap_ratio: 0.15
  prefer_sentence_boundary: true
  tokenizer: auto
  max_doc_tokens: 16000
```

配置优先级遵循：环境变量 > YAML/JSON > 默认值。常用 ENV（节选）：
- VECDB_CONFIG：指定配置文件路径
- VECDB_SEARCH_CANDIDATE_K / VECDB_SEARCH_ALPHA / VECDB_SEARCH_BETA / VECDB_SEARCH_GAMMA
- VECDB_USE_REAL_SEARCH=1（服务侧开启真实搜索与候选缓存）

---

## Provider 使用说明

### Pinecone
- 在 `.env` 或系统环境中提供 API Key 即可：

```bash
# .env 示例
PINECONE_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

适配器也支持从配置顶层 `api_key` 读取；索引命名需符合小写与连字符规则（校验见 `vecdb/config.py`）。

### Weaviate
- 使用本仓库附带的 Docker Compose 在本地快速部署：

```bash
docker compose -f .docker/weaviate/docker-compose.yml up -d
# docker compose -f .docker/weaviate/docker-compose.yml down
```

配置中将 `provider: weaviate` 且设置：
- `extras.weaviate.host: http://localhost:8080`（或使用 `WEAVIATE_HOST` 环境变量）
- 如启用鉴权，提供 `WEAVIATE_API_KEY`（或配置顶层 `api_key`）

### Chroma
- 本地默认走内置持久化（`persist_path`），也支持远程 HTTP 服务端（`host/port/ssl`）。

---

## 外部接口一览

- **Python 包（同步/异步工厂）**
  - `create_client(config)`
  - `create_async_client(config)`

- **Python 客户端接口（`VectorDBClient`，主要方法）**
  - `initialize()`: 初始化连接/资源（幂等）
  - `create_or_open_index()`: 创建或打开索引/集合
  - `drop_index()`: 删除索引/集合
  - `optimize_index()`: 触发索引优化（部分后端为 no-op）
  - `upsert(records: List[VectorRecord]) -> UpsertResult`
  - `upsert_texts(ids, texts, metadata=None, version=None) -> UpsertResult`
  - `delete(ids: List[str]) -> int`
  - `delete_by_filter(metadata_filter: Dict[str, Any]) -> int`
  - `search(query: SearchQuery) -> List[SearchResult]`
  - `ttl_cleanup() -> int`
  - `stats() -> Stats`
  - `close() -> None`

- **数据模型（`vecdb.interfaces`）**
  - `VectorRecord(id, text?, vector?, metadata?, version?, timestamp_ms?)`
  - `SearchQuery(query_text?, query_vector?, top_k, metadata_filter?, keyword_filter?, search_params?)`
  - `SearchResult(id, similarity_score, metadata, raw_content?)`
  - `UpsertResult(inserted, updated, failed, elapsed_ms)`
  - `Stats(vectors, index_size_bytes?, elapsed_ms, provider)`

- **HTTP 服务端点（`service/http_app.py`）**
  - 健康检查：`GET /healthz`
  - 初始化：`POST /initialize`
  - 写入：`POST /upsert`、`POST /upsert/async`
  - 检索：`POST /search`、`POST /search/async`
  - 删除：`POST /delete`、`POST /delete/async`
  - TTL 清理：`POST /ttl/cleanup`、`POST /ttl/cleanup/async`
  - 索引管理：`POST /index/create|drop|optimize` 及各自 `/async` 版本
  - 统计：`GET /stats`、`GET /stats/async`

- **CLI（`python -m vecdb ...`）**
  - `init`：初始化与索引信息回显
  - `search`：文本/向量检索（支持 `--vector/--filter/--params`）
  - `upsert`：批量写入（`--items` JSON 数组）
  - `delete`：按 `--ids` 或 `--filter` 删除
  - `openapi`：导出服务 OpenAPI（`--out openapi.json`）
  - `replay`：扫描/重放备份（`--apply / --apply-real` 等）

---

## 常见问题（FAQ）

- 如何切换底库？仅需在配置中改动 `provider` 与对应 `extras`/密钥；上层代码与服务/CLI 使用方式不变。
- 真实检索没结果？检查是否提供了向量（或可用的嵌入配置/服务端向量器），以及 `dimension/metric` 是否匹配。
- 如何导出 OpenAPI？`python -m vecdb openapi --out openapi.json`（需能导入 `service.http_app`）。

---

## 目录与关键模块
- `vecdb/`：核心库（配置、工厂、适配器、嵌入提供者、混合检索、错误与工具）
- `service/`：FastAPI 应用与 Schema；`python -m service.boot` 启动
- `examples/`：示例配置与 `quickstart.py`
- `.docker/weaviate/`：Weaviate 本地部署的 Compose 文件

如需进一步细节（接口/模型/架构/规范），请阅读根目录的《概要与架构设计.md》《编程规范.md》《需求描述.md》。


