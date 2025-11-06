## 向量数据库适配层（vecdb）

框架级代码骨架：提供统一的接口契约与可选 HTTP/CLI 入口，所有核心功能留白，便于后续接入 Chroma / Pinecone / Weaviate 等 provider 实现。

### 环境要求
- Python 3.9 ~ 3.12

### 安装依赖
```bash
# 建议使用虚拟环境
python -m venv .venv
. .venv/bin/activate  # Windows: .\.venv\Scripts\activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

### 快速开始（Skeleton 演示）
```bash
# 运行示例脚本（不触达任何底层存储，仅打印占位提示）
python examples/quickstart.py

# CLI（仅输出“未实现”）
python -m vecdb.cli init --config examples/config.yaml
python -m vecdb.cli search --query "hello"

# HTTP（FastAPI）：
# uvicorn service.http_app:app --reload
# 打开 /healthz 可见健康检查；其余路由返回“未实现”。
```

### HTTP 异步端点示例（/index/*/async）
以下示例基于本骨架返回占位响应，方便联调与接口对齐。

```bash
# 启动服务（另一个终端）
uvicorn service.http_app:app --reload

# 创建索引（异步占位）
curl -s -X POST "http://127.0.0.1:8000/index/create/async" | jq .

# 删除索引（异步占位）
curl -s -X POST "http://127.0.0.1:8000/index/drop/async" | jq .

# 优化索引（异步占位）
curl -s -X POST "http://127.0.0.1:8000/index/optimize/async" | jq .

# 典型返回结构（示例）
# {
#   "code": 0,
#   "message": "未实现",
#   "data": { "created": false | "dropped": false | "optimized": false, "provider": "...", "index_name": "..." },
#   "trace_id": "...",
#   "elapsed_ms": 1,
#   "attempts": 1
# }
```

### CLI 搜索参数示例（alpha/beta/gamma）
CLI `search` 支持通过 `--params` 覆盖混合搜索权重，并遵循“请求 > 环境变量/配置 > 默认”的优先级（默认：alpha=0.7, beta=0.3, gamma=0.0）。

```bash
# 方式一：通过 --params（JSON）传入
python -m vecdb.cli search \
  --top-k 5 \
  --params '{"alpha":0.6, "beta":0.3, "gamma":0.1}'

# 方式二：通过环境变量覆盖（若 --params 未提供对应项时生效）
# Windows PowerShell
$env:VECDB_SEARCH_ALPHA = "0.6"
$env:VECDB_SEARCH_BETA  = "0.3"
$env:VECDB_SEARCH_GAMMA = "0.1"
python -m vecdb.cli search --top-k 5

# macOS/Linux Bash
export VECDB_SEARCH_ALPHA=0.6
export VECDB_SEARCH_BETA=0.3
export VECDB_SEARCH_GAMMA=0.1
python -m vecdb.cli search --top-k 5
```

示例配置文件：`examples/config.yaml`（此阶段仅示例，功能未实现）

```yaml
provider: chroma
index_name: demo
dimension: 384
metric: cosine
```

### 目录结构
- 代码：`vecdb/`，服务：`service/`，示例：`examples/`
- 适配器模式：`vecdb/adapters/base.py` 定义契约，`adapters/chroma.py` 占位实现
- 占位模块：`hybrid_search.py`、`ttl.py`、`backup.py`、`metrics.py`、`utils.py`

### 重要说明
- 当前版本仅为骨架：不执行真实 I/O、不连接外部服务、不做嵌入/混排/TTL/备份等实际操作
- 所有公共 API 已声明类型与 docstring；方法返回“未实现”或抛出 `NotImplementedError`



