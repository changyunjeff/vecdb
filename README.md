## 向量数据库适配层（vecdb）

统一屏蔽 ChromaDB / Pinecone / Weaviate 的 API 差异，提供一致的初始化、写入、检索、管理接口。

### 环境要求
- Python 3.9 ~ 3.12

### 安装依赖
```bash
# 建议使用虚拟环境
conda activate vecdb
(vecdb) D:\projects\vectorbd -m pip install -U pip
(vecdb) D:\projects\vectorbd -m pip install -r requirements.txt
```

### 快速开始（Chroma 本地持久化）
```bash
# 运行示例脚本
.venv/bin/python examples/quickstart.py
# Windows：
.\.venv\Scripts\python .\examples\quickstart.py
```

示例配置文件：`examples/config.yaml`

```yaml
provider: chroma
index_name: demo
extras:
  chroma:
    collection: demo_collection
    persist_path: ./chroma-data
  embedding:
    model_name: sentence-transformers/all-MiniLM-L6-v2
    device: auto
    batch_size: 64
    normalize: true
```

### 统一用法（Python）
```python
from vecdb import create_client, SearchQuery, load_config_from_file

cfg = load_config_from_file("examples/config.yaml")
client = create_client(cfg)
client.initialize()
client.create_or_open_index()

# 写入（文本→向量）
client.upsert_texts(ids=["1"], texts=["什么是人工智能？"], metadata=[{"lang":"zh"}])

# 检索
hits = client.search(SearchQuery(query_text="AI 定义", top_k=5))
for h in hits:
    print(h.id, h.similarity_score)

print(client.stats())
client.close()
```

### 开发计划（MVP）
- Chroma 适配：已提供 `initialize/create_or_open_index/upsert/search/delete/stats` 最小闭环
- 嵌入提供者：内置 `sentence-transformers` 懒加载与 `device=auto`
- 混合检索：支持 candidate_k 初筛 + 基于 BM25 的关键词重排（α/β 可配）
- 配置：支持 YAML/ENV 加载；`distance` 与 `metric` 互通（`dotproduct` 会归一为 `dot`）

### 常见问题
- 运行示例时提示未找到 Python：请先安装 Python 或检查 PATH；Windows 可尝试 `py -m venv .venv`。
- `chromadb` 或 `sentence-transformers` 未安装：请按上文依赖步骤安装。


