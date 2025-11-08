<div align="center">
  <h1>CHANGELOG · VectorBD 适配层</h1>
  <p>
    <a href="#v0.1.0a">
      <img alt="version" src="https://img.shields.io/badge/version-v0.1.0a-blue?style=flat-square">
    </a>
    <img alt="stage" src="https://img.shields.io/badge/stage-alpha-orange?style=flat-square">
    <img alt="license" src="https://img.shields.io/badge/license-Apache%202.0-lightgrey?style=flat-square">
  </p>
  <p style="margin-top:8px;color:#666;">
    统一接口 · 适配多向量数据库 · 可作为库/服务/CLI 使用
  </p>
</div>

<hr>

<details open>
  <summary><strong>目录</strong></summary>
  <ul>
    <li><a href="#v0.1.0a">v0.1.0a — 2025-11-08</a></li>
  </ul>
</details>

<hr>

<h2 id="v0.1.0a">v0.1.0a <small style="color:#888;font-weight:normal;">2025‑11‑08</small></h2>

<blockquote>
  <p><strong>Alpha 首个节点</strong>：统一接口与数据模型，覆盖 Chroma / Pinecone / Weaviate 三种适配器，支持库用法、HTTP 服务与 CLI 基础能力。</p>
</blockquote>

<div>
  <h3>✨ 新增</h3>
  <ul>
    <li>统一客户端接口（同步/异步）与数据模型：<code>create_client</code>、<code>VectorRecord</code>、<code>SearchQuery</code>、<code>SearchResult</code>、<code>Stats</code> 等。</li>
    <li>适配器：<code>Chroma</code>、<code>Pinecone</code>、<code>Weaviate</code>（按配置启用 SDK，未配置时回退占位行为）。</li>
    <li>索引管理：<code>initialize</code>、<code>create_or_open_index</code>、<code>drop_index</code>、<code>optimize_index</code>。</li>
    <li>写入与删除：<code>upsert</code>、<code>upsert_texts</code>、<code>delete</code>、<code>delete_by_filter</code>、<code>ttl_cleanup</code>。</li>
    <li>检索与统计：向量/混合检索入口 <code>search</code>，以及 <code>stats</code>。</li>
    <li>CLI 与 HTTP 服务骨架（同步/异步端点、OpenAPI 导出）。</li>
  </ul>
</div>

<div>
  <h3>🛠️ 变更</h3>
  <ul>
    <li>README：完善 QuickStart、Provider 配置与使用说明，补充外部接口一览。</li>
    <li>示例：提供 <code>examples/config.yaml</code> 与 <code>examples/quickstart.py</code>，便于本地快速验证。</li>
  </ul>
</div>

<div>
  <h3>📌 兼容性与备注</h3>
  <ul>
    <li>Alpha 阶段接口稳定性仍可能调整，但会优先保持数据模型与异常契约不变。</li>
    <li>Weaviate 需显式提供 <code>host</code>/<code>api_key</code> 才会启用真实后端；否则按占位逻辑返回。</li>
  </ul>
</div>

<div>
  <h3>⬆️ 升级指引</h3>
  <ol>
    <li>准备配置（ENV > YAML/JSON > 默认值），确保 <code>provider</code> 与 <code>dimension/metric</code> 正确。</li>
    <li>调用 <code>create_client(config)</code> 并执行 <code>initialize()</code> 与 <code>create_or_open_index()</code>。</li>
    <li>按需使用 <code>upsert</code>/<code>upsert_texts</code> 写入与 <code>search</code> 检索，最后 <code>stats()</code> 校验。</li>
  </ol>
</div>

<hr>

<p align="right" style="color:#888;">
  采用 <a href="https://keepachangelog.com/zh-CN/1.1.0/">Keep a Changelog</a> 风格（结合 HTML 展示）。
  版本遵循 <a href="https://semver.org/lang/zh-CN/">SemVer</a>（预发布标记：alpha）。
</p>

