from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import math
import re


def _similarity_from_distance(distance: float) -> float:
    # 将“距离”统一映射为 (0,1] 的相似度，数值越大越相似；保持与不同度量的单调性
    # 采用 1/(1+d) 以避免出现负分或>1 的异常值
    try:
        d = float(distance)
        if d < 0:
            return 0.0
        return 1.0 / (1.0 + d)
    except Exception:
        return 0.0


def _keyword_score(text: Optional[str], query: str) -> float:
    """极简关键词计分：按子串出现次数计分（大小写不敏感）。

    说明：
    - 该实现不做分词，仅用于 MVP 原型；中文/无空格语言同样适用（子串匹配）。
    - 后续可替换为 BM25/倒排方案。
    """
    if not isinstance(text, str) or not query:
        return 0.0
    t = text.lower()
    q = query.lower()
    if not q:
        return 0.0
    # 统计非重叠出现次数
    count = 0
    start = 0
    while True:
        idx = t.find(q, start)
        if idx == -1:
            break
        count += 1
        start = idx + len(q)
    return float(count)


def _extract_units(text: str) -> List[str]:
    """提取混合单元：
    - 英文与数字：按连续词作为一个 token
    - 中文（CJK）：按单字作为一个 token
    """
    units: List[str] = []
    if not text:
        return units
    pattern = re.compile(r"([\u4e00-\u9fff])|([A-Za-z0-9]+)")
    for m in pattern.finditer(text.lower()):
        cjk = m.group(1)
        lat = m.group(2)
        if cjk:
            units.append(cjk)
        elif lat:
            units.append(lat)
    return units


def _tokenize_for_bm25(text: Optional[str]) -> List[str]:
    """为 BM25 生成 token：
    - 直接包含英文/数字的词元
    - 对连续中文字符生成字双连（bigram），提升无空格语言可检索性
    """
    if not isinstance(text, str) or not text:
        return []
    units = _extract_units(text)
    tokens: List[str] = []
    # 英文/数字词元直接加入
    tokens.extend([u for u in units if len(u) > 1 or (u and not re.match(r"[\u4e00-\u9fff]", u))])
    # 为中文字符生成 bigram
    cjk_flags = [bool(re.match(r"[\u4e00-\u9fff]", u)) for u in units]
    for i in range(len(units) - 1):
        if cjk_flags[i] and cjk_flags[i + 1]:
            tokens.append(units[i] + units[i + 1])
    return tokens


def _bm25_scores(docs: List[Optional[str]], query: str, *, k1: float = 1.5, b: float = 0.75) -> List[float]:
    """在候选文档集合上计算 BM25 分数（轻量实现）。

    - 仅使用查询涉及的 token 以降低计算量
    - 文档集合规模通常为 candidate_k（默认 200），开销可控
    """
    query_tokens = _tokenize_for_bm25(query)
    if not query_tokens:
        return [0.0 for _ in docs]

    # 只考虑查询中的 token（集合）
    q_terms = list(dict.fromkeys(query_tokens).keys())

    # 文档分词与统计
    doc_tokens: List[List[str]] = []
    doc_len: List[int] = []
    term_dfs: Dict[str, int] = {t: 0 for t in q_terms}

    for d in docs:
        toks = _tokenize_for_bm25(d)
        doc_tokens.append(toks)
        doc_len.append(len(toks))
        if toks:
            present = set(t for t in q_terms if t in set(toks))
            for t in present:
                term_dfs[t] += 1

    N = len(docs) if docs else 1
    avgdl = (sum(doc_len) / N) if N > 0 else 0.0
    if avgdl <= 0:
        return [0.0 for _ in docs]

    # 预计算 idf
    idf: Dict[str, float] = {}
    for t in q_terms:
        df = term_dfs.get(t, 0)
        # 使用常见 BM25 idf 公式（加 1 防止负值极端）
        idf[t] = math.log((N - df + 0.5) / (df + 0.5) + 1.0)

    scores: List[float] = []
    for idx, toks in enumerate(doc_tokens):
        if not toks:
            scores.append(0.0)
            continue
        tf: Dict[str, int] = {}
        for token in toks:
            if token in tf:
                tf[token] += 1
            else:
                tf[token] = 1
        dl = doc_len[idx]
        score = 0.0
        for t in q_terms:
            f = tf.get(t, 0)
            if f == 0:
                continue
            denom = f + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf[t] * ((f * (k1 + 1.0)) / denom)
        scores.append(float(score))
    return scores


def rerank_candidates(
    candidates: List[Tuple[str, float, Optional[str], Dict]],
    *,
    alpha: float = 0.7,
    beta: float = 0.3,
    keyword: Optional[str] = None,
) -> List[Tuple[str, float, Dict, Optional[str]]]:
    """对候选集合进行线性加权重排。

    参数：
    - candidates: 列表元素为 (id, distance, document, metadata)
    - alpha/beta: 权重，满足 alpha+beta≈1 更易解释
    - keyword: 关键词字符串；为空时仅按相似度排序

    返回：按降序重排后的列表，元素为 (id, score, metadata, document)
    """
    scored: List[Tuple[str, float, Dict, Optional[str]]] = []
    if not candidates:
        return scored

    # 先计算相似度
    sims: List[float] = []
    docs: List[Optional[str]] = []
    for _id, dist, doc, _meta in candidates:
        sims.append(_similarity_from_distance(dist))
        docs.append(doc)

    # 关键词打分：优先使用 BM25；若 keyword 为空则仅按相似度
    if keyword:
        kws = _bm25_scores(docs, keyword)
    else:
        kws = [0.0 for _ in candidates]

    # 归一化关键词分（避免长文天然偏高）
    max_kw = max(kws) if kws else 0.0
    for idx, item in enumerate(candidates):
        _id, _dist, _doc, _meta = item
        sim = sims[idx] if idx < len(sims) else 0.0
        if keyword:
            kw_raw = kws[idx] if idx < len(kws) else 0.0
            kw = (kw_raw / max_kw) if max_kw > 0 else 0.0
            score = alpha * sim + beta * kw
        else:
            score = sim
        scored.append((_id, float(score), _meta, _doc))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


__all__ = ["rerank_candidates"]


