from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Set, Deque

import hashlib
import json
import threading
import time
from collections import OrderedDict, deque

from .metrics import increment_counter, observe_histogram


class Scorer:
    """Hybrid search scorer with simple BM25-based keyword signal.

    Intended responsibilities:
    - Accept vector similarity candidates and optional keyword signal
    - Combine multiple signals into a final score
    - Provide configurable weighting strategy

    Notes
    -----
    - Keyword signal is computed via BM25 on the candidate set only, then
      normalized到 [0, 1] 与相似度加权融合：
      ``final = alpha * similarity + beta * bm25_norm``。
    """

    def __init__(self, *, alpha: float = 0.7, beta: float = 0.3) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)

    def rerank(
        self,
        candidates: List[Tuple[str, float, Optional[str], Dict]],
        *,
        keyword: Optional[str] = None,
        kw_index: Optional["KeywordIndex"] = None,
    ) -> List[Tuple[str, float, Dict, Optional[str]]]:
        """Rerank hybrid candidates using a simple weighted blend.

        Parameters
        ----------
        candidates:
            Items shaped as ``(id, similarity_score, document, metadata)``.
            "similarity_score" is a higher-is-better value (e.g., cosine sim).
        keyword:
            Optional keyword string used to compute a naive keyword signal.

        Returns
        -------
        List[Tuple[str, float, Dict, Optional[str]]]
            Sorted list of ``(id, final_score, metadata, document)`` in
            descending score order.

        Notes
        -----
        - Keyword signal使用候选集合上的本地 BM25（Okapi）计算，再做 max 归一化。
        - 最终得分：``alpha * similarity + beta * bm25_norm``。
        """
        if not candidates:
            return []

        # Prefer global KeywordIndex when provided; restrict scores to candidate ids.
        if kw_index is not None and isinstance(keyword, str) and keyword.strip():
            try:
                scores_map = kw_index.score(keyword)
            except Exception:
                scores_map = {}
            kw_scores_raw = [float(scores_map.get(candidates[i][0], 0.0)) for i in range(len(candidates))]
        else:
            kw_scores_raw = _bm25_scores_from_candidates(candidates, keyword)

        # Normalize keyword scores to [0,1]
        max_kw = max(kw_scores_raw) if kw_scores_raw else 0.0
        if max_kw > 0.0:
            kw_scores = [s / max_kw for s in kw_scores_raw]
        else:
            kw_scores = [0.0 for _ in kw_scores_raw]

        # Blend to final scores
        blended: List[Tuple[str, float, Dict, Optional[str]]] = []
        a = float(self.alpha)
        b = float(self.beta)
        for idx, (cid, sim, doc, meta) in enumerate(candidates):
            try:
                sim_f = float(sim)
            except Exception:
                sim_f = 0.0
            kw_f = kw_scores[idx] if idx < len(kw_scores) else 0.0
            final_score = a * sim_f + b * kw_f
            out_meta = meta if isinstance(meta, dict) else {}
            blended.append((cid, float(final_score), out_meta, doc))

        blended.sort(key=lambda x: x[1], reverse=True)
        return blended


class CandidateCache:
    """In-memory LRU cache with TTL for ANN candidate sets.

    The cache is process-local and thread-safe. It is designed for short-lived
    caching of nearest-neighbor candidate IDs and similarity scores prior to
    hybrid re-ranking.

    Parameters
    ----------
    max_entries : int, default 1024
        Maximum number of entries to keep. When capacity is exceeded, the least
        recently used entry is evicted.
    ttl_seconds : float, default 30.0
        Time-to-live for each entry. Expired entries are treated as misses and
        purged on access/mutation.

    Notes
    -----
    - Metrics are emitted via `vecdb.metrics.increment_counter`:
      - candidate_cache_hits_total
      - candidate_cache_misses_total
      - candidate_cache_evictions_total
    """

    def __init__(self, max_entries: int = 1024, ttl_seconds: float = 30.0) -> None:
        self._max_entries = int(max_entries)
        self._ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._store: "OrderedDict[str, Tuple[float, Any]]" = OrderedDict()

    def _purge_expired_unlocked(self) -> None:
        if not self._store:
            return
        now = time.monotonic()
        expired_keys: List[str] = []
        for k, (exp_ts, _value) in self._store.items():
            if exp_ts <= now:
                expired_keys.append(k)
        for k in expired_keys:
            self._store.pop(k, None)

    def get(self, key: str) -> Optional[Any]:
        """Return cached value if present and not expired; otherwise None."""
        if not key:
            return None
        with self._lock:
            self._purge_expired_unlocked()
            item = self._store.get(key)
            if item is None:
                increment_counter("candidate_cache_misses_total", 1.0)
                return None
            exp_ts, value = item
            if exp_ts <= time.monotonic():
                # expire on access
                self._store.pop(key, None)
                increment_counter("candidate_cache_misses_total", 1.0)
                return None
            # mark as recently used
            self._store.move_to_end(key, last=True)
            increment_counter("candidate_cache_hits_total", 1.0)
            return value

    def set(self, key: str, value: Any) -> None:
        """Insert or update a cache entry, enforcing LRU capacity and TTL."""
        if not key:
            return
        exp_ts = time.monotonic() + self._ttl_seconds
        with self._lock:
            self._purge_expired_unlocked()
            self._store[key] = (exp_ts, value)
            self._store.move_to_end(key, last=True)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)
                increment_counter("candidate_cache_evictions_total", 1.0)

    def clear(self) -> None:
        """Remove all entries from the cache."""
        with self._lock:
            self._store.clear()

    def size(self) -> int:
        """Return the current number of entries (including not-yet-purged)."""
        with self._lock:
            self._purge_expired_unlocked()
            return len(self._store)


def _tokenize(text: str) -> List[str]:
    """Lowercase whitespace tokenization (language-agnostic baseline)."""
    return [t for t in text.lower().split() if t]


class KeywordIndex:
    """In-memory inverted index with BM25 scoring.

    This minimal implementation supports:
    - add(doc_id, text): index or replace a document's tokens
    - remove(doc_id): remove a document from the index
    - score(query_text): compute BM25 scores for all documents

    Notes
    -----
    - Tokenization uses the module-level `_tokenize` (lowercase, whitespace).
    - Adding a document with an existing id replaces the previous content.
    - Empty/None text is treated as removal (no tokens indexed).
    """

    def __init__(
        self,
        *,
        k1: float = 1.2,
        b: float = 0.75,
        stopwords: Optional[Set[str]] = None,
        max_docs: Optional[int] = None,
    ) -> None:
        self._k1 = float(k1)
        self._b = float(b)
        # 停用词（小写）
        self._stopwords: Optional[Set[str]] = (
            {s.lower() for s in stopwords} if stopwords else None
        )
        # 容量上限（按文档数），None 表示无限
        self._max_docs: Optional[int] = int(max_docs) if max_docs is not None else None
        # 插入顺序队列，用于 FIFO 逐出
        self._order: Deque[str] = deque()
        # doc_id -> tokens list
        self._docs: Dict[str, List[str]] = {}
        # term -> {doc_id: term_frequency}
        self._postings: Dict[str, Dict[str, int]] = {}

    def add(self, doc_id: str, text: Optional[str]) -> None:
        """Add or replace a document by id.

        Parameters
        ----------
        doc_id : str
            Unique document identifier.
        text : Optional[str]
            Document content; None/empty removes any existing content.
        """
        if not isinstance(doc_id, str) or not doc_id:
            return
        if text is None or not str(text).strip():
            self.remove(doc_id)
            return

        tokens = _tokenize(str(text))
        if self._stopwords:
            tokens = [t for t in tokens if t not in self._stopwords]
        # Remove previous state first (replace semantics)
        if doc_id in self._docs:
            self.remove(doc_id)

        # 容量控制：超限时逐出最早插入的文档
        if self._max_docs is not None:
            while len(self._docs) >= self._max_docs:
                if not self._order:
                    break
                victim = self._order.popleft()
                if victim and victim in self._docs:
                    self.remove(victim)
                    increment_counter("keyword_index_evictions_total", 1.0)

        self._docs[doc_id] = tokens
        self._order.append(doc_id)
        if not tokens:
            return
        # Update postings with term frequencies
        from collections import Counter

        tf = Counter(tokens)
        for term, count in tf.items():
            bucket = self._postings.get(term)
            if bucket is None:
                bucket = {}
                self._postings[term] = bucket
            bucket[doc_id] = int(count)
        # metrics
        increment_counter("keyword_index_add_total", 1.0)
        increment_counter("keyword_index_tokens_total", float(len(tokens)))
        observe_histogram("keyword_index_tokens_per_doc", float(len(tokens)))

    def remove(self, doc_id: str) -> None:
        """Remove a document from the index (no-op if absent)."""
        toks = self._docs.pop(doc_id, None)
        if not toks:
            return
        # 从队列中移除该 doc_id（若存在）
        try:
            self._order.remove(doc_id)
        except ValueError:
            pass
        from collections import Counter

        tf = Counter(toks)
        for term in tf.keys():
            bucket = self._postings.get(term)
            if not bucket:
                continue
            bucket.pop(doc_id, None)
            if not bucket:
                # prune empty posting list
                self._postings.pop(term, None)
        increment_counter("keyword_index_remove_total", 1.0)

    def score(self, query_text: Optional[str]) -> Dict[str, float]:
        """Compute BM25 scores for all documents against a query.

        Parameters
        ----------
        query_text : Optional[str]
            Query string; when None/empty, returns empty scores.

        Returns
        -------
        Dict[str, float]
            Mapping from doc_id to raw BM25 scores (not normalized).
        """
        if not (isinstance(query_text, str) and query_text.strip()):
            return {}
        query_terms = list({t for t in _tokenize(query_text)})
        if self._stopwords:
            query_terms = [t for t in query_terms if t not in self._stopwords]
        if not query_terms:
            return {}

        # Corpus stats
        doc_ids = list(self._docs.keys())
        if not doc_ids:
            return {}
        doc_lengths = {d: len(self._docs[d]) for d in doc_ids}
        non_empty = [l for l in doc_lengths.values() if l > 0]
        if non_empty:
            avgdl = sum(non_empty) / float(len(non_empty))
        else:
            avgdl = 1.0
        N = sum(1 for d in doc_ids if doc_lengths[d] > 0)
        if N == 0:
            return {}

        # IDF per term using Okapi formulation with +1 guard
        import math

        idf: Dict[str, float] = {}
        for term in query_terms:
            df = len(self._postings.get(term, {}))
            idf[term] = math.log((N - df + 0.5) / (df + 0.5) + 1.0)

        # Accumulate scores per document
        scores: Dict[str, float] = {}
        for term in query_terms:
            posting = self._postings.get(term)
            if not posting:
                continue
            idf_t = idf[term]
            for d, tf in posting.items():
                dl = float(doc_lengths.get(d, 0))
                if dl <= 0:
                    continue
                denom = tf + self._k1 * (1.0 - self._b + self._b * (dl / avgdl))
                add = idf_t * ((tf * (self._k1 + 1.0)) / denom)
                scores[d] = float(scores.get(d, 0.0) + add)
        return scores

    def size(self) -> int:
        """Return the number of indexed documents.

        Returns
        -------
        int
            Count of currently stored document entries (including empty-token
            entries that were added and kept for replacement semantics).
        """
        return len(self._docs)

    def clear(self) -> None:
        """Remove all documents and postings from the index.

        Notes
        -----
        - This resets internal structures: document order, doc store, and
          term postings. Capacity and parameters remain unchanged.
        """
        self._order.clear()
        self._docs.clear()
        self._postings.clear()


def _bm25_scores_from_candidates(
    candidates: List[Tuple[str, float, Optional[str], Dict]],
    keyword: Optional[str],
) -> List[float]:
    """Compute BM25 scores for each candidate document against the keyword.

    The computation is local to the candidate set (N is the number of
    candidate documents with non-empty text). When keyword is empty or None,
    returns zeros.

    Returns
    -------
    List[float]
        Raw BM25 scores (not normalized).
    """
    if not (isinstance(keyword, str) and keyword.strip()):
        return [0.0 for _ in candidates]

    query_terms = list({t for t in _tokenize(keyword)})  # unique terms
    if not query_terms:
        return [0.0 for _ in candidates]

    docs_tokens: List[List[str]] = []
    for _id, _sim, _doc, _meta in candidates:
        if isinstance(_doc, str) and _doc.strip():
            docs_tokens.append(_tokenize(_doc))
        else:
            docs_tokens.append([])

    # BM25 parameters
    k1 = 1.2
    b = 0.75

    # Document stats
    doc_lengths = [len(toks) for toks in docs_tokens]
    non_empty_lengths = [dl for dl in doc_lengths if dl > 0]
    if non_empty_lengths:
        avgdl = sum(non_empty_lengths) / float(len(non_empty_lengths))
    else:
        avgdl = 1.0

    N = sum(1 for dl in doc_lengths if dl > 0)
    if N == 0:
        return [0.0 for _ in candidates]

    # Document frequency for terms
    df: Dict[str, int] = {}
    for term in query_terms:
        count = 0
        for toks in docs_tokens:
            if term in toks:
                count += 1
        df[term] = count

    # Precompute IDF
    import math

    idf: Dict[str, float] = {}
    for term in query_terms:
        n_t = df.get(term, 0)
        # Okapi IDF with +1 to avoid negative for edge cases
        idf_val = math.log((N - n_t + 0.5) / (n_t + 0.5) + 1.0)
        idf[term] = idf_val

    # Score each document
    scores: List[float] = []
    for idx, toks in enumerate(docs_tokens):
        if not toks:
            scores.append(0.0)
            continue
        dl = float(doc_lengths[idx])
        score = 0.0
        if dl <= 0.0:
            scores.append(0.0)
            continue
        for term in query_terms:
            tf = float(toks.count(term))
            if tf <= 0.0:
                continue
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf[term] * ((tf * (k1 + 1.0)) / denom)
        scores.append(float(score))
    return scores


def make_query_key(
    *,
    model: Optional[str],
    query_text: Optional[str],
    query_vector: Optional[List[float]],
    metadata_filter: Optional[Dict[str, Any]] = None,
) -> str:
    """Create a stable cache key for ANN candidates.

    Parameters
    ----------
    model : Optional[str]
        Embedding model name or identifier.
    query_text : Optional[str]
        Query text if provided (mutually exclusive with `query_vector`).
    query_vector : Optional[List[float]]
        Pre-computed query vector if provided (mutually exclusive with `query_text`).
    metadata_filter : Optional[Dict[str, Any]]
        Unified filter DSL payload; will be normalized with sorted keys.

    Returns
    -------
    str
        A hex digest key derived from inputs.

    Notes
    -----
    - Text and vector不会同时出现；如果同时出现，将优先使用 `query_vector` 的哈希。
    - 为避免浮点序列化差异，向量以 `repr` 与长度信息共同参与哈希。
    """
    hasher = hashlib.sha256()
    model_s = model or ""
    hasher.update(model_s.encode("utf-8", errors="ignore"))

    if query_vector is not None:
        vec_repr = repr(tuple(float(x) for x in query_vector))
        hasher.update(f"|vec|len={len(query_vector)}|".encode("utf-8"))
        hasher.update(vec_repr.encode("utf-8"))
    else:
        txt = (query_text or "").strip()
        hasher.update("|txt|".encode("utf-8"))
        hasher.update(txt.encode("utf-8", errors="ignore"))

    if metadata_filter:
        try:
            # Deterministic JSON with sorted keys
            mjson = json.dumps(metadata_filter, sort_keys=True, separators=(",", ":"))
        except Exception:
            mjson = repr(metadata_filter)
        hasher.update("|filter|".encode("utf-8"))
        hasher.update(mjson.encode("utf-8"))

    return hasher.hexdigest()


__all__ = ["Scorer", "CandidateCache", "KeywordIndex", "make_query_key"]


