from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import hashlib
import json
import threading
import time
from collections import OrderedDict

from .metrics import increment_counter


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


__all__ = ["Scorer", "CandidateCache", "make_query_key"]


