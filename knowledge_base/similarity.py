"""Vector math and ranking primitives, implemented by hand (no vector DB, no
retrieval framework): cosine similarity, Top-K ranking, min-max normalisation,
weighted score fusion and reciprocal rank fusion.

Every function defines its behaviour for empty inputs and zero vectors, because
real documents produce both (an empty chunk, a query made only of stopwords).
"""
from __future__ import annotations

from typing import Hashable, Mapping, Sequence

import numpy as np

EPS = 1e-12


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Scale vector(s) to unit length. Zero vectors stay zero (no NaN)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms > EPS, norms, 1.0)
    out = arr / safe
    return np.where(norms > EPS, out, 0.0).astype(np.float32)


def cosine_similarity(query: np.ndarray, matrix: np.ndarray,
                      norms: np.ndarray | None = None) -> np.ndarray:
    """Cosine similarity between one query vector and every row of `matrix`.

        cos(q, m) = (q . m) / (|q| * |m|)

    * Returns an array of shape (n_rows,), values in [-1, 1].
    * A zero query, or a zero row, gives similarity 0 (never NaN/inf).
    * `norms` may carry precomputed row norms to avoid recomputing them per query.
    * Raises ValueError on a dimension mismatch or non-finite values.
    """
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    m = np.asarray(matrix, dtype=np.float32)
    if m.size == 0:
        return np.zeros(m.shape[0] if m.ndim >= 1 else 0, dtype=np.float32)
    if m.ndim != 2 or m.shape[1] != q.shape[0]:
        raise ValueError(f"dimension mismatch: query has {q.shape[0]} dims, "
                         f"matrix has shape {m.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("query vector contains NaN or infinity")

    q_norm = float(np.linalg.norm(q))
    if q_norm <= EPS:
        return np.zeros(m.shape[0], dtype=np.float32)
    row_norms = np.linalg.norm(m, axis=1) if norms is None else np.asarray(norms, dtype=np.float32)
    dots = m @ q
    denom = row_norms * q_norm
    out = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > EPS)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def top_k_indices(scores: np.ndarray, k: int, min_score: float | None = None) -> np.ndarray:
    """Indices of the k highest scores, best first.

    * Ties are broken by lower index, so results are deterministic.
    * NaN/inf scores are ignored.
    * With `min_score`, only scores strictly greater than it are eligible.
    * k <= 0 or no eligible scores gives an empty array; k > n returns all eligible.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if k <= 0 or s.size == 0:
        return np.zeros(0, dtype=np.int64)
    eligible = np.isfinite(s)
    if min_score is not None:
        eligible &= s > min_score
    idx = np.flatnonzero(eligible)
    if idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.lexsort((idx, -s[idx]))          # primary: score desc, secondary: index asc
    return idx[order[:k]].astype(np.int64)


def minmax_normalize(values: Mapping[Hashable, float]) -> dict[Hashable, float]:
    """Rescale scores to [0, 1]. If all scores are equal they become 1.0 when
    positive (everything is equally the best) and 0.0 otherwise."""
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < EPS:
        return {k: (1.0 if hi > 0 else 0.0) for k in values}
    span = hi - lo
    return {k: (v - lo) / span for k, v in values.items()}


def weighted_fusion(semantic: Mapping[Hashable, float], keyword: Mapping[Hashable, float],
                    alpha: float = 0.5) -> dict[Hashable, float]:
    """alpha * norm(semantic) + (1 - alpha) * norm(keyword), over the union of ids.
    Each side is min-max normalised first so cosine and BM25 become comparable;
    an id missing from one side contributes 0 for that side."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    sem = minmax_normalize(semantic)
    kw = minmax_normalize(keyword)
    return {i: alpha * sem.get(i, 0.0) + (1.0 - alpha) * kw.get(i, 0.0)
            for i in set(sem) | set(kw)}


def reciprocal_rank_fusion(rankings: Sequence[Sequence[Hashable]],
                           k: int = 60) -> dict[Hashable, float]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank(d)),
    rank starting at 1. Needs no score normalisation, which is why it is the
    default way to combine cosine and BM25 rankings. Empty rankings are fine."""
    if k < 0:
        raise ValueError("k must be non-negative")
    fused: dict[Hashable, float] = {}
    for ranking in rankings:
        seen: set[Hashable] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused
