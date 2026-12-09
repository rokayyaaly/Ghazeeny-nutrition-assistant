"""BM25 (Okapi) keyword scoring, implemented from scratch with an inverted index.

    score(q, d) = sum over query terms t of
        idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))        (always >= 0)

Raw BM25 has no upper bound, so on its own it says little about *how good* a
match is. `max_score` returns the highest value the query could ever reach
(tf -> infinity, |d| -> 0), which lets the caller report
`normalized = raw / max_score`, a score in [0, 1) that is comparable across
queries ("how much of the achievable lexical match did this chunk get?").
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        if k1 < 0 or not 0.0 <= b <= 1.0:
            raise ValueError("k1 must be >= 0 and b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self.n_docs = 0
        self.avgdl = 1.0
        self._doc_len = np.zeros(0, dtype=np.float32)
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._idf: dict[str, float] = {}

    @classmethod
    def build(cls, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> "BM25Index":
        """Index already-tokenised documents (each a list of terms)."""
        index = cls(k1=k1, b=b)
        index.n_docs = len(docs)
        if index.n_docs == 0:
            return index

        lengths = np.fromiter((len(d) for d in docs), dtype=np.float32, count=index.n_docs)
        index._doc_len = lengths
        mean = float(lengths.mean())
        index.avgdl = mean if mean > 0 else 1.0

        postings: dict[str, tuple[list[int], list[int]]] = {}
        for doc_id, terms in enumerate(docs):
            for term, tf in Counter(terms).items():
                ids, tfs = postings.setdefault(term, ([], []))
                ids.append(doc_id)
                tfs.append(tf)
        for term, (ids, tfs) in postings.items():
            index._postings[term] = (np.asarray(ids, dtype=np.int64),
                                     np.asarray(tfs, dtype=np.float32))
            df = len(ids)
            index._idf[term] = math.log(1.0 + (index.n_docs - df + 0.5) / (df + 0.5))
        return index

    # ------------------------------------------------------------------ query

    def known_terms(self, query_terms: Sequence[str]) -> list[str]:
        """Unique query terms that occur somewhere in the corpus (order kept)."""
        return [t for t in dict.fromkeys(query_terms) if t in self._postings]

    def score(self, query_terms: Sequence[str]) -> np.ndarray:
        """Raw BM25 score of every document (zeros for no match / empty query)."""
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if self.n_docs == 0:
            return scores
        for term in self.known_terms(query_terms):
            ids, tfs = self._postings[term]
            norm = self.k1 * (1.0 - self.b + self.b * self._doc_len[ids] / self.avgdl)
            scores[ids] += self._idf[term] * tfs * (self.k1 + 1.0) / (tfs + norm)
        return scores

    def max_score(self, query_terms: Sequence[str]) -> float:
        """Upper bound of `score` for this query (0 if no term is in the corpus)."""
        return float(sum(self._idf[t] for t in self.known_terms(query_terms)) * (self.k1 + 1.0))

    def normalized(self, raw_scores: np.ndarray, query_terms: Sequence[str]) -> np.ndarray:
        """raw / max_score, clipped to [0, 1]."""
        bound = self.max_score(query_terms)
        if bound <= 0:
            return np.zeros_like(raw_scores, dtype=np.float32)
        return np.clip(raw_scores / bound, 0.0, 1.0).astype(np.float32)
