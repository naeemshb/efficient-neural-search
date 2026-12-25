"""BM25 candidate generation with deterministic tie-breaking."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from efficient_search.ioutil import sha256_json

_WORD = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase Unicode word tokens, no stemming, no stop-word removal."""
    return _WORD.findall(text.lower())


class BM25Index:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        from rank_bm25 import BM25Okapi

        # Ascending document id (string order) is the canonical order and the tie-break.
        self.doc_ids = sorted(docs)
        self.bm25 = BM25Okapi([tokenize(docs[d]) for d in self.doc_ids], k1=k1, b=b)

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float64)
        return top_k_with_ties(self.doc_ids, scores, top_k)


def top_k_with_ties(doc_ids: list[str], scores: np.ndarray, top_k: int) -> list[tuple[str, float]]:
    """Highest scores first; equal scores ordered by ascending position in sorted ``doc_ids``."""
    order = np.lexsort((np.arange(len(doc_ids)), -scores))[:top_k]
    return [(doc_ids[i], float(scores[i])) for i in order]


def build_candidates(
    index: BM25Index, queries: dict[str, str], query_ids: list[str], top_k: int
) -> list[dict[str, Any]]:
    rows = []
    for qid in query_ids:
        hits = index.search(queries[qid], top_k)
        doc_ids = [d for d, _ in hits]
        if len(doc_ids) != top_k or len(set(doc_ids)) != top_k:
            raise RuntimeError(f"query {qid}: expected {top_k} distinct candidates")
        rows.append({"query_id": qid, "doc_ids": doc_ids, "scores": [s for _, s in hits]})
    return rows


def candidates_fingerprint(rows: list[dict[str, Any]]) -> str:
    return sha256_json([[r["query_id"], r["doc_ids"]] for r in rows])


def recall_at_k(rows: list[dict[str, Any]], qrels: dict[str, set[str]]) -> dict[str, float]:
    recalls, misses = [], 0
    for row in rows:
        positives = qrels[row["query_id"]]
        found = len(positives & set(row["doc_ids"]))
        recalls.append(found / len(positives))
        misses += found == 0
    return {
        "queries": len(rows),
        "recall": float(np.mean(recalls)),
        "fraction_no_hit": misses / len(rows),
    }
