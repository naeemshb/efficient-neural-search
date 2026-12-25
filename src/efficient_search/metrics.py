"""Ranking metrics with binary relevance and paired bootstrap intervals.

Conventions: scores sort descending, ties break by ascending document id
(string order).  Ideal DCG uses every known relevant document, including ones
that retrieval missed, so a retrieval miss scores zero.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def rank_documents(doc_ids: Sequence[str], scores: Sequence[float]) -> list[str]:
    if len(doc_ids) != len(scores):
        raise ValueError("doc_ids and scores differ in length")
    if any(not math.isfinite(s) for s in scores):
        raise ValueError("non-finite score")
    return [d for d, _ in sorted(zip(doc_ids, scores), key=lambda p: (-p[1], p[0]))]


def ndcg_at_k(ranked: Sequence[str], positives: set[str], k: int = 10) -> float:
    if not positives:
        raise ValueError("query without positives")
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in positives)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(positives), k)))
    return dcg / idcg


def mrr_at_k(ranked: Sequence[str], positives: set[str], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if d in positives:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(ranked: Sequence[str], positives: set[str], k: int = 10) -> float:
    return len(positives & set(ranked[:k])) / len(positives)


def per_query_metrics(
    rankings: Mapping[str, Sequence[str]], qrels: Mapping[str, set[str]], k: int = 10
) -> dict[str, dict[str, float]]:
    """Unrounded metrics for every query in ``rankings``."""
    return {
        qid: {
            f"ndcg@{k}": ndcg_at_k(ranked, qrels[qid], k),
            f"mrr@{k}": mrr_at_k(ranked, qrels[qid], k),
            f"recall@{k}": recall_at_k(ranked, qrels[qid], k),
        }
        for qid, ranked in rankings.items()
    }


def mean_metrics(per_query: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    names = next(iter(per_query.values())).keys()
    return {n: float(np.mean([m[n] for m in per_query.values()])) for n in names}


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], seed: int = 2026, samples: int = 10000
) -> dict[str, float]:
    """Mean of ``a - b`` with a paired percentile 95% interval over query resamples."""
    a_arr, b_arr = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a_arr.shape != b_arr.shape or a_arr.ndim != 1:
        raise ValueError("paired inputs must be 1-D and equally long")
    diff = a_arr - b_arr
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(samples, len(diff)))
    means = diff[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "mean_difference": float(diff.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "queries": len(diff),
        "samples": samples,
        "seed": seed,
    }


def grouped_paired_bootstrap(
    a: Sequence[float], b: Sequence[float], groups: Sequence[Sequence[int]],
    seed: int = 2026, samples: int = 10000,
) -> dict[str, float]:
    """Sensitivity analysis: resample whole groups of dependent queries instead of queries."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    sums = np.array([diff[list(g)].sum() for g in groups])
    sizes = np.array([len(g) for g in groups], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), size=(samples, len(groups)))
    means = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "mean_difference": float(diff.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "groups": len(groups),
        "samples": samples,
        "seed": seed,
    }
