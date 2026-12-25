"""Training lists: every known positive plus the highest-ranked unjudged BM25 documents."""

from __future__ import annotations

import random
from typing import Any


def build_training_list(
    query_id: str, positives: set[str], bm25_doc_ids: list[str], size: int, seed: int
) -> dict[str, Any]:
    pos = sorted(positives)
    target = max(size, len(pos) + 1)  # at least one distractor even with many positives
    distractors = [d for d in bm25_doc_ids if d not in positives][: target - len(pos)]
    if len(pos) + len(distractors) != target:
        raise RuntimeError(f"query {query_id}: not enough BM25 distractors")
    docs = pos + distractors
    random.Random(f"{seed}:{query_id}").shuffle(docs)
    if len(set(docs)) != len(docs):
        raise RuntimeError(f"query {query_id}: duplicate documents in list")
    return {
        "query_id": query_id,
        "doc_ids": docs,
        "labels": [int(d in positives) for d in docs],
        "positives_outside_bm25": sorted(positives - set(bm25_doc_ids)),
    }
