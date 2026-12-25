"""Milestone 1 data plumbing: training lists, development lists and teacher score caching."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from efficient_search import lists
from efficient_search.ioutil import RESULTS, atomic_write_json
from efficient_search.pilot import (
    TEACHER_RUNTIME,
    Context,
    _span_summary,
    _teacher_cache,
    build_spans,
    peak_rss_mib,
)

M1_DIR = RESULTS / "milestone1"


def fit_lists(ctx: Context) -> list[dict[str, Any]]:
    """One list of ten per fitting query: all positives plus top unjudged BM25 documents."""
    return [
        lists.build_training_list(
            q, ctx.ds.train_qrels[q], ctx.cands["fit"][q]["doc_ids"], 10, ctx.cfg["split"]["seed"]
        )
        for q in ctx.split["fit_ids"]
    ]


def split_lists(ctx: Context, split: str) -> list[tuple[str, list[str]]]:
    if split == "fit":
        return [(item["query_id"], item["doc_ids"]) for item in fit_lists(ctx)]
    if split == "dev":
        return [(q, ctx.cands["dev"][q]["doc_ids"]) for q in ctx.split["dev_ids"]]
    raise SystemExit("test scoring is reserved for the frozen final evaluation")


def load_tokenizers(ctx: Context):
    from efficient_search import student as S
    from efficient_search import teacher as T

    return T.TeacherTokenizer(ctx.cfg["teacher"]), S.load_tokenizer(ctx.cfg["student"])


def cached_teacher_scores(ctx: Context, pair_lists, spans) -> dict[str, list[float]]:
    """Teacher scores aligned with each list's document order; fails on any missing pair."""
    cache, _ = _teacher_cache(ctx)
    out = {}
    for qid, docs in pair_lists:
        scores = [cache.get(qid, d, spans[(qid, d)]["text_sha"]) for d in docs]
        if any(s is None for s in scores):
            raise RuntimeError(f"incomplete teacher cache for query {qid}; run score-teacher")
        if len(set(docs)) != len(docs):
            raise RuntimeError(f"duplicate pair in list for query {qid}")
        out[qid] = scores
    return out


def score_teacher(
    split: str, limit: int | None, dry_run: bool, ctx: Context | None = None,
    pair_lists=None, summary_path=None,
) -> int:
    """Score missing pairs.  ``pair_lists`` and ``summary_path`` are supplied only by the gated final evaluator."""
    import torch

    from efficient_search import teacher as T

    ctx = ctx or Context()
    if pair_lists is None:
        pair_lists = split_lists(ctx, split)
    if limit:
        pair_lists = pair_lists[:limit]
    ttok, stok = load_tokenizers(ctx)
    spans = build_spans(ctx, pair_lists, ttok, stok)
    cache, fp = _teacher_cache(ctx)
    todo = [
        (q, [d for d in docs if cache.get(q, d, spans[(q, d)]["text_sha"]) is None])
        for q, docs in pair_lists
    ]
    missing = sum(len(d) for _, d in todo)
    print(
        f"split {split}: {len(pair_lists)} lists, {len(spans)} pairs, "
        f"{len(spans) - missing} cached, {missing} to score; "
        f"estimate {missing * 0.145 / 60:.1f} minutes at 145 ms per pair",
        flush=True,
    )
    if dry_run:
        return 0
    elapsed_total, pair_seconds = 0.0, []
    if missing:
        teacher = T.Teacher(ctx.cfg["teacher"], TEACHER_RUNTIME["device"], TEACHER_RUNTIME["dtype"])
        for n, (qid, docs) in enumerate(todo):
            if not docs:
                continue
            torch.mps.synchronize()
            start = time.perf_counter()
            rows = []
            for did in docs:
                span = spans[(qid, did)]
                score = teacher.score_ids([teacher.encode(ctx.ds.queries[qid], span["text"])])[0]
                rows.append((qid, did, span["text_sha"], score))
            torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            cache.add_many(rows)
            elapsed_total += elapsed
            pair_seconds.append(elapsed / len(docs))
            if n % 25 == 0:
                print(f"list {n + 1}/{len(todo)} {elapsed:.2f}s", flush=True)
    scores = cached_teacher_scores(ctx, pair_lists, spans)  # completeness and alignment check
    flat = [s for v in scores.values() for s in v]
    summary = {
        "split": split,
        "limit": limit,
        "protocol_fingerprint": fp,
        "runtime": TEACHER_RUNTIME,
        "lists": len(pair_lists),
        "pairs": len(flat),
        "pairs_scored_this_run": missing,
        "scoring_seconds_this_run": elapsed_total,
        "seconds_per_pair_mean": float(np.mean(pair_seconds)) if pair_seconds else None,
        "peak_rss_mib": peak_rss_mib(),
        "all_finite": bool(np.isfinite(flat).all()),
        "score_min": float(np.min(flat)),
        "score_max": float(np.max(flat)),
        "spans": _span_summary(spans),
    }
    if split == "fit":
        items = fit_lists(ctx)[: len(pair_lists)]
        summary["positives_added_from_outside_bm25_top20"] = sum(
            len(i["positives_outside_bm25"]) for i in items
        )
        summary["lists_longer_than_10"] = sum(len(i["doc_ids"]) > 10 for i in items)
    if summary_path is not None:
        atomic_write_json(summary_path, summary)
    elif missing or not (M1_DIR / f"teacher_scoring_{split}.json").exists():
        name = f"teacher_scoring_{split}.json" if not limit else f"teacher_scoring_{split}_limit{limit}.json"
        atomic_write_json(M1_DIR / name, summary)
    print({k: v for k, v in summary.items() if k != "spans"}, flush=True)
    return 0
