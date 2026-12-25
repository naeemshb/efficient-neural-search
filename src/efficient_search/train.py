"""Matched supervised and distilled fine-tuning of the MiniLM student.

Both arms share the initial weights, query lists, text spans, labels, shuffle
order, optimizer, effective batch and validation schedule.  The only
difference is ``alpha``: 0 for the supervised arm, the configured value for
the distilled arm.
"""

from __future__ import annotations

import random
import shutil
import time
from typing import Any

import numpy as np

from efficient_search import metrics
from efficient_search.ioutil import ARTIFACTS, atomic_write_json, sha256_json
from efficient_search.pilot import Context, _teacher_cache, build_spans, peak_rss_mib
from efficient_search.workflow import (
    M1_DIR,
    cached_teacher_scores,
    fit_lists,
    load_tokenizers,
    split_lists,
)

CKPT_DIR = ARTIFACTS / "checkpoints"
SCORES_DIR = ARTIFACTS / "milestone1"


def run_name(arm: str, seed: int) -> str:
    return f"{arm}_seed{seed}"


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    """Shuffle order shared by both arms; independent of the torch generator."""
    order = list(range(n))
    random.Random(f"{seed}:{epoch}").shuffle(order)
    return order


def score_lists(model, tok, scfg, ctx, pair_lists, spans, device) -> dict[str, list[float]]:
    from efficient_search import student as S

    return {
        qid: S.score_pairs(
            model, tok, scfg, [(ctx.ds.queries[qid], spans[(qid, d)]["text"]) for d in docs], device
        )
        for qid, docs in pair_lists
    }


def dev_metrics(ctx, pair_lists, scores) -> tuple[dict, dict]:
    rankings = {q: metrics.rank_documents(docs, scores[q]) for q, docs in pair_lists}
    per_query = metrics.per_query_metrics(rankings, ctx.ds.train_qrels)
    return metrics.mean_metrics(per_query), per_query


def train(arm: str, seed: int, limit: int | None, dry_run: bool) -> int:
    import torch

    from efficient_search import losses
    from efficient_search import student as S

    ctx = Context()
    tcfg, scfg = ctx.cfg["training"], ctx.cfg["student"]
    alpha = 0.0 if arm == "supervised" else tcfg["alpha"]
    items = fit_lists(ctx)
    dev_lists = split_lists(ctx, "dev")
    if limit:
        items, dev_lists = items[:limit], dev_lists[:limit]
    fit_pairs = [(i["query_id"], i["doc_ids"]) for i in items]
    updates = -(-len(items) // tcfg["queries_per_update"]) * tcfg["epochs"]
    print(
        f"{arm} seed {seed}: {len(items)} fit lists, {len(dev_lists)} dev lists, "
        f"{tcfg['epochs']} epochs, {updates} optimizer updates; estimate "
        f"{tcfg['epochs'] * (len(items) * 0.1 + len(dev_lists) * 0.05) / 60:.1f} minutes",
        flush=True,
    )
    if dry_run:
        return 0

    ttok, stok = load_tokenizers(ctx)
    spans = build_spans(ctx, fit_pairs + dev_lists, ttok, stok)
    teacher_fit = cached_teacher_scores(ctx, fit_pairs, spans)  # both arms require a full cache
    _, teacher_fp = _teacher_cache(ctx)
    fingerprint = sha256_json(
        {
            "training": tcfg,
            "student": scfg,
            "teacher_protocol": teacher_fp,
            "split": ctx.split["fingerprint"],
            "fit_lists": [[i["query_id"], i["doc_ids"], i["labels"]] for i in items],
            "dev_lists": dev_lists,
            "text": sorted(v["text_sha"] for v in spans.values()),
        }
    )

    device = tcfg["device"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = S.load_model(scfg, device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"]
    )
    name = run_name(arm, seed) + (f"_limit{limit}" if limit else "")
    best_dir, tmp_dir = CKPT_DIR / name, CKPT_DIR / (name + ".tmp")

    def validate() -> tuple[dict, dict]:
        scores = score_lists(model, stok, scfg, ctx, dev_lists, spans, device)
        return dev_metrics(ctx, dev_lists, scores)[0], scores

    curve: list[dict[str, Any]] = []
    start_metrics, _ = validate()
    curve.append({"epoch": 0, "dev": start_metrics})
    best = {"epoch": None, "ndcg": -1.0, "scores": None}
    group = tcfg["queries_per_update"]
    train_seconds = validate_seconds = 0.0
    mps_peak = 0
    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        order = epoch_order(len(items), seed, epoch)
        sums = {"loss": 0.0, "label_loss": 0.0, "soft_loss": 0.0}
        torch.mps.synchronize() if device == "mps" else None
        t0 = time.perf_counter()
        opt.zero_grad()
        for position, index in enumerate(order):
            item = items[index]
            qid, docs = item["query_id"], item["doc_ids"]
            enc = S.encode(
                stok, scfg, [(ctx.ds.queries[qid], spans[(qid, d)]["text"]) for d in docs], device
            )
            logits = model(**enc).logits[:, 0].unsqueeze(0)  # the whole list in one forward pass
            labels = torch.tensor([item["labels"]], device=device)
            teacher = torch.tensor([teacher_fit[qid]], dtype=torch.float32, device=device)
            mask = torch.ones_like(labels, dtype=torch.bool)
            loss, parts = losses.combined_loss(logits, teacher, labels, mask, alpha, tcfg["temperature"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}, query {qid}")
            group_start = position - position % group
            group_size = min(group, len(order) - group_start)
            (loss / group_size).backward()
            sums["loss"] += loss.item()
            sums["label_loss"] += parts["label_loss"]
            if alpha:
                sums["soft_loss"] += parts["soft_loss"]
            if position + 1 == group_start + group_size:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["max_grad_norm"])
                opt.step()
                opt.zero_grad()
        torch.mps.synchronize() if device == "mps" else None
        train_seconds += time.perf_counter() - t0
        t0 = time.perf_counter()
        means, scores = validate()
        validate_seconds += time.perf_counter() - t0
        if device == "mps":
            mps_peak = max(mps_peak, torch.mps.driver_allocated_memory())
        entry = {
            "epoch": epoch,
            "train_loss": sums["loss"] / len(order),
            "train_label_loss": sums["label_loss"] / len(order),
            "train_soft_loss": sums["soft_loss"] / len(order) if alpha else None,
            "dev": means,
        }
        curve.append(entry)
        print(entry, flush=True)
        if means["ndcg@10"] > best["ndcg"]:  # strict: an earlier epoch wins a tie
            best = {"epoch": epoch, "ndcg": means["ndcg@10"], "scores": scores}
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            model.save_pretrained(tmp_dir)
            stok.save_pretrained(tmp_dir)
            if best_dir.exists():
                shutil.rmtree(best_dir)
            tmp_dir.rename(best_dir)

    atomic_write_json(SCORES_DIR / f"dev_scores_{name}_mps.json", best["scores"])
    atomic_write_json(
        M1_DIR / f"train_{name}.json",
        {
            "arm": arm,
            "seed": seed,
            "alpha": alpha,
            "limit": limit,
            "config": tcfg,
            "fingerprint": fingerprint,
            "fit_queries": len(items),
            "dev_queries": len(dev_lists),
            "curve": curve,
            "selected_epoch": best["epoch"],
            "selected_dev_ndcg@10": best["ndcg"],
            "selection_rule": "highest development NDCG@10, earlier epoch on a tie",
            "train_seconds": train_seconds,
            "validation_seconds": validate_seconds,
            "peak_rss_mib": peak_rss_mib(),
            "mps_driver_allocated_peak_mib": mps_peak / 2**20,
            "determinism": "seeded; torch.use_deterministic_algorithms is not enabled on MPS, "
            "so bitwise repeatability is not guaranteed",
            "checkpoint": str(best_dir.relative_to(ARTIFACTS.parent)),
        },
    )
    return 0
