"""Feasibility pilot on development queries.  Never touches the test split.

Stages run in separate processes so the teacher and the student are never
loaded together: ``teacher`` -> ``student`` -> ``smoke`` -> ``report``.
"""

from __future__ import annotations

import json
import random
import resource
import subprocess
import sys
import time
from typing import Any

import numpy as np

from efficient_search import data, lists, metrics, retrieve, textspan
from efficient_search.ioutil import (
    ARTIFACTS,
    RESULTS,
    ROOT,
    atomic_write_json,
    atomic_write_text,
    load_config,
    read_jsonl,
)

PILOT_DIR = RESULTS / "pilot"
PILOT_ART = ARTIFACTS / "pilot"
TEACHER_RUNTIME = {"device": "mps", "dtype": "float32", "batch_size": 1}
STAGES = ("teacher", "student", "smoke", "report")


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS


class Context:
    """Prepared data, the split and BM25 candidates.  Requires ``prepare`` to have run."""

    def __init__(self) -> None:
        self.cfg = load_config()
        self.ds = data.load_dataset()
        self.split = json.loads((RESULTS / "manifests" / "split.json").read_text())
        self.cands = {
            s: {r["query_id"]: r for r in read_jsonl(ARTIFACTS / "candidates" / f"bm25_top20_{s}.jsonl")}
            for s in ("fit", "dev")
        }
        pcfg = self.cfg["pilot"]
        self.pilot_queries = data.pilot_dev_queries(
            self.split["dev_ids"], pcfg["queries"], pcfg["seed"]
        )
        fit = list(self.split["fit_ids"])
        random.Random(pcfg["seed"]).shuffle(fit)
        self.smoke_lists = [
            lists.build_training_list(
                q, self.ds.train_qrels[q], self.cands["fit"][q]["doc_ids"], 10, self.cfg["split"]["seed"]
            )
            for q in fit[: pcfg["smoke_fit_queries"]]
        ]

    def pilot_lists(self) -> list[tuple[str, list[str]]]:
        return [(q, self.cands["dev"][q]["doc_ids"]) for q in self.pilot_queries]

    def all_lists(self) -> list[tuple[str, list[str]]]:
        return self.pilot_lists() + [(l["query_id"], l["doc_ids"]) for l in self.smoke_lists]


def build_spans(ctx: Context, pair_lists, teacher_tok, student_tok) -> dict[tuple[str, str], dict]:
    """Shared, verified document-text prefix for each (query, document) pair."""
    from efficient_search import student as S

    tmax, smax = ctx.cfg["teacher"]["max_length"], ctx.cfg["student"]["max_length"]
    spans: dict[tuple[str, str], dict] = {}
    for qid, doc_ids in pair_lists:
        query = ctx.ds.queries[qid]

        def fits(doc: str, query: str = query) -> bool:
            return (
                len(teacher_tok.encode(query, doc)) <= tmax
                and S.token_count(student_tok, query, doc) <= smax
            )

        for did in doc_ids:
            full = ctx.ds.docs[did]
            end, truncated = textspan.common_prefix_end(full, fits)
            if end < 0:
                raise RuntimeError(f"query {qid} does not fit the token ceiling on its own")
            text = full[:end]
            t_len = len(teacher_tok.encode(query, text))
            s_len = S.token_count(student_tok, query, text)
            assert t_len <= tmax and s_len <= smax
            spans[(qid, did)] = {
                "text": text,
                "text_sha": textspan.text_sha(text),
                "char_end": end,
                "truncated": truncated,
                "teacher_tokens": t_len,
                "student_tokens": s_len,
            }
    return spans


def _teacher_cache(ctx: Context):
    from efficient_search import teacher as T

    fp = T.protocol_fingerprint(ctx.cfg["teacher"], ctx.cfg["student"], TEACHER_RUNTIME)
    meta = {"teacher": ctx.cfg["teacher"], "runtime": TEACHER_RUNTIME}
    return T.ScoreCache("qwen3-reranker-0.6b", fp, meta), fp


def _span_summary(spans: dict) -> dict[str, Any]:
    values = list(spans.values())
    return {
        "pairs": len(values),
        "truncated_pairs": sum(v["truncated"] for v in values),
        "truncation_rate": sum(v["truncated"] for v in values) / len(values),
        "teacher_tokens_mean": float(np.mean([v["teacher_tokens"] for v in values])),
        "student_tokens_mean": float(np.mean([v["student_tokens"] for v in values])),
    }


# ----------------------------------------------------------------- stage: teacher


def stage_teacher(dry_run: bool = False) -> None:
    import torch

    from efficient_search import student as S
    from efficient_search import teacher as T

    ctx = Context()
    cache, fp = _teacher_cache(ctx)
    ttok = T.TeacherTokenizer(ctx.cfg["teacher"])
    spans = build_spans(ctx, ctx.all_lists(), ttok, S.load_tokenizer(ctx.cfg["student"]))
    todo = [
        (q, [d for d in docs if cache.get(q, d, spans[(q, d)]["text_sha"]) is None])
        for q, docs in ctx.all_lists()
    ]
    missing = sum(len(d) for _, d in todo)
    print(f"teacher protocol {fp[:16]}: {len(spans)} pairs, {len(spans) - missing} cached, {missing} to score")
    if dry_run:
        print(f"estimated workload at about 0.15 s per pair: {missing * 0.15 / 60:.1f} minutes")
        return

    t0 = time.perf_counter()
    teacher = T.Teacher(ctx.cfg["teacher"], TEACHER_RUNTIME["device"], TEACHER_RUNTIME["dtype"])
    load_seconds = time.perf_counter() - t0

    # Correctness checks on a few short pairs before any long scoring.
    q0, docs0 = ctx.pilot_lists()[0]
    short = sorted(docs0, key=lambda d: spans[(q0, d)]["teacher_tokens"])[:4]
    ids = [teacher.encode(ctx.ds.queries[q0], spans[(q0, d)]["text"]) for d in short]
    single = [teacher.score_ids([i])[0] for i in ids]
    again = [teacher.score_ids([i])[0] for i in ids]
    batched = teacher.score_ids(ids)
    reference = [teacher.score_ids([i], keep_last_only=False)[0] for i in ids]
    reversed_batch = teacher.score_ids(ids[::-1])[::-1]
    checks = {
        "yes_token_id": teacher.yes_id,
        "no_token_id": teacher.no_id,
        "max_abs_last_logit_vs_full_logits": float(np.max(np.abs(np.subtract(single, reference)))),
        "max_abs_single_vs_left_padded_batch": float(np.max(np.abs(np.subtract(single, batched)))),
        "max_abs_batch_order_change": float(np.max(np.abs(np.subtract(batched, reversed_batch)))),
        "max_abs_repeat_run": float(np.max(np.abs(np.subtract(single, again)))),
        "all_finite": bool(np.isfinite(single + batched + reference).all()),
    }
    tolerance = 1e-3
    if not checks["all_finite"] or max(v for k, v in checks.items() if k.startswith("max_abs")) > tolerance:
        raise RuntimeError(f"teacher checks failed: {checks}")
    print("teacher checks passed:", checks)

    list_seconds, pair_seconds, mps_peak = [], [], 0
    for n, (qid, docs) in enumerate(todo):
        if not docs:
            continue
        torch.mps.synchronize()
        start = time.perf_counter()
        rows = []
        for did in docs:  # batch size 1: no padding inside the scored protocol
            span = spans[(qid, did)]
            score = teacher.score_ids([teacher.encode(ctx.ds.queries[qid], span["text"])])[0]
            rows.append((qid, did, span["text_sha"], score))
        torch.mps.synchronize()
        elapsed = time.perf_counter() - start
        cache.add_many(rows)  # one durable append per completed list
        pair_seconds.append(elapsed / len(docs))
        if len(docs) == 20:
            list_seconds.append(elapsed)
        mps_peak = max(mps_peak, torch.mps.driver_allocated_memory())
        if n % 10 == 0:
            print(f"list {n + 1}/{len(todo)} {elapsed:.2f}s", flush=True)

    atomic_write_json(
        PILOT_DIR / "teacher_stage.json",
        {
            "protocol_fingerprint": fp,
            "runtime": TEACHER_RUNTIME,
            "checks": checks,
            "check_tolerance": tolerance,
            "load_seconds": load_seconds,
            "pairs_scored_this_run": missing,
            "seconds_per_pair_mean": float(np.mean(pair_seconds)) if pair_seconds else None,
            "seconds_per_20_doc_list": list_seconds,
            "peak_rss_mib": peak_rss_mib(),
            "mps_driver_allocated_peak_mib": mps_peak / 2**20,
            "spans": _span_summary(spans),
            "timing_scope": "prompt construction, tokenization, inference and score transfer; "
            "model load excluded",
        },
    )


# ----------------------------------------------------------------- stage: student


def stage_student() -> None:
    import torch

    from efficient_search import student as S
    from efficient_search import teacher as T

    ctx = Context()
    scfg = ctx.cfg["student"]
    stok = S.load_tokenizer(scfg)
    spans = build_spans(ctx, ctx.pilot_lists(), T.TeacherTokenizer(ctx.cfg["teacher"]), stok)
    out: dict[str, Any] = {"timing_scope": "tokenization, inference, score transfer, sort"}
    scores: dict[str, list[float]] = {}
    for device in ("cpu", "mps"):
        torch.manual_seed(0)
        model = S.load_model(scfg, device).eval()
        timings = []
        pilot = ctx.pilot_lists()
        for n, (qid, docs) in enumerate(pilot[:5] + pilot):  # five warm-up lists
            pairs = [(ctx.ds.queries[qid], spans[(qid, d)]["text"]) for d in docs]
            if device == "mps":
                torch.mps.synchronize()
            start = time.perf_counter()
            s = S.score_pairs(model, stok, scfg, pairs, device, batch_size=20)
            metrics.rank_documents(docs, s)
            if device == "mps":
                torch.mps.synchronize()
            if n >= 5:
                timings.append(time.perf_counter() - start)
                if device == "cpu":
                    scores[qid] = s
                else:
                    out.setdefault("max_abs_cpu_vs_mps", 0.0)
                    out["max_abs_cpu_vs_mps"] = max(
                        out["max_abs_cpu_vs_mps"], float(np.max(np.abs(np.subtract(s, scores[qid]))))
                    )
        out[device] = {
            "ms_per_20_doc_list_p50": float(np.percentile(timings, 50) * 1000),
            "ms_per_20_doc_list_p95": float(np.percentile(timings, 95) * 1000),
            "ms_per_20_doc_list": [t * 1000 for t in timings],
        }
        if device == "cpu":
            qid, docs = pilot[0]
            pairs = [(ctx.ds.queries[qid], spans[(qid, d)]["text"]) for d in docs]
            one = [S.score_pairs(model, stok, scfg, [p], device)[0] for p in pairs]
            out["max_abs_single_vs_batched"] = float(np.max(np.abs(np.subtract(one, scores[qid]))))
            out["cpu_threads"] = torch.get_num_threads()
        del model
    out["all_finite"] = bool(np.isfinite([x for v in scores.values() for x in v]).all())
    out["peak_rss_mib"] = peak_rss_mib()
    out["total_parameters"] = sum(p.numel() for p in S.load_model(scfg, "cpu").parameters())
    atomic_write_json(PILOT_ART / "student_pretrained_scores.json", scores)
    atomic_write_json(PILOT_DIR / "student_stage.json", out)
    print("student stage done:", {k: v for k, v in out.items() if not isinstance(v, dict)})


# ----------------------------------------------------------------- stage: smoke


def stage_smoke() -> None:
    """A few real optimizer updates for both arms on a small fitting batch.  Nothing is saved."""
    import torch

    from efficient_search import losses
    from efficient_search import student as S
    from efficient_search import teacher as T

    ctx = Context()
    scfg = ctx.cfg["student"]
    stok = S.load_tokenizer(scfg)
    smoke = [(l["query_id"], l["doc_ids"]) for l in ctx.smoke_lists]
    spans = build_spans(ctx, smoke, T.TeacherTokenizer(ctx.cfg["teacher"]), stok)
    cache, _ = _teacher_cache(ctx)
    device, accumulate = "mps", 8
    out: dict[str, Any] = {"device": device, "queries": len(smoke), "accumulate": accumulate}
    for arm, alpha in (("supervised", 0.0), ("distilled", 0.5)):
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        model = S.load_model(scfg, device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        log, seconds = [], []
        opt.zero_grad()
        for step, item in enumerate(ctx.smoke_lists):
            qid, docs = item["query_id"], item["doc_ids"]
            torch.mps.synchronize()
            start = time.perf_counter()
            enc = S.encode(stok, scfg, [(ctx.ds.queries[qid], spans[(qid, d)]["text"]) for d in docs], device)
            logits = model(**enc).logits[:, 0].unsqueeze(0)
            cached = [cache.get(qid, d, spans[(qid, d)]["text_sha"]) for d in docs]
            if any(c is None for c in cached):
                raise RuntimeError("incomplete teacher cache; run the teacher stage first")
            teacher_scores = torch.tensor([cached], device=device)
            labels = torch.tensor([item["labels"]], device=device)
            mask = torch.ones_like(labels, dtype=torch.bool)
            loss, parts = losses.combined_loss(logits, teacher_scores, labels, mask, alpha, 2.0)
            (loss / accumulate).backward()
            if (step + 1) % accumulate == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            torch.mps.synchronize()
            seconds.append(time.perf_counter() - start)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss in arm {arm}")
            log.append({"loss": loss.item(), **parts})
        out[arm] = {
            "steps": log,
            "seconds_per_query_median": float(np.median(seconds[1:])),
            "seconds_first_query": seconds[0],
        }
        del model, opt
    out["mps_driver_allocated_mib"] = torch.mps.driver_allocated_memory() / 2**20
    out["peak_rss_mib"] = peak_rss_mib()
    atomic_write_json(PILOT_DIR / "smoke_stage.json", out)
    print("smoke stage done")


# ----------------------------------------------------------------- stage: report


def stage_report() -> None:
    from efficient_search import student as S
    from efficient_search import teacher as T

    ctx = Context()
    cfg = ctx.cfg
    ttok = T.TeacherTokenizer(cfg["teacher"])
    spans = build_spans(ctx, ctx.pilot_lists(), ttok, S.load_tokenizer(cfg["student"]))
    cache, fp = _teacher_cache(ctx)
    student_scores = json.loads((PILOT_ART / "student_pretrained_scores.json").read_text())
    qrels = ctx.ds.train_qrels

    rankings: dict[str, dict[str, list[str]]] = {"bm25": {}, "minilm_pretrained": {}, "qwen_teacher": {}}
    teacher_scores: dict[str, list[float]] = {}
    for qid, docs in ctx.pilot_lists():
        t = [cache.get(qid, d, spans[(qid, d)]["text_sha"]) for d in docs]
        if any(x is None for x in t):
            raise RuntimeError("incomplete teacher cache for the pilot")
        teacher_scores[qid] = t
        rankings["bm25"][qid] = docs  # already in BM25 order with the id tie-break
        rankings["minilm_pretrained"][qid] = metrics.rank_documents(docs, student_scores[qid])
        rankings["qwen_teacher"][qid] = metrics.rank_documents(docs, t)

    per_query = {m: metrics.per_query_metrics(r, qrels) for m, r in rankings.items()}
    means = {m: metrics.mean_metrics(pq) for m, pq in per_query.items()}
    order = ctx.pilot_queries
    ecfg = cfg["evaluation"]

    def diff(a: str, b: str) -> dict:
        return metrics.paired_bootstrap(
            [per_query[a][q]["ndcg@10"] for q in order],
            [per_query[b][q]["ndcg@10"] for q in order],
            ecfg["bootstrap_seed"],
            ecfg["bootstrap_samples"],
        )

    comparisons = {
        "qwen_teacher - minilm_pretrained": diff("qwen_teacher", "minilm_pretrained"),
        "qwen_teacher - bm25": diff("qwen_teacher", "bm25"),
        "minilm_pretrained - bm25": diff("minilm_pretrained", "bm25"),
    }
    hit = [q for q in order if qrels[q] & set(ctx.cands["dev"][q]["doc_ids"])]
    conditional = {
        m: float(np.mean([per_query[m][q]["ndcg@10"] for q in hit])) for m in rankings
    }
    retrieval = retrieve.recall_at_k([ctx.cands["dev"][q] for q in order], qrels)

    teacher_stage = json.loads((PILOT_DIR / "teacher_stage.json").read_text())
    student_stage = json.loads((PILOT_DIR / "student_stage.json").read_text())
    smoke = json.loads((PILOT_DIR / "smoke_stage.json").read_text())

    # Remaining workload, from the real lists.
    sec_pair = teacher_stage["seconds_per_pair_mean"]
    fit_ids, dev_ids = ctx.split["fit_ids"], ctx.split["dev_ids"]
    fit_lists = [
        lists.build_training_list(q, qrels[q], ctx.cands["fit"][q]["doc_ids"], 10, cfg["split"]["seed"])
        for q in fit_ids
    ]
    fit_pairs = sum(len(l["doc_ids"]) for l in fit_lists)
    cached_fit = sum(len(l["doc_ids"]) for l in ctx.smoke_lists)
    dev_pairs = 20 * len(dev_ids)
    cached_dev = 20 * len(order)
    test_pairs = 20 * len(ctx.ds.test_query_ids)
    remaining = (fit_pairs - cached_fit) + (dev_pairs - cached_dev) + test_pairs
    train_q = max(smoke["supervised"]["seconds_per_query_median"], smoke["distilled"]["seconds_per_query_median"])
    val_list = student_stage["mps"]["ms_per_20_doc_list_p50"] / 1000
    arm_seconds = 3 * (len(fit_ids) * train_q + len(dev_ids) * val_list)
    teacher_list = float(np.median(teacher_stage["seconds_per_20_doc_list"]))
    cpu_list = student_stage["cpu"]["ms_per_20_doc_list_p50"] / 1000
    bench_lists = 3 * 55
    estimates = {
        "teacher_pairs_remaining": {
            "fit": fit_pairs - cached_fit,
            "dev": dev_pairs - cached_dev,
            "test": test_pairs,
            "total": remaining,
        },
        "teacher_seconds_per_pair": sec_pair,
        "teacher_scoring_minutes": remaining * sec_pair / 60,
        "training_minutes_one_seed_pair": 2 * arm_seconds / 60,
        "training_minutes_three_seed_pairs": 6 * arm_seconds / 60,
        "measurement_minutes": (bench_lists * teacher_list + 6 * bench_lists * cpu_list) / 60,
        "measurement_assumption": "3 fresh-process runs x (5 warm-up + 50 timed) lists; one teacher "
        "variant and six student variants at the pretrained PyTorch CPU speed; process start-up "
        "and model load not included",
        "fit_lists": len(fit_lists),
        "fit_positives_added_from_outside_bm25_top20": sum(
            len(l["positives_outside_bm25"]) for l in fit_lists
        ),
        "fit_lists_longer_than_10": sum(len(l["doc_ids"]) > 10 for l in fit_lists),
    }

    def disk_mib(path) -> float:
        out = subprocess.run(["du", "-sk", str(path)], capture_output=True, text=True).stdout
        return int(out.split()[0]) / 1024 if out else 0.0

    disk = {name: disk_mib(ROOT / name) for name in (".venv", "data", "artifacts", "results")}

    # One worked example: the first pilot query whose shortlist contains a positive.
    ex = hit[0]
    ex_docs = ctx.cands["dev"][ex]["doc_ids"]
    example = {"query_id": ex, "claim": ctx.ds.queries[ex], "positives": sorted(qrels[ex]), "top5": {}}
    score_of = {
        "bm25": dict(zip(ex_docs, ctx.cands["dev"][ex]["scores"])),
        "minilm_pretrained": dict(zip(ex_docs, student_scores[ex])),
        "qwen_teacher": dict(zip(ex_docs, teacher_scores[ex])),
    }
    for m in rankings:
        example["top5"][m] = [
            {
                "rank": i + 1,
                "doc_id": d,
                "relevant": d in qrels[ex],
                "score": score_of[m][d],
                "title": ctx.ds.docs[d].split("\n", 1)[0],
            }
            for i, d in enumerate(rankings[m][ex][:5])
        ]

    summary = {
        "scope": "pilot on development queries; not a final result",
        "queries": len(order),
        "pairs": 20 * len(order),
        "split_fingerprint": ctx.split["fingerprint"],
        "teacher_protocol_fingerprint": fp,
        "retrieval_bm25_top20": retrieval,
        "mean_metrics_all_queries": means,
        "ndcg_differences": comparisons,
        "queries_with_a_retrieved_positive": len(hit),
        "ndcg@10_on_queries_with_a_retrieved_positive": conditional,
        "spans": _span_summary(spans),
        "estimates": estimates,
        "disk_mib": disk,
        "example": example,
    }
    atomic_write_json(PILOT_DIR / "pilot_summary.json", summary)
    atomic_write_json(PILOT_DIR / "pilot_per_query.json", per_query)
    atomic_write_text(PILOT_DIR / "pilot_report.md", _markdown(summary, teacher_stage, student_stage, smoke))
    print((PILOT_DIR / "pilot_report.md").read_text())


def _markdown(s: dict, teacher: dict, student: dict, smoke: dict) -> str:
    names = {"bm25": "BM25 (retrieval order)", "minilm_pretrained": "MiniLM-L2, pretrained",
             "qwen_teacher": "Qwen3-Reranker-0.6B"}
    lines = [
        "# Pilot report",
        "",
        f"Feasibility check on {s['queries']} development queries x 20 BM25 candidates. "
        "The test split was not used. These numbers are not a final result.",
        "",
        "## Ranking quality (all pilot queries; a retrieval miss scores zero)",
        "",
        "| Method | NDCG@10 | MRR@10 | Recall@10 |",
        "|---|---:|---:|---:|",
    ]
    for m, v in s["mean_metrics_all_queries"].items():
        lines.append(f"| {names[m]} | {v['ndcg@10']:.4f} | {v['mrr@10']:.4f} | {v['recall@10']:.4f} |")
    r = s["retrieval_bm25_top20"]
    lines += [
        "",
        f"BM25 Recall@20 on these queries is {r['recall']:.4f}; "
        f"{r['fraction_no_hit']:.1%} of queries have no positive in the shortlist.",
        "",
        "| NDCG@10 difference | Mean | Paired 95% bootstrap interval |",
        "|---|---:|---|",
    ]
    for name, d in s["ndcg_differences"].items():
        lines.append(f"| {name} | {d['mean_difference']:+.4f} | [{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}] |")
    c = s["ndcg@10_on_queries_with_a_retrieved_positive"]
    lines += [
        "",
        f"Conditional view, kept separate from the primary numbers: on the "
        f"{s['queries_with_a_retrieved_positive']} queries with a retrieved positive, NDCG@10 is "
        + ", ".join(f"{names[m]} {v:.4f}" for m, v in c.items()) + ".",
        "",
        "## Inputs and checks",
        "",
        f"- Shared 512-token ceiling: {s['spans']['truncated_pairs']} of {s['spans']['pairs']} pairs "
        f"truncated ({s['spans']['truncation_rate']:.1%}); mean length {s['spans']['teacher_tokens_mean']:.0f} "
        f"teacher tokens and {s['spans']['student_tokens_mean']:.0f} student tokens.",
        f"- Teacher token ids: yes={teacher['checks']['yes_token_id']}, no={teacher['checks']['no_token_id']}. "
        f"Largest score differences: last-position shortcut vs full logits "
        f"{teacher['checks']['max_abs_last_logit_vs_full_logits']:.1e}, single vs left-padded batch "
        f"{teacher['checks']['max_abs_single_vs_left_padded_batch']:.1e}, batch order "
        f"{teacher['checks']['max_abs_batch_order_change']:.1e}, repeat run "
        f"{teacher['checks']['max_abs_repeat_run']:.1e}.",
        f"- Student: single vs batched {student['max_abs_single_vs_batched']:.1e}, "
        f"CPU vs MPS {student['max_abs_cpu_vs_mps']:.1e}.",
        "",
        "## Cost on this machine",
        "",
        "| Model and backend | Per 20-document list | Per pair | Peak process RSS |",
        "|---|---:|---:|---:|",
        f"| Qwen teacher, MPS FP32, batch 1 | {np.median(teacher['seconds_per_20_doc_list']):.2f} s (median) | "
        f"{teacher['seconds_per_pair_mean'] * 1000:.0f} ms | {teacher['peak_rss_mib']:.0f} MiB |",
        f"| MiniLM pretrained, PyTorch CPU FP32, batch 20 | {student['cpu']['ms_per_20_doc_list_p50']:.0f} ms (p50) | "
        f"{student['cpu']['ms_per_20_doc_list_p50'] / 20:.1f} ms | {student['peak_rss_mib']:.0f} MiB (both backends, one process) |",
        f"| MiniLM pretrained, MPS FP32, batch 20 | {student['mps']['ms_per_20_doc_list_p50']:.0f} ms (p50) | "
        f"{student['mps']['ms_per_20_doc_list_p50'] / 20:.1f} ms | same process |",
        "",
        f"MPS allocator sample for the teacher (reported separately, not added to RSS): "
        f"{teacher['mps_driver_allocated_peak_mib']:.0f} MiB. Timings cover tokenization, inference and "
        "score transfer, not model loading. These are pilot timings, not the benchmark protocol.",
        "",
        f"Training smoke test on {smoke['queries']} fitting queries (lists of 10, MPS, 8 queries per update): "
        f"supervised {smoke['supervised']['seconds_per_query_median']:.3f} s per query, distilled "
        f"{smoke['distilled']['seconds_per_query_median']:.3f} s per query, peak RSS {smoke['peak_rss_mib']:.0f} MiB. "
        "All losses were finite.",
        "",
        "## Estimated remaining workload",
        "",
    ]
    e = s["estimates"]
    p = e["teacher_pairs_remaining"]
    lines += [
        f"- Teacher scoring: {p['total']} pairs ({p['fit']} fit, {p['dev']} development, {p['test']} test) "
        f"at {e['teacher_seconds_per_pair'] * 1000:.0f} ms per pair, about {e['teacher_scoring_minutes']:.0f} minutes.",
        f"- Student training, 3 epochs with validation: about {e['training_minutes_one_seed_pair']:.0f} minutes for one "
        f"matched pair, about {e['training_minutes_three_seed_pairs']:.0f} minutes for seeds 42, 43 and 44.",
        f"- Timing measurement: about {e['measurement_minutes']:.0f} minutes ({e['measurement_assumption']}).",
        f"- Fitting lists: {e['fit_lists']} lists; {e['fit_positives_added_from_outside_bm25_top20']} positives come from "
        f"outside the BM25 top 20; {e['fit_lists_longer_than_10']} lists are longer than 10.",
        "",
        "Disk use (MiB): " + ", ".join(f"{k} {v:.0f}" for k, v in s["disk_mib"].items()) + ".",
        "",
        "## Example ranked list",
        "",
        f"Claim {s['example']['query_id']}: \"{s['example']['claim']}\". "
        f"Judged relevant: {', '.join(s['example']['positives'])}.",
        "",
    ]
    for m, rows in s["example"]["top5"].items():
        lines += [f"**{names[m]}**", "", "| Rank | Doc | Relevant | Score | Title |", "|---:|---|---|---:|---|"]
        for row in rows:
            lines.append(
                f"| {row['rank']} | {row['doc_id']} | {'yes' if row['relevant'] else ''} | "
                f"{row['score']:.2f} | {row['title'][:90]} |"
            )
        lines.append("")
    return "\n".join(lines)


def run(stage: str | None, queries: int, dry_run: bool) -> int:
    cfg = load_config()
    if queries != cfg["pilot"]["queries"]:
        raise SystemExit(f"the frozen pilot size is {cfg['pilot']['queries']} queries; edit configs/protocol.toml to change it")
    if dry_run:
        stage_teacher(dry_run=True)
        return 0
    if stage:
        {"teacher": stage_teacher, "student": stage_student, "smoke": stage_smoke, "report": stage_report}[stage]()
        return 0
    for name in STAGES:  # one fresh process per stage
        print(f"== pilot stage: {name}", flush=True)
        start = time.perf_counter()
        code = subprocess.run([sys.executable, "-m", "efficient_search", "pilot", "--stage", name]).returncode
        print(f"== {name} finished in {time.perf_counter() - start:.1f}s with code {code}", flush=True)
        if code:
            return code
    return 0
