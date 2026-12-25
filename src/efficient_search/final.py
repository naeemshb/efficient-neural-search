"""Final evaluator: every frozen variant on one split, through one code path.

``run("dev")`` is the dry run.  It rescans the development queries with the
exact code that will later score the test split and checks that every saved
Milestone 1 and Milestone 2 number is reproduced.

``run("test", confirm=True)`` is the single official evaluation.  It refuses to
start unless the frozen configuration exists, every recorded hash matches the
local artifacts, and no test result has been written before.  Test judgments
are read only after all scores have been written to disk.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from efficient_search import compression as C
from efficient_search import data, metrics, retrieve
from efficient_search.ioutil import (
    ARTIFACTS,
    RESULTS,
    atomic_write_json,
    read_jsonl,
    sha256_json,
)
from efficient_search.pilot import Context, build_spans
from efficient_search.train import CKPT_DIR, run_name
from efficient_search.workflow import cached_teacher_scores, load_tokenizers, split_lists

FINAL_DIR = RESULTS / "final"
FINAL_ART = ARTIFACTS / "final"
FROZEN_PATH = RESULTS / "frozen" / "frozen_config.json"
SEEDS = (42, 43, 44)
SOURCE_SEED = 42
BUDGET = 768
UNIFORM, ADAPTIVE = f"uniform_budget{BUDGET}", f"adaptive_budget{BUDGET}"
DENSE = f"distilled_seed{SOURCE_SEED}"

# The 13 evaluated variants, in report order, with the runtime each one uses.
VARIANTS: dict[str, str] = {
    "bm25": "BM25 retrieval order, no reranking",
    "qwen_teacher": "Qwen3-Reranker-0.6B, PyTorch MPS FP32, one pair at a time, cached scores",
    "minilm_pretrained": "MiniLM-L2 pretrained, PyTorch CPU FP32, batches of 20 pairs",
    **{f"supervised_seed{s}": "MiniLM-L2 supervised, PyTorch CPU FP32, batches of 20 pairs" for s in SEEDS},
    **{f"distilled_seed{s}": "MiniLM-L2 distilled, PyTorch CPU FP32, batches of 20 pairs" for s in SEEDS},
    "onnx_fp32": "distilled seed 42, ONNX Runtime CPU FP32, batches of 4 pairs in candidate order",
    "onnx_int8": "distilled seed 42, ONNX Runtime CPU dynamic INT8, batches of 4 pairs in candidate order",
    UNIFORM: "distilled seed 42 factorized at rank 192 x 4, PyTorch CPU FP32, batches of 20 pairs",
    ADAPTIVE: "distilled seed 42 factorized at ranks 192/176/208/192, PyTorch CPU FP32, batches of 20 pairs",
}

# (name, left variants, right variants, planned for the test split, saved development result)
# A side with several variants is their per-query mean.
COMPARISONS: list[tuple[str, tuple[str, ...], tuple[str, ...], bool, tuple[int, str]]] = [
    *[
        (f"distilled - supervised, seed {s}", (f"distilled_seed{s}",), (f"supervised_seed{s}",), True,
         (1, f"distilled - supervised, seed {s}"))
        for s in SEEDS
    ],
    ("distilled - supervised, per-query mean over seeds",
     tuple(f"distilled_seed{s}" for s in SEEDS), tuple(f"supervised_seed{s}" for s in SEEDS), True,
     (1, "distilled - supervised, per-query mean over seeds")),
    ("ONNX INT8 - ONNX FP32", ("onnx_int8",), ("onnx_fp32",), True, (1, "ONNX INT8 - ONNX FP32")),
    ("adaptive - uniform, total rank 768", (ADAPTIVE,), (UNIFORM,), True,
     (2, "adaptive - uniform, budget 768 (primary)")),
    ("Qwen teacher - MiniLM pretrained", ("qwen_teacher",), ("minilm_pretrained",), True,
     (1, "Qwen teacher - MiniLM pretrained")),
    ("Qwen teacher - distilled seed 42 (descriptive)", ("qwen_teacher",), (DENSE,), True,
     (1, "Qwen teacher - distilled seed 42 (descriptive)")),
    ("uniform - dense, total rank 768 (descriptive)", (UNIFORM,), (DENSE,), True, (2, "uniform - dense, budget 768")),
    ("adaptive - dense, total rank 768 (descriptive)", (ADAPTIVE,), (DENSE,), True, (2, "adaptive - dense, budget 768")),
    # Reported on development data in Milestone 1; reproduced in the dry run, not part of the test plan.
    ("distilled seed 42 - MiniLM pretrained", (DENSE,), ("minilm_pretrained",), False,
     (1, "distilled seed 42 - MiniLM pretrained")),
    ("supervised seed 42 - MiniLM pretrained", (f"supervised_seed{SOURCE_SEED}",), ("minilm_pretrained",), False,
     (1, "supervised seed 42 - MiniLM pretrained")),
]
METRIC_KEYS = ("ndcg@10", "mrr@10", "recall@10")
REPRO_TOLERANCE = 1e-9


class FrozenGateError(RuntimeError):
    pass


def lists_fingerprint(pair_lists) -> str:
    return sha256_json([[q, list(docs)] for q, docs in pair_lists])


def spans_fingerprint(pair_lists, spans) -> str:
    """Identity of the exact text every model reads: query id, document id and text hash, in order."""
    return sha256_json([[q, [[d, spans[(q, d)]["text_sha"]] for d in docs]] for q, docs in pair_lists])


def official_test_lists(ctx: Context) -> tuple[list[tuple[str, list[str]]], dict[str, dict]]:
    """The original BM25 top-20 lists for the 300 official test queries.  No judgments."""
    rows = read_jsonl(ARTIFACTS / "candidates" / "bm25_top20_test.jsonl")
    if [r["query_id"] for r in rows] != list(ctx.ds.test_query_ids):
        raise RuntimeError("test candidate file does not list the official test queries in order")
    return [(r["query_id"], r["doc_ids"]) for r in rows], {r["query_id"]: r for r in rows}


def split_inputs(ctx: Context, split: str):
    if split == "dev":
        pair_lists = split_lists(ctx, "dev")
        cands = ctx.cands["dev"]
    elif split == "test":
        pair_lists, cands = official_test_lists(ctx)
    else:
        raise SystemExit(f"unknown split {split}")
    manifest = json.loads((RESULTS / "manifests" / "candidates.json").read_text())
    top_k = ctx.cfg["bm25"]["top_k"]
    if any(len(d) != top_k or len(set(d)) != top_k for _, d in pair_lists):
        raise RuntimeError(f"every list must hold {top_k} distinct candidates")
    if lists_fingerprint(pair_lists) != manifest["splits"][split]["fingerprint"]:
        raise RuntimeError(f"{split} candidate lists differ from the recorded fingerprint")
    return pair_lists, cands


def check_gate(split: str, confirm: bool, out_dir) -> None:
    """Conditions for touching the test split.  The development dry run has none."""
    if split != "test":
        return
    from efficient_search import freeze

    if not FROZEN_PATH.exists():
        raise FrozenGateError("no frozen configuration; run `freeze` after a successful dry run")
    frozen = json.loads(FROZEN_PATH.read_text())
    if not str(frozen.get("status", "")).startswith("FROZEN"):
        raise FrozenGateError("the configuration is not marked FROZEN")
    if (out_dir / "summary.json").exists():
        raise FrozenGateError("a test evaluation has already been written; the test split is scored once")
    problems = freeze.verify(frozen)
    if problems:
        raise FrozenGateError("frozen configuration does not match local state: " + "; ".join(problems[:8]))
    if not confirm:
        raise FrozenGateError("pass --confirm-single-test-run after the owner approves the frozen configuration")


def score_all(ctx: Context, pair_lists, cands, spans, stok) -> dict[str, dict[str, list[float]]]:
    """Scores for the 13 variants over the same queries, candidates and text."""
    import torch
    from transformers import AutoModelForSequenceClassification

    from efficient_search import student as S
    from efficient_search.export import make_session, onnx_dir, ort_score

    scfg, bcfg = ctx.cfg["student"], ctx.cfg["benchmark"]
    torch.set_num_threads(bcfg["cpu_intra_op_threads"])
    order = [q for q, _ in pair_lists]
    pairs = {q: [(ctx.ds.queries[q], spans[(q, d)]["text"]) for d in docs] for q, docs in pair_lists}

    def torch_scores(model) -> dict[str, list[float]]:
        return {q: S.score_pairs(model, stok, scfg, pairs[q], "cpu", 20) for q in order}

    scores: dict[str, dict[str, list[float]]] = {
        "bm25": {q: list(cands[q]["scores"]) for q in order},
        "qwen_teacher": cached_teacher_scores(ctx, pair_lists, spans),
    }
    scores["minilm_pretrained"] = torch_scores(S.load_model(scfg, "cpu").eval())
    for arm in ("supervised", "distilled"):
        for seed in SEEDS:
            name = run_name(arm, seed)
            model = AutoModelForSequenceClassification.from_pretrained(CKPT_DIR / name, dtype=torch.float32).eval()
            scores[name] = torch_scores(model)
            print("scored", name, flush=True)
    odir = onnx_dir("distilled", SOURCE_SEED)
    for variant, filename in (("onnx_fp32", "model_fp32.onnx"), ("onnx_int8", "model_int8.onnx")):
        session = make_session(odir / filename, bcfg["cpu_intra_op_threads"], bcfg["cpu_inter_op_threads"])
        scores[variant] = {
            q: ort_score(session, stok, scfg["max_length"], pairs[q], bcfg["student_batch_pairs"]) for q in order
        }
        print("scored", variant, flush=True)
    for name in (UNIFORM, ADAPTIVE):
        model = C.load_variant(C.LOWRANK_DIR / name)
        if C.target_paths(model, ctx.cfg["lowrank"]["target_pattern"]):
            raise RuntimeError(f"{name} still contains a dense feed-forward layer")
        scores[name] = torch_scores(model)
        print("scored", name, flush=True)

    if list(scores) != list(VARIANTS):
        raise RuntimeError("variant set differs from the frozen list")
    top_k = ctx.cfg["bm25"]["top_k"]
    for name, by_query in scores.items():
        if list(by_query) != order or any(len(v) != top_k for v in by_query.values()):
            raise RuntimeError(f"{name} was not scored on the shared queries and candidate lists")
    return scores


def summarize(ctx: Context, split: str, pair_lists, scores, qrels_all) -> tuple[dict, dict]:
    """Metrics, planned comparisons and sensitivity analyses.  Pure arithmetic on saved scores."""
    order = [q for q, _ in pair_lists]
    docs_of = dict(pair_lists)
    qrels = {q: qrels_all[q] for q in order}
    ecfg = ctx.cfg["evaluation"]
    seed, samples = ecfg["bootstrap_seed"], ecfg["bootstrap_samples"]
    rankings = {
        m: {q: (list(docs_of[q]) if m == "bm25" else metrics.rank_documents(docs_of[q], s[q])) for q in order}
        for m, s in scores.items()
    }
    per_query = {m: metrics.per_query_metrics(r, qrels) for m, r in rankings.items()}
    means = {m: metrics.mean_metrics(pq) for m, pq in per_query.items()}
    hit = [q for q in order if qrels[q] & set(docs_of[q])]
    conditional = {m: {k: float(np.mean([per_query[m][q][k] for q in hit])) for k in METRIC_KEYS} for m in scores}
    position = {q: i for i, q in enumerate(order)}
    id_groups = data.group_queries(ctx.ds.queries, qrels)
    groups = [[position[q] for q in g] for g in id_groups]

    def vec(names: tuple[str, ...], metric: str = "ndcg@10") -> np.ndarray:
        return np.mean([[per_query[m][q][metric] for q in order] for m in names], axis=0)

    def compare(a: tuple[str, ...], b: tuple[str, ...]) -> dict[str, Any]:
        va, vb = vec(a), vec(b)
        out = metrics.paired_bootstrap(va, vb, seed, samples)
        g = metrics.grouped_paired_bootstrap(va, vb, groups, seed, samples)
        out.update(
            grouped_ci95_low=g["ci95_low"], grouped_ci95_high=g["ci95_high"], groups=g["groups"],
            queries_better=int(np.sum(va - vb > 1e-12)), queries_worse=int(np.sum(va - vb < -1e-12)),
            queries_identical=int(np.sum(np.abs(va - vb) <= 1e-12)),
            mrr_mean_difference=float(np.mean(vec(a, "mrr@10") - vec(b, "mrr@10"))),
        )
        if len(a) == 1 and len(b) == 1:
            ra, rb = rankings[a[0]], rankings[b[0]]
            out.update(
                lists_with_any_order_change=int(sum(ra[q] != rb[q] for q in order)),
                lists_with_top1_change=int(sum(ra[q][0] != rb[q][0] for q in order)),
                mean_top10_overlap=float(np.mean([len(set(ra[q][:10]) & set(rb[q][:10])) / 10 for q in order])),
            )
        return out

    selected = [c for c in COMPARISONS if c[3] or split == "dev"]
    comparisons = {name: compare(a, b) for name, a, b, _, _ in selected}

    # Sensitivity: queries whose relevant documents are, or are not, also relevant for a fitting query.
    fit_positives = set().union(*(ctx.ds.train_qrels[q] for q in ctx.split["fit_ids"]))
    subsets = {
        "shares_a_relevant_document_with_a_fitting_query": [q for q in order if qrels[q] & fit_positives],
        "no_relevant_document_shared_with_fitting_queries": [q for q in order if not qrels[q] & fit_positives],
    }
    overlap: dict[str, Any] = {}
    for label, qs in subsets.items():
        entry: dict[str, Any] = {"queries": len(qs)}
        if qs:
            idx = np.array([position[q] for q in qs])
            entry["mean_metrics"] = {
                m: {k: float(np.mean([per_query[m][q][k] for q in qs])) for k in METRIC_KEYS} for m in scores
            }
            if len(qs) >= 2:
                entry["ndcg_differences"] = {
                    name: metrics.paired_bootstrap(vec(a)[idx], vec(b)[idx], seed, samples)
                    for name, a, b, planned, _ in selected if planned
                }
        overlap[label] = entry

    summary = {
        "split": {"dev": "development", "test": "official test"}[split],
        "queries": len(order),
        "query_order": order,
        "variant_order": list(VARIANTS),
        "pairs_per_variant": sum(len(d) for _, d in pair_lists),
        "variants": VARIANTS,
        "retrieval_bm25_top20": retrieve.recall_at_k([{"query_id": q, "doc_ids": docs_of[q]} for q in order], qrels),
        "mean_metrics_all_queries": means,
        "queries_with_a_retrieved_positive": len(hit),
        "conditional_on_retrieved_positive": conditional,
        "ndcg_differences": comparisons,
        "planned_comparisons": [c[0] for c in COMPARISONS if c[3]],
        "development_only_comparisons": [c[0] for c in COMPARISONS if not c[3]],
        "bootstrap": {"seed": seed, "samples": samples, "interval": "paired percentile 95%"},
        "dependence_groups": {"groups": len(groups), "largest": max(len(g) for g in groups), "members": id_groups},
        "overlap_sensitivity": overlap,
    }
    return summary, per_query


def reproduction_check(summary: dict, per_query: dict, scores: dict) -> dict[str, Any]:
    """Compare the dry run with every saved Milestone 1 and Milestone 2 development number."""
    m1 = json.loads((RESULTS / "milestone1" / "dev_summary.json").read_text())
    m2 = json.loads((RESULTS / "milestone2" / "dev_summary.json").read_text())
    pq1 = json.loads((RESULTS / "milestone1" / "dev_per_query.json").read_text())
    pq2 = json.loads((RESULTS / "milestone2" / "dev_per_query.json").read_text())
    m2_names = {"dense": DENSE, UNIFORM: UNIFORM, ADAPTIVE: ADAPTIVE}
    rows: list[dict[str, Any]] = []

    def add(kind: str, name: str, saved: float, new: float) -> None:
        rows.append({"kind": kind, "name": name, "saved": saved, "dry_run": new, "abs_diff": abs(saved - new)})

    for m, v in m1["mean_metrics_all_queries"].items():
        for k in METRIC_KEYS:
            add("mean metric, Milestone 1", f"{m} {k}", v[k], summary["mean_metrics_all_queries"][m][k])
    for old, new in m2_names.items():
        for k in METRIC_KEYS:
            add("mean metric, Milestone 2", f"{old} {k}", m2["mean_metrics_all_queries"][old][k],
                summary["mean_metrics_all_queries"][new][k])
    for m, v in m1["conditional_on_retrieved_positive"].items():
        for k, x in v.items():
            add("conditional metric, Milestone 1", f"{m} {k}", x, summary["conditional_on_retrieved_positive"][m][k])
    for old, new in m2_names.items():
        for k, x in m2["conditional_on_retrieved_positive"][old].items():
            add("conditional metric, Milestone 2", f"{old} {k}", x, summary["conditional_on_retrieved_positive"][new][k])
    for k in ("recall", "fraction_no_hit"):
        add("retrieval", f"BM25 top 20 {k}", m1["retrieval_bm25_top20"][k], summary["retrieval_bm25_top20"][k])
    saved_comparisons = {1: m1["ndcg_differences"], 2: m2["ndcg_differences"]}
    fields = ("mean_difference", "ci95_low", "ci95_high", "grouped_ci95_low", "grouped_ci95_high",
              "queries_better", "queries_worse")
    compared = []
    for name, _, _, _, (milestone, old_name) in COMPARISONS:
        old = saved_comparisons[milestone][old_name]
        compared.append(old_name)
        for f in fields:
            add(f"comparison, Milestone {milestone}", f"{name}: {f}", old[f], summary["ndcg_differences"][name][f])
        for f in ("lists_with_any_order_change", "lists_with_top1_change", "mean_top10_overlap"):
            if f in old:
                add(f"comparison, Milestone {milestone}", f"{name}: {f}", old[f], summary["ndcg_differences"][name][f])
    for saved_pq, names, tag in ((pq1, {m: m for m in pq1}, "Milestone 1"), (pq2, m2_names, "Milestone 2")):
        for old, new in names.items():
            diff = max(abs(saved_pq[old][q][k] - per_query[new][q][k]) for q in saved_pq[old] for k in METRIC_KEYS)
            rows.append({"kind": f"per-query metrics, {tag}", "name": old, "saved": 0.0, "dry_run": diff, "abs_diff": diff})
    score_rows = []
    for path, names in (
        (ARTIFACTS / "milestone1" / "dev_scores_all.json", {m: m for m in VARIANTS if m not in (UNIFORM, ADAPTIVE)}),
        (ARTIFACTS / "milestone2" / "dev_scores.json", m2_names),
    ):
        if path.exists():
            saved_scores = json.loads(path.read_text())
            for old, new in names.items():
                score_rows.append({
                    "variant": new, "source": path.parent.name,
                    "max_abs_score_diff": max(
                        float(np.max(np.abs(np.subtract(saved_scores[old][q], scores[new][q])))) for q in scores[new]
                    ),
                })
    worst = max(rows, key=lambda r: r["abs_diff"])
    not_covered = sorted(
        (set(m1["ndcg_differences"]) | {k for k in m2["ndcg_differences"] if "768" in k}) - set(compared)
    )
    return {
        "tolerance": REPRO_TOLERANCE,
        "values_compared": len(rows),
        "max_abs_diff": worst["abs_diff"],
        "worst": worst,
        "passed": worst["abs_diff"] <= REPRO_TOLERANCE and not not_covered,
        "saved_comparisons_not_covered": not_covered,
        "raw_score_agreement": score_rows,
        "max_abs_raw_score_diff": max((r["max_abs_score_diff"] for r in score_rows), default=None),
        "optional_rank_budgets": "budgets 512 and 1024 are development-only and are not part of the final evaluator",
        "rows": rows,
    }


def run(split: str, confirm: bool = False) -> int:
    from efficient_search import freeze

    out_dir = FINAL_DIR / ("dry_run_dev" if split == "dev" else "test")
    art_dir = FINAL_ART / split
    check_gate(split, confirm, out_dir)
    ctx = Context()
    pair_lists, cands = split_inputs(ctx, split)
    ttok, stok = load_tokenizers(ctx)
    spans = build_spans(ctx, pair_lists, ttok, stok)
    inputs = {
        "queries": len(pair_lists),
        "pairs": len(spans),
        "candidates_fingerprint": lists_fingerprint(pair_lists),
        "text_span_fingerprint": spans_fingerprint(pair_lists, spans),
        "truncated_pairs": sum(v["truncated"] for v in spans.values()),
        "same_inputs_for_all_variants": True,
    }
    scores = score_all(ctx, pair_lists, cands, spans, stok)
    atomic_write_json(art_dir / "scores.json", {"lists": [[q, d] for q, d in pair_lists], "scores": scores})
    # Judgments are read only now, after every score is on disk.
    qrels = ctx.ds.train_qrels if split == "dev" else data.load_test_qrels("final_eval")
    summary, per_query = summarize(ctx, split, pair_lists, scores, qrels)
    summary["inputs"] = inputs
    summary["code"] = freeze.code_state()
    if split == "dev":
        check = reproduction_check(summary, per_query, scores)
        atomic_write_json(out_dir / "reproduction_check.json", check)
        summary["reproduces_saved_development_results"] = check["passed"]
    atomic_write_json(out_dir / "per_query.json", per_query)
    atomic_write_json(out_dir / "summary.json", summary)
    for m, v in summary["mean_metrics_all_queries"].items():
        print(f"{m:22s} {v['ndcg@10']:.4f} {v['mrr@10']:.4f} {v['recall@10']:.4f}")
    for name, c in summary["ndcg_differences"].items():
        print(f"{name}: {c['mean_difference']:+.4f} [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}]")
    if split == "dev":
        print(f"reproduction: {check['values_compared']} values, max abs diff {check['max_abs_diff']:.3g}, "
              f"raw scores {check['max_abs_raw_score_diff']}, passed {check['passed']}")
        return 0 if check["passed"] else 1
    return 0


def score_teacher_test(confirm: bool, dry_run: bool) -> int:
    """Teacher scores for the 6,000 test pairs.  Same gate as the test evaluation."""
    from efficient_search import workflow

    ctx = Context()
    pair_lists, _ = split_inputs(ctx, "test")
    if not dry_run:
        check_gate("test", confirm, FINAL_DIR / "test")
    return workflow.score_teacher(
        "test", None, dry_run, ctx=ctx, pair_lists=pair_lists,
        summary_path=FINAL_DIR / "test" / "teacher_scoring_test.json",
    )
