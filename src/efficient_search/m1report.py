"""Milestone 1 development evaluation and report.  The test split is not touched."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from efficient_search import data, metrics, retrieve
from efficient_search.ioutil import (
    ARTIFACTS,
    ROOT,
    atomic_write_json,
    atomic_write_text,
    load_config,
    sha256_file,
)
from efficient_search.pilot import PILOT_ART, Context, build_spans
from efficient_search.train import CKPT_DIR, SCORES_DIR, run_name
from efficient_search.workflow import M1_DIR, cached_teacher_scores, load_tokenizers, split_lists

LABELS = {
    "bm25": "BM25 (retrieval order)",
    "qwen_teacher": "Qwen3-Reranker-0.6B (teacher)",
    "minilm_pretrained": "MiniLM-L2, pretrained",
    "onnx_fp32": "Distilled seed 42, ONNX FP32",
    "onnx_int8": "Distilled seed 42, ONNX INT8",
}


def label(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    arm, seed = name.rsplit("_seed", 1)
    return f"MiniLM-L2, {arm}, seed {seed}"


ROW_ORDER = (
    ["bm25", "qwen_teacher", "minilm_pretrained"]
    + [f"supervised_seed{s}" for s in (42, 43, 44)]
    + [f"distilled_seed{s}" for s in (42, 43, 44)]
    + ["onnx_fp32", "onnx_int8"]
)


def evaluate_dev() -> int:
    import torch
    from transformers import AutoModelForSequenceClassification

    from efficient_search import student as S
    from efficient_search.export import make_session, onnx_dir, ort_score

    ctx = Context()
    cfg, scfg, tcfg, bcfg = ctx.cfg, ctx.cfg["student"], ctx.cfg["training"], ctx.cfg["benchmark"]
    ttok, stok = load_tokenizers(ctx)
    dev_lists = split_lists(ctx, "dev")
    spans = build_spans(ctx, dev_lists, ttok, stok)
    qrels = ctx.ds.train_qrels
    pairs = {q: [(ctx.ds.queries[q], spans[(q, d)]["text"]) for d in docs] for q, docs in dev_lists}
    torch.set_num_threads(bcfg["cpu_intra_op_threads"])

    scores: dict[str, dict[str, list[float]]] = {
        "bm25": {q: ctx.cands["dev"][q]["scores"] for q, _ in dev_lists},
        "qwen_teacher": cached_teacher_scores(ctx, dev_lists, spans),
    }

    def torch_scores(model) -> dict[str, list[float]]:
        return {q: S.score_pairs(model, stok, scfg, pairs[q], "cpu", 20) for q, _ in dev_lists}

    pretrained = S.load_model(scfg, "cpu").eval()
    scores["minilm_pretrained"] = torch_scores(pretrained)
    # The untouched checkpoint must still reproduce the scores recorded in the pilot.
    pilot_scores = json.loads((PILOT_ART / "student_pretrained_scores.json").read_text())
    reload_diff = max(
        float(np.max(np.abs(np.subtract(scores["minilm_pretrained"][q], pilot_scores[q]))))
        for q in pilot_scores
    )
    from huggingface_hub import hf_hub_download

    weights_path = hf_hub_download(scfg["model"], "model.safetensors", revision=scfg["revision"], local_files_only=True)
    reload_check = {
        "pretrained_weights_sha256": sha256_file(weights_path),
        "max_abs_diff_vs_pilot_scores": reload_diff,
        "pilot_queries_compared": len(pilot_scores),
        "total_parameters": sum(p.numel() for p in pretrained.parameters()),
    }
    del pretrained

    mps_vs_cpu = {}
    for arm in ("supervised", "distilled"):
        for seed in tcfg["seeds"]:
            name = run_name(arm, seed)
            model = AutoModelForSequenceClassification.from_pretrained(CKPT_DIR / name, dtype=torch.float32).eval()
            scores[name] = torch_scores(model)
            trained = json.loads((SCORES_DIR / f"dev_scores_{name}_mps.json").read_text())
            mps_vs_cpu[name] = max(
                float(np.max(np.abs(np.subtract(scores[name][q], trained[q])))) for q in trained
            )
            del model
    odir = onnx_dir("distilled", tcfg["source_seed"])
    for variant, filename in (("onnx_fp32", "model_fp32.onnx"), ("onnx_int8", "model_int8.onnx")):
        session = make_session(odir / filename, bcfg["cpu_intra_op_threads"], bcfg["cpu_inter_op_threads"])
        scores[variant] = {
            q: ort_score(session, stok, scfg["max_length"], pairs[q], bcfg["student_batch_pairs"])
            for q, _ in dev_lists
        }

    order = [q for q, _ in dev_lists]
    docs_of = dict(dev_lists)
    rankings = {
        m: {q: (docs_of[q] if m == "bm25" else metrics.rank_documents(docs_of[q], s[q])) for q in order}
        for m, s in scores.items()
    }
    per_query = {m: metrics.per_query_metrics(r, qrels) for m, r in rankings.items()}
    means = {m: metrics.mean_metrics(pq) for m, pq in per_query.items()}
    hit = [q for q in order if qrels[q] & set(docs_of[q])]
    conditional = {
        m: {k: float(np.mean([per_query[m][q][k] for q in hit])) for k in ("ndcg@10", "mrr@10")}
        for m in scores
    }
    position = {q: i for i, q in enumerate(order)}
    groups = [
        [position[q] for q in g]
        for g in data.group_queries(ctx.ds.queries, {q: qrels[q] for q in order})
    ]
    ecfg = cfg["evaluation"]

    def vec(m: str) -> np.ndarray:
        return np.array([per_query[m][q]["ndcg@10"] for q in order])

    def compare(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        out = metrics.paired_bootstrap(a, b, ecfg["bootstrap_seed"], ecfg["bootstrap_samples"])
        grouped = metrics.grouped_paired_bootstrap(a, b, groups, ecfg["bootstrap_seed"], ecfg["bootstrap_samples"])
        out["grouped_ci95_low"], out["grouped_ci95_high"] = grouped["ci95_low"], grouped["ci95_high"]
        out["groups"] = grouped["groups"]
        out["queries_better"] = int(np.sum(a - b > 1e-12))
        out["queries_worse"] = int(np.sum(a - b < -1e-12))
        return out

    seeds = tcfg["seeds"]
    src = tcfg["source_seed"]
    comparisons = {
        f"distilled - supervised, seed {s}": compare(vec(run_name("distilled", s)), vec(run_name("supervised", s)))
        for s in seeds
    }
    mean_d = np.mean([vec(run_name("distilled", s)) for s in seeds], axis=0)
    mean_s = np.mean([vec(run_name("supervised", s)) for s in seeds], axis=0)
    comparisons["distilled - supervised, per-query mean over seeds"] = compare(mean_d, mean_s)
    comparisons["ONNX INT8 - ONNX FP32"] = compare(vec("onnx_int8"), vec("onnx_fp32"))
    comparisons["Qwen teacher - MiniLM pretrained"] = compare(vec("qwen_teacher"), vec("minilm_pretrained"))
    comparisons[f"Qwen teacher - distilled seed {src} (descriptive)"] = compare(vec("qwen_teacher"), vec(run_name("distilled", src)))
    comparisons[f"distilled seed {src} - MiniLM pretrained"] = compare(vec(run_name("distilled", src)), vec("minilm_pretrained"))
    comparisons[f"supervised seed {src} - MiniLM pretrained"] = compare(vec(run_name("supervised", src)), vec("minilm_pretrained"))

    # Error analysis for the primary pair: largest per-query moves in both directions.
    d_name, s_name = run_name("distilled", src), run_name("supervised", src)
    diff = vec(d_name) - vec(s_name)

    def first_positive_rank(m: str, q: str):
        for i, d in enumerate(rankings[m][q]):
            if d in qrels[q]:
                return i + 1
        return None

    def describe(i: int) -> dict[str, Any]:
        q = order[i]
        return {
            "query_id": q,
            "claim": ctx.ds.queries[q],
            "ndcg_difference": float(diff[i]),
            "positives": len(qrels[q]),
            "positives_in_shortlist": len(qrels[q] & set(docs_of[q])),
            "first_positive_rank": {m: first_positive_rank(m, q) for m in ("bm25", s_name, d_name, "qwen_teacher")},
        }

    ranked = np.argsort(diff, kind="stable")
    errors = {
        "pair": f"{d_name} minus {s_name}",
        "improved": int(np.sum(diff > 1e-12)),
        "degraded": int(np.sum(diff < -1e-12)),
        "unchanged": int(np.sum(np.abs(diff) <= 1e-12)),
        "largest_improvements": [describe(i) for i in ranked[::-1][:5] if diff[i] > 1e-12],
        "largest_degradations": [describe(i) for i in ranked[:5] if diff[i] < -1e-12],
    }
    summary = {
        "split": "development",
        "queries": len(order),
        "retrieval_bm25_top20": retrieve.recall_at_k([ctx.cands["dev"][q] for q in order], qrels),
        "mean_metrics_all_queries": means,
        "queries_with_a_retrieved_positive": len(hit),
        "conditional_on_retrieved_positive": conditional,
        "ndcg_differences": comparisons,
        "per_seed_mean_difference_distilled_minus_supervised": {
            str(s): comparisons[f"distilled - supervised, seed {s}"]["mean_difference"] for s in seeds
        },
        "dependence_groups": {"groups": len(groups), "largest": max(len(g) for g in groups)},
        "checkpoint_reload_max_abs_mps_vs_cpu": mps_vs_cpu,
        "original_student_reload": reload_check,
        "onnx_scoring_policy": f"batches of {bcfg['student_batch_pairs']} pairs in candidate order, as in the benchmark; "
        "dynamic INT8 activation ranges depend on batch composition",
        "error_analysis": errors,
    }
    atomic_write_json(ARTIFACTS / "milestone1" / "dev_scores_all.json", scores)
    atomic_write_json(M1_DIR / "dev_per_query.json", per_query)
    atomic_write_json(M1_DIR / "dev_summary.json", summary)
    for m, v in means.items():
        print(f"{label(m):45s} {v['ndcg@10']:.4f} {v['mrr@10']:.4f} {v['recall@10']:.4f}")
    for name, c in comparisons.items():
        print(f"{name}: {c['mean_difference']:+.4f} [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}]")
    return 0


def _figure(runs: dict[str, dict]) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    colors = {"supervised": "#1f77b4", "distilled": "#d62728"}
    styles = {42: "-", 43: "--", 44: ":"}
    for run in runs.values():
        epochs = [c["epoch"] for c in run["curve"]]
        axes[0].plot(epochs, [c["dev"]["ndcg@10"] for c in run["curve"]], styles[run["seed"]],
                     color=colors[run["arm"]], marker="o", label=f"{run['arm']}, seed {run['seed']}")
        axes[1].plot(epochs[1:], [c["train_label_loss"] for c in run["curve"][1:]], styles[run["seed"]],
                     color=colors[run["arm"]], marker="o", label=f"{run['arm']}, seed {run['seed']}")
    axes[0].set(xlabel="Epoch (0 = pretrained)", ylabel="Development NDCG@10 (161 queries)",
                title="Development quality", xticks=[0, 1, 2, 3])
    axes[1].set(xlabel="Epoch", ylabel="Mean training label loss (nats)", title="Label loss on fitting lists",
                xticks=[1, 2, 3])
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    path = ROOT / "docs" / "figures" / "m1_training_curves.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    return str(path.relative_to(ROOT))


def report() -> int:
    from efficient_search.benchmark import model_bytes

    cfg = load_config()
    seeds = cfg["training"]["seeds"]
    s = json.loads((M1_DIR / "dev_summary.json").read_text())
    runs = {
        run_name(a, sd): json.loads((M1_DIR / f"train_{run_name(a, sd)}.json").read_text())
        for a in ("supervised", "distilled") for sd in seeds
    }
    parity = json.loads((M1_DIR / "export_parity.json").read_text())
    quant = json.loads((M1_DIR / "quantization.json").read_text())
    bench = json.loads((M1_DIR / "benchmark_summary.json").read_text())
    sizes = model_bytes()
    atomic_write_json(M1_DIR / "model_bytes.json", sizes)
    figure = _figure(runs)
    scoring = {sp: json.loads((M1_DIR / f"teacher_scoring_{sp}.json").read_text()) for sp in ("fit", "dev")}
    mib = 2**20

    L = [
        "# Milestone 1 report: distillation and INT8 inference",
        "",
        f"All numbers are on the {s['queries']} development queries with the fixed BM25 top 20. "
        "The official test split has not been evaluated. Decisions here are development decisions, not final evidence.",
        "",
        "## Ranking quality on development data (all queries; a retrieval miss scores zero)",
        "",
        "| Method | NDCG@10 | MRR@10 | Recall@10 |",
        "|---|---:|---:|---:|",
    ]
    for m in ROW_ORDER:
        v = s["mean_metrics_all_queries"][m]
        L.append(f"| {label(m)} | {v['ndcg@10']:.4f} | {v['mrr@10']:.4f} | {v['recall@10']:.4f} |")
    r = s["retrieval_bm25_top20"]
    L += [
        "",
        f"Candidate retrieval: BM25 Recall@20 = {r['recall']:.4f}; {r['fraction_no_hit']:.1%} of queries have no relevant "
        "document in the shortlist, and those queries score zero for every reranker.",
        "",
        "## Planned comparisons (absolute NDCG@10 differences)",
        "",
        "| Comparison | Mean | Paired 95% interval over queries | Interval resampling dependence groups | Better / worse queries |",
        "|---|---:|---|---|---:|",
    ]
    for name, c in s["ndcg_differences"].items():
        L.append(
            f"| {name} | {c['mean_difference']:+.4f} | [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}] | "
            f"[{c['grouped_ci95_low']:+.4f}, {c['grouped_ci95_high']:+.4f}] | {c['queries_better']} / {c['queries_worse']} |"
        )
    L += [
        "",
        f"Intervals use 10,000 paired bootstrap draws with seed 2026. The grouped column resamples the "
        f"{s['dependence_groups']['groups']} groups of claims that share evidence or wording. "
        "Intervals describe query variability only. Training variability is shown by the three seeds: "
        "distilled minus supervised per seed is "
        + ", ".join(f"{v:+.4f} (seed {k})" for k, v in s["per_seed_mean_difference_distilled_minus_supervised"].items())
        + ". An interval that spans zero leaves the direction uncertain.",
        "",
        "## Secondary analysis: queries with at least one relevant candidate",
        "",
        f"{s['queries_with_a_retrieved_positive']} of {s['queries']} queries. Kept separate from the primary outcome.",
        "",
        "| Method | NDCG@10 | MRR@10 |",
        "|---|---:|---:|",
    ]
    for m in ROW_ORDER:
        v = s["conditional_on_retrieved_positive"][m]
        L.append(f"| {label(m)} | {v['ndcg@10']:.4f} | {v['mrr@10']:.4f} |")
    L += [
        "",
        "## Training",
        "",
        "| Run | Selected epoch | Dev NDCG@10 by epoch (0 = pretrained) | Train seconds | Validation seconds | Peak RSS MiB |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for name, run in runs.items():
        curve = ", ".join(f"{c['dev']['ndcg@10']:.4f}" for c in run["curve"])
        L.append(
            f"| {label(name)} | {run['selected_epoch']} | {curve} | {run['train_seconds']:.1f} | "
            f"{run['validation_seconds']:.1f} | {run['peak_rss_mib']:.0f} |"
        )
    t = cfg["training"]
    L += [
        "",
        f"Both arms use the same initial weights, lists, text spans, labels, shuffle order, AdamW (lr {t['learning_rate']}, "
        f"weight decay {t['weight_decay']}), gradient norm cap {t['max_grad_norm']}, {t['queries_per_update']} queries per update, "
        f"constant learning rate and {t['epochs']} epochs on MPS in FP32. The distilled arm adds the soft loss with "
        f"alpha {t['alpha']} and T {t['temperature']}. MPS runs are seeded but not guaranteed bitwise repeatable. "
        f"Training curves: `{figure}`.",
        "",
        f"Teacher scoring: {scoring['fit']['pairs']} fit pairs and {scoring['dev']['pairs']} development pairs cached; "
        f"this run scored {scoring['fit']['pairs_scored_this_run'] + scoring['dev']['pairs_scored_this_run']} pairs in "
        f"{(scoring['fit']['scoring_seconds_this_run'] + scoring['dev']['scoring_seconds_this_run']) / 60:.1f} minutes. "
        f"{scoring['fit']['positives_added_from_outside_bm25_top20']} fit positives come from outside the BM25 top 20. "
        f"Truncation at 512 tokens: {scoring['fit']['spans']['truncation_rate']:.1%} of fit pairs, "
        f"{scoring['dev']['spans']['truncation_rate']:.1%} of development pairs.",
        "",
        "## ONNX export parity (distilled, seed 42)",
        "",
        f"- Exporter: {parity['exporter']}; opset {parity['opset']}; checker {parity['checker']}; dynamic batch and sequence axes.",
        f"- PyTorch CPU FP32 vs ONNX Runtime CPU FP32 on {parity['pairs_compared']} development pairs, batches of "
        f"{parity['batch_size']} with a final batch of {parity['final_batch_size']}: max absolute logit error "
        f"{parity['max_abs_logit_error']:.2e}; allclose at atol = rtol = 1e-4: {parity['allclose']}; "
        f"queries with any ranking change: {parity['queries_with_any_ranking_change']}; mean top-10 overlap {parity['mean_top10_overlap']:.4f}.",
        "",
        "## INT8 quantization",
        "",
        f"- Settings: {quant['settings']['method']}, weights {quant['settings']['weight_type']}, per-channel "
        f"{quant['settings']['per_channel']}, operators {quant['settings']['op_types_to_quantize']}, activations quantized at run time.",
        f"- Integer weight tensors: {quant['integer_weight_count']} ({quant['integer_weight_elements']:,} int8 elements). "
        f"Operators after conversion: " + ", ".join(f"{k} {v}" for k, v in quant["op_counts_int8"].items() if "Integer" in k or "Quantize" in k or k in ("MatMul", "Gemm")) + ".",
        f"- Remaining MatMul or Gemm nodes: {len(quant['remaining_ops_of_quantized_types'])} "
        f"({sum(x['has_constant_weight'] for x in quant['remaining_ops_of_quantized_types'])} with a constant weight). "
        "Embeddings, layer normalization and biases stay FP32.",
        f"- Graph size: FP32 {quant['file_bytes_fp32'] / mib:.1f} MiB, INT8 {quant['file_bytes_int8'] / mib:.1f} MiB.",
        "",
        "## Local inference benchmark (M3 Pro, one query with 20 documents, warm, concurrency one)",
        "",
        "| Variant | Runtime and settings | p50 ms | p95 ms | Lists/s | Peak RSS MiB | Stored weights MiB |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    stored = {
        "onnx_fp32": sizes["onnx_fp32_bytes"], "onnx_int8": sizes["onnx_int8_bytes"],
        "torch_cpu_distilled": sizes["pytorch_safetensors_bytes"],
    }
    for name, v in bench["variants"].items():
        st = v["settings"]
        setting = f"{st['runtime']} {st['device']}, {st['dtype']}, batch {st['batch_pairs']}"
        if "intra_op_threads" in st:
            setting += f", {st['intra_op_threads']} intra-op / {st['inter_op_threads']} inter-op threads"
        size = f"{stored[name] / mib:.1f}" if name in stored else "1136.4 (safetensors, not measured here)"
        p = v["pooled"]
        L.append(
            f"| {st['description']} | {setting} | {p['p50_ms']:.1f} | {p['p95_ms']:.1f} | {p['lists_per_second']:.2f} | "
            f"{v['peak_rss_mib_max']:.0f} | {size} |"
        )
    L += [
        "",
        f"Three fresh-process runs per variant, 5 warm-up lists then 50 timed lists per run (150 pooled), model order rotated. "
        f"Timed path: tokenization from raw text, inference, score transfer, sort. Power: {bench['environment']['power']}. "
        f"Tokenizer and config files add {sizes['tokenizer_and_config_bytes'] / mib:.2f} MiB. "
        "Compare speed and memory only within a runtime: the ONNX FP32 and INT8 rows are the matched pair. "
        "The teacher row is a different backend and model and is shown for scale only.",
        "",
        "Per-run p50 / p95 ms: "
        + "; ".join(
            f"{name}: " + ", ".join(f"{x['p50_ms']:.1f}/{x['p95_ms']:.1f}" for x in v["per_run"])
            for name, v in bench["variants"].items()
        ) + ".",
        "",
        "## Checks",
        "",
        f"- Original student: weights sha256 `{s['original_student_reload']['pretrained_weights_sha256'][:16]}…`, reloaded and "
        f"rescored on {s['original_student_reload']['pilot_queries_compared']} pilot queries with max absolute difference "
        f"{s['original_student_reload']['max_abs_diff_vs_pilot_scores']:.1e} from the pilot scores.",
        "- Selected checkpoints reloaded on CPU vs scores recorded on MPS during training, max absolute difference: "
        + ", ".join(f"{k} {v:.1e}" for k, v in s["checkpoint_reload_max_abs_mps_vs_cpu"].items()) + ".",
        f"- ONNX scoring policy: {s['onnx_scoring_policy']}.",
        "",
        "## Error analysis: distilled seed 42 against supervised seed 42",
        "",
    ]
    e = s["error_analysis"]
    L.append(f"{e['improved']} queries improved, {e['degraded']} degraded, {e['unchanged']} unchanged.")
    for title, key in (("Largest improvements", "largest_improvements"), ("Largest degradations", "largest_degradations")):
        L += ["", f"**{title}**", "", "| Query | NDCG@10 change | First relevant rank: BM25 / supervised / distilled / Qwen | Claim |", "|---|---:|---|---|"]
        for row in e[key]:
            fr = row["first_positive_rank"]
            ranks = " / ".join(
                str(fr[m]) if fr[m] else "missed"
                for m in ("bm25", "supervised_seed42", "distilled_seed42", "qwen_teacher")
            )
            L.append(f"| {row['query_id']} | {row['ndcg_difference']:+.3f} | {ranks} | {row['claim'][:110]} |")
    last_epoch = all(run["selected_epoch"] == cfg["training"]["epochs"] for run in runs.values())
    L += [
        "",
        "## Notes and limits",
        "",
        "- " + ("Every run selected the last epoch, so development NDCG@10 was still rising at the 3-epoch limit. "
                "The epoch limit was fixed in advance and was not extended." if last_epoch
                else "Selected epochs differ across runs; see the training table."),
        "- Development queries were used for checkpoint selection, so these numbers are optimistic for the trained students.",
        "- The benchmark was run twice. The first attempt coincided with a macOS background job and is kept unchanged in "
        "`results/milestone1/benchmark_first_attempt_background_load/`; the table above is the rerun.",
        "- ONNX Runtime FP32 and PyTorch CPU FP32 are different runtimes. Their gap is an observation about these two "
        "configurations, not an effect of compression.",
        "- Seed 42 remains the source checkpoint for quantization and for the low-rank study regardless of which seed scored highest.",
        "",
    ]
    atomic_write_text(M1_DIR / "milestone1_report.md", "\n".join(L))
    print("\n".join(L))
    return 0
