"""Milestone 2 figures, compact report and the proposed frozen configuration."""

from __future__ import annotations

import json
import subprocess
from typing import Any

import numpy as np

from efficient_search import compression as C
from efficient_search.ioutil import (
    ARTIFACTS,
    RESULTS,
    ROOT,
    atomic_write_json,
    atomic_write_text,
    load_config,
    sha256_file,
)
from efficient_search.m2 import M2_DIR, variant_name
from efficient_search.train import CKPT_DIR
from efficient_search.workflow import M1_DIR

SHORT = {
    "bert.encoder.layer.0.intermediate.dense": "L0 intermediate (1536x384)",
    "bert.encoder.layer.0.output.dense": "L0 output (384x1536)",
    "bert.encoder.layer.1.intermediate.dense": "L1 intermediate (1536x384)",
    "bert.encoder.layer.1.output.dense": "L1 output (384x1536)",
}


def figures() -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = load_config()
    budget = cfg["lowrank"]["total_rank"]
    comp = json.loads((M2_DIR / f"compression_budget{budget}.json").read_text())
    paths = comp["target_paths"]
    out_dir = ROOT / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for p, c in zip(paths, colors):
        s = np.array(comp["singular_values"][p])
        energy = np.cumsum(s**2) / comp["squared_frobenius_norm"][p]
        axes[0].plot(np.arange(1, len(s) + 1), s, color=c, label=SHORT[p])
        axes[1].plot(np.arange(1, len(s) + 1), energy, color=c, label=SHORT[p])
        axes[1].plot(comp["variants"]["adaptive"]["ranks"][p],
                     energy[comp["variants"]["adaptive"]["ranks"][p] - 1], "o", color=c)
    axes[0].set(xlabel="Singular value index (randomized SVD, q = 304)", ylabel="Singular value",
                title="Singular-value decay of the four matrices")
    axes[1].axvline(192, color="gray", linestyle="--", linewidth=1)
    axes[1].text(194, 0.42, "uniform rank 192", color="gray", fontsize=8)
    axes[1].set(xlabel="Retained rank", ylabel="Fraction of squared Frobenius norm retained",
                title="Retained spectral energy (dots: adaptive ranks)", ylim=(0.4, 1.0))
    axes[0].legend(fontsize=8)
    x = np.arange(len(paths))
    uni = [comp["variants"]["uniform"]["ranks"][p] for p in paths]
    ada = [comp["variants"]["adaptive"]["ranks"][p] for p in paths]
    axes[2].bar(x - 0.2, uni, 0.4, label="uniform", color="#7f7f7f")
    axes[2].bar(x + 0.2, ada, 0.4, label="adaptive", color="#9467bd")
    for xi, (u, a) in enumerate(zip(uni, ada)):
        axes[2].text(xi - 0.2, u + 3, str(u), ha="center", fontsize=8)
        axes[2].text(xi + 0.2, a + 3, str(a), ha="center", fontsize=8)
    axes[2].set(xticks=x, ylabel="Rank", title=f"Rank per matrix (total {budget} in both arms)", ylim=(0, 250))
    axes[2].set_xticklabels([SHORT[p].split(" (")[0] for p in paths], fontsize=8)
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    f1 = out_dir / "m2_ranks_and_spectra.png"
    fig.savefig(f1, dpi=160)
    plt.close(fig)

    m1 = json.loads((M1_DIR / "dev_summary.json").read_text())["mean_metrics_all_queries"]
    b1 = json.loads((M1_DIR / "benchmark_summary.json").read_text())["variants"]
    m2 = json.loads((M2_DIR / "dev_summary.json").read_text())["mean_metrics_all_queries"]
    b2 = json.loads((M2_DIR / "benchmark_summary.json").read_text())["variants"]
    points = [
        ("Dense distilled", b2["torch_cpu_dense"]["pooled"]["p95_ms"], m2["dense"]["ndcg@10"], "o", "#1f77b4"),
        ("Uniform rank 192", b2["torch_cpu_uniform"]["pooled"]["p95_ms"], m2[variant_name("uniform", budget)]["ndcg@10"], "o", "#7f7f7f"),
        ("Adaptive ranks", b2["torch_cpu_adaptive"]["pooled"]["p95_ms"], m2[variant_name("adaptive", budget)]["ndcg@10"], "o", "#9467bd"),
        ("ONNX FP32", b1["onnx_fp32"]["pooled"]["p95_ms"], m1["onnx_fp32"]["ndcg@10"], "s", "#2ca02c"),
        ("ONNX INT8", b1["onnx_int8"]["pooled"]["p95_ms"], m1["onnx_int8"]["ndcg@10"], "s", "#d62728"),
        ("Qwen teacher", b1["teacher_mps"]["pooled"]["p95_ms"], m1["qwen_teacher"]["ndcg@10"], "^", "#8c564b"),
    ]
    # Left: every measured variant.  Right: the three PyTorch CPU students on a linear axis,
    # because they sit within a few milliseconds and a few thousandths of NDCG of each other.
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.25, 1]})
    offsets = {"Dense distilled": (-78, 52), "Uniform rank 192": (-100, 2), "Adaptive ranks": (-34, -46),
               "ONNX INT8": (6, 30), "ONNX FP32": (16, -20), "Qwen teacher": (-34, -24)}
    for name, x_ms, y, marker, color in points:
        ax.scatter([x_ms], [y], marker=marker, s=60, color=color, zorder=3)
        ax.annotate(f"{name}\n{x_ms:.0f} ms, {y:.4f}", (x_ms, y), textcoords="offset points",
                    xytext=offsets[name], fontsize=8, color=color,
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6, "shrinkA": 0, "shrinkB": 3})
    ax.set_xscale("log")
    ticks = [50, 100, 150, 200, 300, 500, 1000, 2000, 4000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(42, 5200)
    ax.set_ylim(0.686, 0.737)
    ax.set(xlabel="Warm p95 latency per 20-document list, ms (log scale)",
           ylabel="Development NDCG@10 (161 queries)",
           title="All measured variants")
    ax.scatter([], [], marker="o", color="k", label="PyTorch CPU FP32")
    ax.scatter([], [], marker="s", color="k", label="ONNX Runtime CPU")
    ax.scatter([], [], marker="^", color="k", label="PyTorch MPS FP32 (teacher)")
    ax.legend(fontsize=8, loc="upper left", title="Backend (not comparable across backends)", title_fontsize=7)
    ax.grid(True, which="both", alpha=0.25)

    zoom_offsets = {"Dense distilled": (0, 14), "Uniform rank 192": (0, 14), "Adaptive ranks": (0, -32)}
    for (name, x_ms, y, _marker, color), key in zip(points[:3], ("torch_cpu_dense", "torch_cpu_uniform", "torch_cpu_adaptive")):
        runs = [r["p95_ms"] for r in b2[key]["per_run"]]
        zoom.plot([min(runs), max(runs)], [y, y], color=color, linewidth=2.5, alpha=0.35, solid_capstyle="butt", zorder=2)
        zoom.scatter(runs, [y] * len(runs), marker="|", s=90, color=color, zorder=3)
        zoom.scatter([x_ms], [y], marker="o", s=70, color=color, zorder=4)
        zoom.annotate(f"{name}\npooled p95 {x_ms:.1f} ms, NDCG@10 {y:.4f}", (x_ms, y), textcoords="offset points",
                      xytext=zoom_offsets[name], fontsize=8, color=color, ha="center")
    zoom.set_xlim(122, 154)
    zoom.set_ylim(0.6965, 0.7035)
    zoom.set(xlabel="Warm p95 latency per 20-document list, ms (linear scale)",
             ylabel="Development NDCG@10 (161 queries)",
             title="Zoom: PyTorch CPU FP32 students")
    zoom.text(0.02, 0.03, "Dot: pooled p95 over 150 lists.  Ticks and band: the three separate runs.\n"
              "Vertical differences are within the bootstrap intervals (see text).",
              transform=zoom.transAxes, fontsize=7, color="#444444")
    zoom.grid(True, alpha=0.25)
    fig.suptitle("Quality against p95 latency on the M3 Pro (development data)", fontsize=11)
    fig.tight_layout()
    f2 = out_dir / "m2_quality_vs_p95.png"
    fig.savefig(f2, dpi=160)
    plt.close(fig)
    return {"ranks_and_spectra": str(f1.relative_to(ROOT)), "quality_vs_p95": str(f2.relative_to(ROOT))}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def proposed_freeze() -> dict[str, Any]:
    """The configuration proposed for the final test evaluation.  Nothing is evaluated here."""
    from efficient_search.export import onnx_dir
    from efficient_search.pilot import TEACHER_RUNTIME, Context, _teacher_cache

    ctx = Context()
    cfg = ctx.cfg
    budget = cfg["lowrank"]["total_rank"]
    _, teacher_fp = _teacher_cache(ctx)
    candidates = json.loads((RESULTS / "manifests" / "candidates.json").read_text())
    comp = json.loads((M2_DIR / f"compression_budget{budget}.json").read_text())
    odir = onnx_dir("distilled", cfg["training"]["source_seed"])
    weights = {
        f"{arm}_seed{seed}": sha256_file(CKPT_DIR / f"{arm}_seed{seed}" / "model.safetensors")
        for arm in ("supervised", "distilled") for seed in cfg["training"]["seeds"]
    }
    weights["onnx_fp32"] = sha256_file(odir / "model_fp32.onnx")
    weights["onnx_int8"] = sha256_file(odir / "model_int8.onnx")
    for kind in ("uniform", "adaptive"):
        weights[variant_name(kind, budget)] = sha256_file(C.LOWRANK_DIR / variant_name(kind, budget) / "model.safetensors")
    frozen = {
        "status": "PROPOSED - awaiting review; no test evaluation has been run",
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": [
            line for line in _git("status", "--short").splitlines() if "results/frozen/" not in line
        ],
        "protocol_file_sha256": sha256_file(ROOT / "configs" / "protocol.toml"),
        "dataset_archive_sha256": cfg["dataset"]["sha256"],
        "split_fingerprint": ctx.split["fingerprint"],
        "candidate_fingerprints": {k: v["fingerprint"] for k, v in candidates["splits"].items()},
        "bm25": cfg["bm25"],
        "teacher": {**cfg["teacher"], "runtime": TEACHER_RUNTIME, "protocol_fingerprint": teacher_fp},
        "student": cfg["student"],
        "training": cfg["training"],
        "selected_epochs": {
            name: json.loads((M1_DIR / f"train_{name}.json").read_text())["selected_epoch"]
            for name in weights if "_seed" in name
        },
        "weights_sha256": weights,
        "lowrank": {
            **{k: v for k, v in cfg["lowrank"].items() if k != "optional_sensitivity_budgets"},
            "ranks": {kind: comp["variants"][kind]["ranks"] for kind in ("uniform", "adaptive")},
        },
        "inference": {
            "pytorch_students": "CPU FP32, batches of 20 pairs for quality scoring",
            "onnx_students": f"ONNX Runtime CPU, batches of {cfg['benchmark']['student_batch_pairs']} pairs in candidate order",
            "teacher": "MPS FP32, one pair at a time",
            "token_ceiling": 512,
        },
        "evaluation": {
            **cfg["evaluation"],
            "split": "official test, 300 queries, BM25 top 20, all queries kept",
            "primary_metric": "NDCG@10 over all queries; a retrieval miss scores zero",
            "secondary_metrics": ["MRR@10", "Recall@10", "retrieval Recall@20",
                                  "conditional metrics on queries with a relevant candidate"],
            "rows": ["BM25", "Qwen teacher", "MiniLM pretrained", "supervised seeds 42/43/44",
                     "distilled seeds 42/43/44", "ONNX FP32", "ONNX INT8", "uniform rank 192", "adaptive ranks"],
            "planned_comparisons": [
                "distilled - supervised, seed 42 (primary for question 1), plus seeds 43 and 44 and the per-query seed mean",
                "ONNX INT8 - ONNX FP32 (question 2)",
                "adaptive - uniform at total rank 768 (question 3)",
                "Qwen teacher - pretrained MiniLM",
                "Qwen teacher - distilled seed 42 (descriptive)",
                "uniform - dense and adaptive - dense (descriptive)",
            ],
            "sensitivity_analyses": [
                "grouped bootstrap over claims that share evidence or wording",
                "test queries with and without a relevant document that is also relevant for a fitting query",
            ],
            "not_included": "optional rank budgets 512 and 1024 stay development-only",
        },
        "benchmark": cfg["benchmark"],
        "rule": "each frozen variant is scored once on the test split; nothing is tuned on test outcomes",
    }
    atomic_write_json(RESULTS / "frozen" / "proposed_frozen_config.json", frozen)
    return frozen


def report() -> int:
    cfg = load_config()
    budget = cfg["lowrank"]["total_rank"]
    figs = figures()
    comp = json.loads((M2_DIR / f"compression_budget{budget}.json").read_text())
    s = json.loads((M2_DIR / "dev_summary.json").read_text())
    bench = json.loads((M2_DIR / "benchmark_summary.json").read_text())
    proposal = RESULTS / "frozen" / "proposed_frozen_config.json"
    # The reviewed proposal is kept as it was approved; it is only created when absent.
    frozen = json.loads(proposal.read_text()) if proposal.exists() else proposed_freeze()
    mib = 2**20
    L = ["# Milestone 2 compact report (generated)", "",
         "Development data only. See the walkthrough for explanations.", "",
         "| Variant | NDCG@10 | MRR@10 | Recall@10 |", "|---|---:|---:|---:|"]
    for m, v in s["mean_metrics_all_queries"].items():
        L.append(f"| {m} | {v['ndcg@10']:.4f} | {v['mrr@10']:.4f} | {v['recall@10']:.4f} |")
    L += ["", "| Comparison | Mean | Interval (queries) | Interval (groups) | Better / worse | Lists reordered | Top-1 changed |",
          "|---|---:|---|---|---:|---:|---:|"]
    for name, c in s["ndcg_differences"].items():
        L.append(f"| {name} | {c['mean_difference']:+.4f} | [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}] | "
                 f"[{c['grouped_ci95_low']:+.4f}, {c['grouped_ci95_high']:+.4f}] | {c['queries_better']} / {c['queries_worse']} | "
                 f"{c['lists_with_any_order_change']} | {c['lists_with_top1_change']} |")
    L += ["", "| Matrix | Uniform rank | Energy | Rel. error | Adaptive rank | Energy | Rel. error |", "|---|---:|---:|---:|---:|---:|---:|"]
    for u, a in zip(comp["variants"]["uniform"]["matrices"], comp["variants"]["adaptive"]["matrices"]):
        L.append(f"| {u['path']} | {u['rank']} | {u['retained_spectral_energy']:.4f} | {u['relative_frobenius_error']:.4f} | "
                 f"{a['rank']} | {a['retained_spectral_energy']:.4f} | {a['relative_frobenius_error']:.4f} |")
    L += ["", "| Variant | p50 ms | p95 ms | Lists/s | Peak RSS MiB | Parameters |", "|---|---:|---:|---:|---:|---:|"]
    for name, v in bench["variants"].items():
        p = v["pooled"]
        L.append(f"| {name} | {p['p50_ms']:.1f} | {p['p95_ms']:.1f} | {p['lists_per_second']:.2f} | "
                 f"{v['peak_rss_mib_max']:.0f} | {v['settings']['total_parameters']:,} |")
    for kind in ("uniform", "adaptive"):
        v = comp["variants"][kind]
        L.append("")
        L.append(f"{kind}: {v['serialized_bytes'] / mib:.2f} MiB serialized (dense {v['dense_serialized_bytes'] / mib:.2f} MiB), "
                 f"targeted reduction {v['targeted_reduction_fraction']:.4%}, whole model {v['whole_model_parameter_reduction_fraction']:.4%}.")
    L += ["", f"Figures: `{figs['ranks_and_spectra']}`, `{figs['quality_vs_p95']}`. "
          f"Proposed frozen configuration: `results/frozen/proposed_frozen_config.json` (commit {frozen['git_commit'][:7]}).", ""]
    atomic_write_text(M2_DIR / "milestone2_report.md", "\n".join(L))
    print("\n".join(L))
    return 0


__all__ = ["report", "figures", "proposed_freeze", "ARTIFACTS"]
