#!/usr/bin/env python
"""Tables and one figure for the final test results.

Reads only saved summaries; computes nothing new.  Written after the frozen
evaluation and kept outside the frozen code paths.

    python reports/make_final_tables.py            # official test results
    python reports/make_final_tables.py --dev      # same layout for the development dry run
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "final"
LABELS = {
    "bm25": "BM25 (retrieval order)",
    "qwen_teacher": "Qwen3-Reranker-0.6B teacher",
    "minilm_pretrained": "MiniLM-L2 pretrained",
    "onnx_fp32": "Distilled seed 42, ONNX FP32",
    "onnx_int8": "Distilled seed 42, ONNX INT8",
    "uniform_budget768": "Distilled seed 42, uniform rank 192",
    "adaptive_budget768": "Distilled seed 42, adaptive ranks",
}
SUBSETS = {
    "shares_a_relevant_document_with_a_fitting_query": "Shares a relevant document with a fitting query",
    "no_relevant_document_shared_with_fitting_queries": "No relevant document shared with fitting queries",
}


def label(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    arm, seed = name.rsplit("_seed", 1)
    return f"MiniLM-L2 {arm}, seed {seed}"


def ci(c: dict, lo: str = "ci95_low", hi: str = "ci95_high") -> str:
    return f"[{c[lo]:+.4f}, {c[hi]:+.4f}]".replace("-", "−")


def signed(x: float) -> str:
    return f"{x:+.4f}".replace("-", "−")


def tables(s: dict) -> list[str]:
    order = s["variant_order"]
    L = [f"### Retrieval ({s['split']}, {s['queries']} queries)", "",
         "| Queries | BM25 Recall@20 | Queries with no relevant candidate | Queries with a relevant candidate |",
         "|---:|---:|---:|---:|"]
    r = s["retrieval_bm25_top20"]
    misses = s["queries"] - s["queries_with_a_retrieved_positive"]
    L.append(f"| {s['queries']} | {r['recall']:.4f} | {misses} ({r['fraction_no_hit']:.1%}) | {s['queries_with_a_retrieved_positive']} |")
    L += ["", "### All queries (a retrieval miss scores zero)", "",
          "| Variant | NDCG@10 | MRR@10 | Recall@10 |", "|---|---:|---:|---:|"]
    for m in order:
        v = s["mean_metrics_all_queries"][m]
        L.append(f"| {label(m)} | {v['ndcg@10']:.4f} | {v['mrr@10']:.4f} | {v['recall@10']:.4f} |")
    L += ["", f"### Conditional on a relevant candidate ({s['queries_with_a_retrieved_positive']} queries, secondary)", "",
          "| Variant | NDCG@10 | MRR@10 | Recall@10 |", "|---|---:|---:|---:|"]
    for m in order:
        v = s["conditional_on_retrieved_positive"][m]
        L.append(f"| {label(m)} | {v['ndcg@10']:.4f} | {v['mrr@10']:.4f} | {v['recall@10']:.4f} |")
    L += ["", "### Planned comparisons (absolute NDCG@10 difference)", "",
          "| Comparison | Mean | 95% interval, queries | 95% interval, groups | Better / worse / identical | Top document changed |",
          "|---|---:|---|---|---:|---:|"]
    for name in s["planned_comparisons"]:
        c = s["ndcg_differences"][name]
        top = c.get("lists_with_top1_change", "n/a")
        L.append(f"| {name} | {signed(c['mean_difference'])} | {ci(c)} | {ci(c, 'grouped_ci95_low', 'grouped_ci95_high')} | "
                 f"{c['queries_better']} / {c['queries_worse']} / {c['queries_identical']} | {top} |")
    g = s["dependence_groups"]
    L += ["", f"Groups: {g['groups']} dependence groups, largest {g['largest']} queries."]
    for key, title in SUBSETS.items():
        e = s["overlap_sensitivity"][key]
        L += ["", f"### Overlap sensitivity: {title} ({e['queries']} queries)", ""]
        if not e["queries"]:
            L.append("Empty subset.")
            continue
        L += ["| Variant | NDCG@10 | MRR@10 | Recall@10 |", "|---|---:|---:|---:|"]
        for m in order:
            v = e["mean_metrics"][m]
            L.append(f"| {label(m)} | {v['ndcg@10']:.4f} | {v['mrr@10']:.4f} | {v['recall@10']:.4f} |")
        if "ndcg_differences" in e:
            L += ["", "| Comparison | Mean | 95% interval, queries |", "|---|---:|---|"]
            for name in s["planned_comparisons"]:
                c = e["ndcg_differences"][name]
                L.append(f"| {name} | {signed(c['mean_difference'])} | {ci(c)} |")
    return L


def side_by_side(dev: dict, test: dict) -> list[str]:
    L = ["### Development and test side by side (different query sets; not pooled)", "",
         "| Variant | Development NDCG@10 (161 queries) | Test NDCG@10 (300 queries) |", "|---|---:|---:|"]
    for m in test["variant_order"]:
        L.append(f"| {label(m)} | {dev['mean_metrics_all_queries'][m]['ndcg@10']:.4f} | {test['mean_metrics_all_queries'][m]['ndcg@10']:.4f} |")
    L += ["", "| Comparison | Development mean and interval | Test mean and interval |", "|---|---|---|"]
    for name in test["planned_comparisons"]:
        d, t = dev["ndcg_differences"][name], test["ndcg_differences"][name]
        L.append(f"| {name} | {signed(d['mean_difference'])} {ci(d)} | {signed(t['mean_difference'])} {ci(t)} |")
    return L


def figure(dev: dict, test: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = test["planned_comparisons"][::-1]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    for offset, (s, color, tag) in enumerate(((dev, "#7f7f7f", "Development, 161 queries"),
                                              (test, "#1f77b4", "Official test, 300 queries"))):
        ys = [i + (0.16 if offset == 0 else -0.16) for i in range(len(names))]
        mean = [s["ndcg_differences"][n]["mean_difference"] for n in names]
        low = [m - s["ndcg_differences"][n]["ci95_low"] for m, n in zip(mean, names)]
        high = [s["ndcg_differences"][n]["ci95_high"] - m for m, n in zip(mean, names)]
        ax.errorbar(mean, ys, xerr=[low, high], fmt="o", color=color, capsize=3, markersize=5, label=tag)
    ax.axvline(0, color="k", linewidth=0.8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Difference in NDCG@10 (mean and paired 95% bootstrap interval)")
    ax.set_title("Planned comparisons: development and official test shown separately")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)


def main() -> int:
    dev = json.loads((FINAL / "dry_run_dev" / "summary.json").read_text())
    if "--dev" in sys.argv:
        print("\n".join(tables(dev)))
        return 0
    test = json.loads((FINAL / "test" / "summary.json").read_text())
    out = tables(test) + [""] + side_by_side(dev, test)
    (FINAL / "test" / "tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    figure(dev, test, ROOT / "docs" / "figures" / "final_test_comparisons.png")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
