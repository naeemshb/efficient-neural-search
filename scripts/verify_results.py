#!/usr/bin/env python
"""Independent check of the reported results and of the frozen configuration.

This script does not import the ``efficient_search`` package.  It re-implements
ranking, NDCG@10, MRR@10, Recall@10, the paired bootstrap, the grouped
bootstrap and the query grouping from their written definitions, using only
the standard library and NumPy, and compares what it computes with the saved
summaries.

    python scripts/verify_results.py --split dev      # development dry run
    python scripts/verify_results.py --frozen         # hashes in the frozen configuration
    python scripts/verify_results.py --split test     # only after the single test evaluation exists

With the local score file and data present it starts from raw scores.  Without
them it starts from the committed per-query metrics and says so.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-9
SEEDS = (42, 43, 44)
VARIANTS = (
    ["bm25", "qwen_teacher", "minilm_pretrained"]
    + [f"supervised_seed{s}" for s in SEEDS]
    + [f"distilled_seed{s}" for s in SEEDS]
    + ["onnx_fp32", "onnx_int8", "uniform_budget768", "adaptive_budget768"]
)
# name -> (left variants, right variants, planned for test).  Several variants on a side: per-query mean.
COMPARISONS = {
    **{f"distilled - supervised, seed {s}": ([f"distilled_seed{s}"], [f"supervised_seed{s}"], True) for s in SEEDS},
    "distilled - supervised, per-query mean over seeds":
        ([f"distilled_seed{s}" for s in SEEDS], [f"supervised_seed{s}" for s in SEEDS], True),
    "ONNX INT8 - ONNX FP32": (["onnx_int8"], ["onnx_fp32"], True),
    "adaptive - uniform, total rank 768": (["adaptive_budget768"], ["uniform_budget768"], True),
    "Qwen teacher - MiniLM pretrained": (["qwen_teacher"], ["minilm_pretrained"], True),
    "Qwen teacher - distilled seed 42 (descriptive)": (["qwen_teacher"], ["distilled_seed42"], True),
    "uniform - dense, total rank 768 (descriptive)": (["uniform_budget768"], ["distilled_seed42"], True),
    "adaptive - dense, total rank 768 (descriptive)": (["adaptive_budget768"], ["distilled_seed42"], True),
    "distilled seed 42 - MiniLM pretrained": (["distilled_seed42"], ["minilm_pretrained"], False),
    "supervised seed 42 - MiniLM pretrained": (["supervised_seed42"], ["minilm_pretrained"], False),
}
METRICS = ("ndcg@10", "mrr@10", "recall@10")


class Report:
    def __init__(self) -> None:
        self.checks = 0
        self.failures: list[str] = []
        self.worst = 0.0

    def close(self, name: str, expected: float, actual: float) -> None:
        self.checks += 1
        diff = abs(float(expected) - float(actual))
        self.worst = max(self.worst, diff)
        if not diff <= TOL:
            self.failures.append(f"{name}: saved {expected!r}, recomputed {actual!r}")

    def same(self, name: str, expected, actual) -> None:
        self.checks += 1
        if expected != actual:
            self.failures.append(f"{name}: saved {str(expected)[:80]}, recomputed {str(actual)[:80]}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def read_qrels(path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        rows = csv.reader(fh, delimiter="\t")
        next(rows)
        for qid, did, score in rows:
            if int(score) > 0:
                qrels.setdefault(qid.strip(), set()).add(did.strip())
    return qrels


# ------------------------------------------------------------------ metric definitions

def rank(doc_ids: list[str], scores: list[float]) -> list[str]:
    """Descending score; equal scores in ascending document-id string order."""
    return [doc_ids[i] for i in sorted(range(len(doc_ids)), key=lambda i: (-scores[i], doc_ids[i]))]


def query_metrics(ranked: list[str], positives: set[str]) -> dict[str, float]:
    top = ranked[:10]
    gains = [1.0 if d in positives else 0.0 for d in top]
    dcg = sum(g / math.log2(pos + 2) for pos, g in enumerate(gains))
    ideal = sum(1.0 / math.log2(pos + 2) for pos in range(min(len(positives), 10)))  # all known positives
    first = next((pos for pos, g in enumerate(gains) if g), None)
    return {
        "ndcg@10": dcg / ideal,
        "mrr@10": 0.0 if first is None else 1.0 / (first + 1),
        "recall@10": sum(gains) / len(positives),
    }


def bootstrap(diff: np.ndarray, seed: int, samples: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(diff), size=(samples, len(diff)))
    low, high = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def grouped_bootstrap(diff: np.ndarray, groups: list[list[int]], seed: int, samples: int) -> tuple[float, float]:
    totals = np.array([diff[g].sum() for g in groups])
    sizes = np.array([len(g) for g in groups], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(samples, len(groups)))
    low, high = np.percentile(totals[draws].sum(axis=1) / sizes[draws].sum(axis=1), [2.5, 97.5])
    return float(low), float(high)


def id_key(value: str):
    return (int(value), "") if value.isdigit() else (1 << 62, value)


def dependence_groups(claims: dict[str, str], qrels: dict[str, set[str]]) -> list[list[str]]:
    """Connected components: same normalized claim, or a shared relevant document."""
    def norm(text: str) -> str:
        text = re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFKC", text).casefold())
        return " ".join(text.split())

    ids = sorted(qrels, key=id_key)
    neighbours: dict[str, set[str]] = {q: set() for q in ids}
    owners: dict[tuple[str, str], list[str]] = {}
    for q in ids:
        for key in [("claim", norm(claims[q]))] + [("doc", d) for d in qrels[q]]:
            owners.setdefault(key, []).append(q)
    for members in owners.values():
        for q in members[1:]:
            neighbours[q].add(members[0])
            neighbours[members[0]].add(q)
    seen: set[str] = set()
    groups = []
    for q in ids:
        if q in seen:
            continue
        stack, component = [q], []
        seen.add(q)
        while stack:
            x = stack.pop()
            component.append(x)
            for y in neighbours[x] - seen:
                seen.add(y)
                stack.append(y)
        groups.append(sorted(component, key=id_key))
    return sorted(groups, key=lambda g: id_key(g[0]))


# ------------------------------------------------------------------ result verification

def check_results(split: str, report: Report) -> None:
    out_dir = ROOT / "results" / "final" / ("dry_run_dev" if split == "dev" else "test")
    if not (out_dir / "summary.json").exists():
        sys.exit(f"no saved evaluation at {out_dir.relative_to(ROOT)}; nothing to verify"
                 + (" (the test split has not been evaluated)" if split == "test" else ""))
    summary = json.loads((out_dir / "summary.json").read_text())
    saved_pq = json.loads((out_dir / "per_query.json").read_text())
    seed, samples = summary["bootstrap"]["seed"], summary["bootstrap"]["samples"]
    report.same("variant list", VARIANTS, summary["variant_order"])
    report.same("variant descriptions", sorted(VARIANTS), sorted(summary["variants"]))

    score_path = ROOT / "artifacts" / "final" / split / "scores.json"
    data_dir = ROOT / "data" / "scifact"
    raw = score_path.exists() and data_dir.exists()
    if raw:
        saved = json.loads(score_path.read_text())
        lists = [(q, docs) for q, docs in saved["lists"]]
        order = [q for q, _ in lists]
        docs_of = dict(lists)
        qrels = read_qrels(data_dir / "qrels" / ("train.tsv" if split == "dev" else "test.tsv"))
        # Same queries and the same original candidate lists for every variant.
        cand_rows = [json.loads(line) for line in
                     (ROOT / "artifacts" / "candidates" / f"bm25_top20_{split}.jsonl").read_text().splitlines()]
        report.same("lists equal the original BM25 candidates", [[r["query_id"], r["doc_ids"]] for r in cand_rows],
                    [[q, d] for q, d in lists])
        report.same("candidate fingerprint", summary["inputs"]["candidates_fingerprint"],
                    sha256_json([[q, d] for q, d in lists]))
        report.same("every list has 20 distinct candidates", True,
                    all(len(d) == 20 and len(set(d)) == 20 for _, d in lists))
        report.same("query order", summary["query_order"], order)
        report.same("variants in score file", sorted(VARIANTS), sorted(saved["scores"]))
        for m in VARIANTS:
            report.same(f"{m}: scored on exactly the shared queries", sorted(order), sorted(saved["scores"][m]))
            report.same(f"{m}: one score per candidate", True,
                        all(len(saved["scores"][m][q]) == len(docs_of[q]) for q in order))
        per_query = {}
        rankings = {}
        for m in VARIANTS:
            rankings[m] = {q: (docs_of[q] if m == "bm25" else rank(docs_of[q], saved["scores"][m][q])) for q in order}
            per_query[m] = {q: query_metrics(rankings[m][q], qrels[q]) for q in order}
            for q in order:
                for k in METRICS:
                    report.close(f"per-query {m} {q} {k}", saved_pq[m][q][k], per_query[m][q][k])
    else:
        print("note: raw scores or data not found; starting from the committed per-query metrics")
        per_query = saved_pq
        order = summary["query_order"]

    for m in VARIANTS:
        for k in METRICS:
            report.close(f"mean {m} {k}", summary["mean_metrics_all_queries"][m][k],
                         sum(per_query[m][q][k] for q in order) / len(order))
    report.same("query count", summary["queries"], len(order))

    position = {q: i for i, q in enumerate(order)}
    if raw:
        hit = [q for q in order if qrels[q] & set(docs_of[q])]
        report.same("queries with a retrieved positive", summary["queries_with_a_retrieved_positive"], len(hit))
        for m in VARIANTS:
            for k in METRICS:
                report.close(f"conditional {m} {k}", summary["conditional_on_retrieved_positive"][m][k],
                             sum(per_query[m][q][k] for q in hit) / len(hit))
        recall20 = sum(len(qrels[q] & set(docs_of[q])) / len(qrels[q]) for q in order) / len(order)
        report.close("retrieval Recall@20", summary["retrieval_bm25_top20"]["recall"], recall20)
        report.close("share of queries with no relevant candidate", summary["retrieval_bm25_top20"]["fraction_no_hit"],
                     1 - len(hit) / len(order))
        claims = {}
        with open(data_dir / "queries.jsonl", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                claims[str(row["_id"]).strip()] = row["text"]
        id_groups = dependence_groups(claims, {q: qrels[q] for q in order})
        report.same("dependence groups", summary["dependence_groups"]["members"], id_groups)
    else:
        id_groups = summary["dependence_groups"]["members"]
    groups = [[position[q] for q in g] for g in id_groups]

    def vector(names: list[str]) -> np.ndarray:
        return np.mean([[per_query[m][q]["ndcg@10"] for q in order] for m in names], axis=0)

    expected_names = [n for n, (_, _, planned) in COMPARISONS.items() if planned or split == "dev"]
    report.same("comparison list", sorted(expected_names), sorted(summary["ndcg_differences"]))
    for name in expected_names:
        left, right, _ = COMPARISONS[name]
        diff = vector(left) - vector(right)
        s = summary["ndcg_differences"][name]
        mean, low, high = bootstrap(diff, seed, samples)
        g_low, g_high = grouped_bootstrap(diff, groups, seed, samples)
        report.close(f"{name}: mean", s["mean_difference"], mean)
        report.close(f"{name}: interval low", s["ci95_low"], low)
        report.close(f"{name}: interval high", s["ci95_high"], high)
        report.close(f"{name}: grouped low", s["grouped_ci95_low"], g_low)
        report.close(f"{name}: grouped high", s["grouped_ci95_high"], g_high)
        report.same(f"{name}: better / worse / identical",
                    [s["queries_better"], s["queries_worse"], s["queries_identical"]],
                    [int((diff > 1e-12).sum()), int((diff < -1e-12).sum()), int((np.abs(diff) <= 1e-12).sum())])
        if raw and len(left) == 1 and len(right) == 1:
            a, b = rankings[left[0]], rankings[right[0]]
            report.same(f"{name}: lists with a changed top document", s["lists_with_top1_change"],
                        sum(a[q][0] != b[q][0] for q in order))

    if raw:
        split_manifest = json.loads((ROOT / "results" / "manifests" / "split.json").read_text())
        train_qrels = read_qrels(data_dir / "qrels" / "train.tsv")
        fit_positives = set().union(*(train_qrels[q] for q in split_manifest["fit_ids"]))
        shared = [q for q in order if qrels[q] & fit_positives]
        sens = summary["overlap_sensitivity"]
        report.same("overlap subset size", sens["shares_a_relevant_document_with_a_fitting_query"]["queries"], len(shared))
        report.same("non-overlap subset size", sens["no_relevant_document_shared_with_fitting_queries"]["queries"],
                    len(order) - len(shared))
        for label, qs in (("shares_a_relevant_document_with_a_fitting_query", shared),
                          ("no_relevant_document_shared_with_fitting_queries", [q for q in order if q not in set(shared)])):
            for m in VARIANTS if qs else []:
                report.close(f"{label} {m} ndcg@10", sens[label]["mean_metrics"][m]["ndcg@10"],
                             sum(per_query[m][q]["ndcg@10"] for q in qs) / len(qs))
            if len(qs) >= 2:
                idx = np.array([position[q] for q in qs])
                for name, s in sens[label]["ndcg_differences"].items():
                    left, right, _ = COMPARISONS[name]
                    mean, low, high = bootstrap((vector(left) - vector(right))[idx], seed, samples)
                    report.close(f"{label} {name}: mean", s["mean_difference"], mean)
                    report.close(f"{label} {name}: low", s["ci95_low"], low)
                    report.close(f"{label} {name}: high", s["ci95_high"], high)


# ------------------------------------------------------------------ frozen configuration

def hub_root() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def resolve(key: str) -> Path:
    if key.startswith("hf://"):
        repo, rest = key[5:].split("@", 1)
        revision, name = rest.split("/", 1)
        return hub_root() / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / name
    return ROOT / key


def check_frozen(report: Report) -> None:
    path = ROOT / "results" / "frozen" / "frozen_config.json"
    if not path.exists():
        sys.exit("no frozen configuration found")
    frozen = json.loads(path.read_text())
    fp = frozen["fingerprints"]
    files: dict[str, str] = {}
    files.update(fp["tokenizers"]["student_files_sha256"])
    files.update(fp["tokenizers"]["teacher_files_sha256"])
    files.update(fp["checkpoints"]["model_config_sha256"])
    files.update(fp["dataset"]["candidate_files_sha256"])
    files.update(fp["saved_results_sha256"])
    files.update({"data/scifact/" + k: v for k, v in fp["dataset"]["extracted_files_sha256"].items()})
    files["data/raw/scifact.zip"] = fp["dataset"]["archive_sha256"]
    files["configs/protocol.toml"] = fp["protocol_file_sha256"]
    files["uv.lock"] = fp["dependencies"]["uv_lock_sha256"]
    for name, rel in fp["checkpoints"]["weight_files"].items():
        files[rel] = fp["checkpoints"]["weights_sha256"][name]
    settings = frozen["settings"]
    for role, name in (("teacher", "qwen_teacher"), ("student", "minilm_pretrained")):
        key = f"hf://{settings[role]['model']}@{settings[role]['revision']}/model.safetensors"
        files[key] = fp["checkpoints"]["weights_sha256"][name]
    for kind, v in fp["factorization"]["variants"].items():
        files[f"artifacts/lowrank/{kind}_budget{fp['factorization']['total_rank']}/rank_manifest.json"] = v["rank_manifest_sha256"]
        report.same(f"{kind}: total rank", fp["factorization"]["total_rank"], sum(v["ranks"].values()))
    missing = 0
    for key, expected in sorted(files.items()):
        target = resolve(key)
        if not target.exists():
            missing += 1
            report.failures.append(f"missing file for {key}")
            continue
        report.same(f"sha256 {key}", expected, sha256_file(target))
    for obj, expected in fp["code"]["git_objects"].items():
        actual = subprocess.run(["git", "rev-parse", f"HEAD:{obj}"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        report.same(f"git object {obj}", expected, actual)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *fp["code"]["git_objects"]], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    report.same("no uncommitted change in code", "", dirty)
    report.same("13 frozen variants", sorted(VARIANTS), sorted(frozen["evaluation"]["variants"]))
    report.same("planned comparisons", [n for n, c in COMPARISONS.items() if c[2]],
                frozen["evaluation"]["planned_comparisons"])
    for name in ("dev", "test"):
        report.same(f"{name}: all variants share one input set", VARIANTS,
                    fp["inputs"][name]["variants_sharing_these_inputs"])
    report.same("test inputs: 300 queries, 20 candidates each, 6,000 pairs",
                [300, [20], 6000],
                [fp["inputs"]["test"]["queries"], fp["inputs"]["test"]["candidates_per_query"], fp["inputs"]["test"]["pairs"]])
    print(f"files hashed: {len(files) - missing} of {len(files)}; status: {frozen['status']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--frozen", action="store_true")
    args = parser.parse_args()
    if not args.split and not args.frozen:
        parser.error("choose --split dev, --split test or --frozen")
    report = Report()
    if args.frozen:
        check_frozen(report)
    if args.split:
        check_results(args.split, report)
    print(f"checks: {report.checks}; failures: {len(report.failures)}; largest numeric difference: {report.worst:.3g}")
    for failure in report.failures[:40]:
        print("FAIL", failure)
    print("VERIFIED" if not report.failures else "NOT VERIFIED")
    return 0 if not report.failures else 1


if __name__ == "__main__":
    sys.exit(main())
