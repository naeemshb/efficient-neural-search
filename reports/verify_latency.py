"""Recompute the published latency results from saved development timings on CPU."""

import json
import math
import random
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
SUITES = {
    "milestone1": ("onnx_fp32", "onnx_int8", "torch_cpu_distilled", "teacher_mps"),
    "milestone2": ("torch_cpu_dense", "torch_cpu_uniform", "torch_cpu_adaptive"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def query_orders(cfg):
    """Recover the seeded development sample and each run's order independently."""
    ids = sorted(read(RESULTS / "manifests/split.json")["dev_ids"], key=int)
    seed = cfg["seed"]
    random.Random(seed).shuffle(ids)
    orders = []
    for run in range(cfg["runs"]):
        order = ids[: cfg["queries"]]
        random.Random(f"{seed}:{run}").shuffle(order)
        orders.append(order)
    return orders


def check_times(label, times, *summaries):
    ms = np.asarray(times, dtype=float)
    if not np.isfinite(ms).all() or (ms <= 0).any():
        raise ValueError(f"{label}: expected positive finite times")
    median, p95 = np.percentile(ms, [50, 95])
    actual = {
        "lists": len(ms),
        "p50_ms": median,
        "p95_ms": p95,
        "mean_ms": ms.mean(),
        "lists_per_second": 1000 / ms.mean(),
    }
    for summary in summaries:
        for key, value in actual.items():
            if not math.isclose(summary[key], value, rel_tol=1e-10):
                raise ValueError(f"{label}: saved {key}={summary[key]}, calculated {value}")
    return median, p95


def main():
    frozen = read(RESULTS / "frozen/frozen_config.json")
    cfg = frozen["settings"]["benchmark"]
    orders = query_orders(cfg)
    medians = {}
    workload_hash = None
    total = 0
    print(f"{'Variant':<22} {'Lists':>5} {'p50 ms':>9} {'p95 ms':>9}")
    for suite, variants in SUITES.items():
        root = RESULTS / suite
        saved = read(root / "benchmark_summary.json")
        if saved["suite"] != suite or set(saved["variants"]) != set(variants):
            raise ValueError(f"{suite}: unexpected suite or variants")
        if workload_hash is None:
            workload_hash = saved["workload_hash"]
        if not workload_hash or saved["workload_hash"] != workload_hash:
            raise ValueError(f"{suite}: inconsistent workload fingerprint")
        for variant in variants:
            stats = saved["variants"][variant]
            pooled = []
            for run, (order, summary) in enumerate(zip(orders, stats["per_run"], strict=True)):
                path = root / "benchmark" / f"{variant}_run{run}.json"
                record = read(path)
                identity = (record["variant"], record["run"], record["workload_hash"])
                if identity != (variant, run, workload_hash):
                    raise ValueError(f"{path.name}: run or workload mismatch")
                if [t["query_id"] for t in record["timings"]] != order:
                    raise ValueError(f"{path.name}: query IDs or order differ from protocol")
                times = [t["ms"] for t in record["timings"]]
                check_times(path.name, times, record["summary"], summary)
                pooled.extend(times)
            median, p95 = check_times(variant, pooled, stats["pooled"])
            medians[variant] = median
            total += len(pooled)
            print(f"{variant:<22} {len(pooled):5} {median:9.1f} {p95:9.1f}")

    for baseline, variant in (("onnx_fp32", "onnx_int8"), ("torch_cpu_dense", "torch_cpu_uniform")):
        reduction = 100 * (1 - medians[variant] / medians[baseline])
        print(f"{variant} vs {baseline}: {reduction:.2f}% lower median latency")
    print(f"VERIFIED: {len(medians)} variants, {len(orders)} runs each, {total:,} timed lists")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise SystemExit(f"Verification failed: {exc}") from exc
