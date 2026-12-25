"""Warm single-request reranking benchmark: one query and its 20 retrieved documents.

Each variant runs in a fresh process.  The timed path covers prompt
construction or tokenization from raw text spans, inference, transfer of the
scores to the host and sorting.  Model loading, indexing and retrieval are
excluded.  Peak resident memory is read once at the end of the process and so
includes load, warm-up and inference.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from efficient_search import data, metrics
from efficient_search.ioutil import (
    ARTIFACTS,
    RESULTS,
    atomic_write_json,
    load_config,
    sha256_json,
)
from efficient_search.pilot import Context, build_spans, peak_rss_mib

SUITES = {
    "milestone1": ["onnx_fp32", "onnx_int8", "torch_cpu_distilled", "teacher_mps"],
    "milestone2": ["torch_cpu_dense", "torch_cpu_uniform", "torch_cpu_adaptive"],
}
DESCRIPTIONS = {
    "onnx_fp32": "distilled MiniLM seed 42, ONNX Runtime CPU, FP32",
    "onnx_int8": "distilled MiniLM seed 42, ONNX Runtime CPU, dynamic INT8",
    "torch_cpu_distilled": "distilled MiniLM seed 42, PyTorch CPU, FP32",
    "teacher_mps": "Qwen3-Reranker-0.6B, PyTorch MPS, FP32",
    "torch_cpu_dense": "distilled MiniLM seed 42, dense, PyTorch CPU, FP32",
    "torch_cpu_uniform": "distilled MiniLM seed 42, uniform rank 192, PyTorch CPU, FP32",
    "torch_cpu_adaptive": "distilled MiniLM seed 42, adaptive ranks, PyTorch CPU, FP32",
}


def workload(ctx: Context) -> list[str]:
    """Fifty development queries chosen by seeded id order, independent of any score."""
    bcfg = ctx.cfg["benchmark"]
    return data.pilot_dev_queries(ctx.split["dev_ids"], bcfg["queries"], bcfg["seed"])


def summarize(ms: list[float]) -> dict[str, float]:
    arr = np.asarray(ms, dtype=np.float64)
    return {
        "lists": int(arr.size),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "lists_per_second": float(arr.size / (arr.sum() / 1000.0)),
    }


def worker(variant: str, run: int, out: Path) -> int:
    ctx = Context()
    cfg, bcfg = ctx.cfg, ctx.cfg["benchmark"]
    seed = cfg["training"]["source_seed"]
    queries = workload(ctx)
    lists = [(q, ctx.cands["dev"][q]["doc_ids"]) for q in queries]
    from efficient_search.workflow import load_tokenizers

    ttok, stok = load_tokenizers(ctx)
    spans = build_spans(ctx, lists, ttok, stok)
    raw = {q: [(ctx.ds.queries[q], spans[(q, d)]["text"]) for d in docs] for q, docs in lists}
    workload_hash = sha256_json([[q, docs, [spans[(q, d)]["text_sha"] for d in docs]] for q, docs in lists])
    del ttok
    settings: dict[str, Any] = {"variant": variant, "description": DESCRIPTIONS[variant]}
    sync = None

    if variant.startswith("onnx"):
        from efficient_search.export import make_session, onnx_dir, ort_score

        path = onnx_dir("distilled", seed) / ("model_fp32.onnx" if variant == "onnx_fp32" else "model_int8.onnx")
        session = make_session(path, bcfg["cpu_intra_op_threads"], bcfg["cpu_inter_op_threads"])
        settings.update(
            runtime="onnxruntime", provider=session.get_providers()[0], device="cpu",
            dtype="float32" if variant == "onnx_fp32" else "int8 weights, dynamic activations",
            batch_pairs=bcfg["student_batch_pairs"], padding="longest in batch",
            intra_op_threads=bcfg["cpu_intra_op_threads"], inter_op_threads=bcfg["cpu_inter_op_threads"],
            graph_optimization="ORT default (all)", model_file=path.name,
        )

        def score(pairs):
            return ort_score(session, stok, cfg["student"]["max_length"], pairs, bcfg["student_batch_pairs"])

    elif variant in ("torch_cpu_distilled", "torch_cpu_dense", "torch_cpu_uniform", "torch_cpu_adaptive"):
        import torch
        from transformers import AutoModelForSequenceClassification

        from efficient_search import student as S
        from efficient_search.train import CKPT_DIR, run_name

        torch.set_num_threads(bcfg["cpu_intra_op_threads"])
        torch.set_num_interop_threads(bcfg["cpu_inter_op_threads"])
        if variant in ("torch_cpu_uniform", "torch_cpu_adaptive"):
            from efficient_search import compression as C

            name = f"{variant.rsplit('_', 1)[1]}_budget{cfg['lowrank']['total_rank']}"
            model = C.load_variant(C.LOWRANK_DIR / name)  # factorized structure, strict load
            paths = C.target_paths(  # the dense feed-forward layers must be gone
                model, cfg["lowrank"]["target_pattern"]
            )
            assert not paths, "a dense feed-forward layer is still present"
            settings["weights_file"] = f"lowrank/{name}/model.safetensors"
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                CKPT_DIR / run_name("distilled", seed), dtype=torch.float32
            ).eval()
        settings["total_parameters"] = sum(p.numel() for p in model.parameters())
        settings.update(
            runtime="pytorch", device="cpu", dtype="float32", batch_pairs=bcfg["student_batch_pairs"],
            padding="longest in batch", intra_op_threads=torch.get_num_threads(),
            inter_op_threads=torch.get_num_interop_threads(),
        )

        def score(pairs):
            return S.score_pairs(model, stok, cfg["student"], pairs, "cpu", bcfg["student_batch_pairs"])

    elif variant == "teacher_mps":
        import torch

        from efficient_search import teacher as T
        from efficient_search.pilot import TEACHER_RUNTIME

        teacher = T.Teacher(cfg["teacher"], TEACHER_RUNTIME["device"], TEACHER_RUNTIME["dtype"])
        sync = torch.mps.synchronize
        settings.update(
            runtime="pytorch", device="mps", dtype="float32", batch_pairs=bcfg["teacher_batch_pairs"],
            padding="none (batch of one)",
        )

        def score(pairs):
            return [teacher.score_ids([teacher.encode(q, d)])[0] for q, d in pairs]

    else:
        raise SystemExit(f"unknown variant {variant}")

    for q, docs in lists[: bcfg["warmup_lists"]]:
        metrics.rank_documents(docs, score(raw[q]))
    order = list(range(len(lists)))
    random.Random(f"{bcfg['seed']}:{run}").shuffle(order)  # fixed order per run, same for all variants
    timings = []
    for index in order:
        q, docs = lists[index]
        if sync:
            sync()
        start = time.perf_counter_ns()
        ranked = metrics.rank_documents(docs, score(raw[q]))
        if sync:
            sync()
        timings.append({"query_id": q, "ms": (time.perf_counter_ns() - start) / 1e6})
        assert len(ranked) == 20
    result = {
        **settings,
        "run": run,
        "workload_hash": workload_hash,
        "warmup_lists": bcfg["warmup_lists"],
        "timings": timings,
        "summary": summarize([t["ms"] for t in timings]),
        "peak_rss_mib": peak_rss_mib(),
        "peak_rss_scope": "fresh process: load, warm-up and inference (ru_maxrss, bytes on macOS)",
    }
    if variant == "teacher_mps":
        import torch

        result["mps_driver_allocated_mib"] = torch.mps.driver_allocated_memory() / 2**20
    atomic_write_json(out, result)
    return 0


def _sh(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def run_suite(suite: str, dry_run: bool) -> int:
    cfg = load_config()
    bcfg = cfg["benchmark"]
    variants = SUITES[suite]
    per_run = bcfg["warmup_lists"] + bcfg["queries"]
    print(
        f"suite {suite}: {len(variants)} variants x {bcfg['runs']} fresh-process runs x "
        f"{per_run} lists; estimate about {bcfg['runs'] * (per_run * 3.0 + 3 * per_run * 0.15 + 60) / 60:.0f} minutes"
    )
    if dry_run:
        return 0
    out_dir = RESULTS / suite / "benchmark"
    environment = {
        "power": _sh("pmset", "-g", "batt").splitlines()[0],
        "low_power_mode": _sh("sh", "-c", "pmset -g | grep -i lowpowermode"),
        "load_average_before": _sh("sysctl", "-n", "vm.loadavg"),
        "top_cpu_processes_before": _sh("sh", "-c", "ps -Aceo pcpu,comm -r | head -6"),
    }
    for run in range(bcfg["runs"]):
        rotated = variants[run % len(variants) :] + variants[: run % len(variants)]
        for variant in rotated:
            out = out_dir / f"{variant}_run{run}.json"
            start = time.perf_counter()
            code = subprocess.run(
                [sys.executable, "-m", "efficient_search", "benchmark", "--worker",
                 "--variant", variant, "--run", str(run), "--out", str(out)]
            ).returncode
            print(f"{variant} run {run}: code {code}, {time.perf_counter() - start:.1f}s", flush=True)
            if code:
                return code
    summary: dict[str, Any] = {"suite": suite, "environment": environment, "variants": {}}
    hashes = set()
    for variant in variants:
        runs = [json.loads((out_dir / f"{variant}_run{r}.json").read_text()) for r in range(bcfg["runs"])]
        hashes.update(r["workload_hash"] for r in runs)
        pooled = [t["ms"] for r in runs for t in r["timings"]]
        summary["variants"][variant] = {
            "settings": {k: v for k, v in runs[0].items()
                         if k not in ("timings", "summary", "run", "peak_rss_mib", "workload_hash")},
            "per_run": [r["summary"] for r in runs],
            "pooled": summarize(pooled),
            "peak_rss_mib_per_run": [r["peak_rss_mib"] for r in runs],
            "peak_rss_mib_max": max(r["peak_rss_mib"] for r in runs),
        }
    if len(hashes) != 1:
        raise RuntimeError("variants were timed on different workloads")
    summary["workload_hash"] = hashes.pop()
    summary["note"] = "repeated requests describe local performance; they are not independent quality observations"
    atomic_write_json(RESULTS / suite / "benchmark_summary.json", summary)
    for variant, v in summary["variants"].items():
        print(variant, v["pooled"], "peak RSS MiB", round(v["peak_rss_mib_max"]))
    return 0


def model_bytes() -> dict[str, Any]:
    """Stored inference weights and, separately, tokenizer and packaging files."""
    from efficient_search.export import onnx_dir
    from efficient_search.train import CKPT_DIR, run_name

    seed = load_config()["training"]["source_seed"]
    ckpt, odir = CKPT_DIR / run_name("distilled", seed), onnx_dir("distilled", seed)
    packaging = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"]
    return {
        "pytorch_safetensors_bytes": (ckpt / "model.safetensors").stat().st_size,
        "onnx_fp32_bytes": (odir / "model_fp32.onnx").stat().st_size,
        "onnx_int8_bytes": (odir / "model_int8.onnx").stat().st_size,
        "onnx_sidecar_files": [p.name for p in odir.glob("*.data")],
        "tokenizer_and_config_bytes": sum((ckpt / n).stat().st_size for n in packaging if (ckpt / n).exists()),
        "artifacts_root": str(ARTIFACTS.name),
    }
