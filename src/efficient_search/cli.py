"""Command line entry point: ``python -m efficient_search <command>``."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import urllib.request

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # weights are pinned and already local
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from efficient_search import data, retrieve
from efficient_search.ioutil import (
    ARTIFACTS,
    RESULTS,
    atomic_write_json,
    atomic_write_jsonl,
    load_config,
    sha256_file,
)

PENDING: list[str] = []
SCIFACT_LICENSE = (
    "Sources disagree. The SciFact repository LICENSE.md lists CC BY 4.0 for claims and evidence "
    "annotations and ODC-By 1.0 for the corpus abstracts (from S2ORC). The allenai/scifact dataset "
    "card and the BEIR paper (Appendix E) list CC BY-NC 2.0. The Hugging Face BeIR/scifact mirror is "
    "labelled CC BY-SA 4.0. No raw data, bulk scores or model weights are redistributed; the project "
    "treats the data as attribution-required and non-commercial. Checked 2026-12-24."
)


def _sh(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def preflight(_: argparse.Namespace) -> int:
    import numpy
    import onnx
    import onnxruntime
    import scipy
    import torch
    import transformers

    info = {
        "machine": platform.machine(),
        "translated_by_rosetta": _sh("sysctl", "-n", "sysctl.proc_translated") == "1",
        "cpu": _sh("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory_gib": int(_sh("sysctl", "-n", "hw.memsize") or 0) / 2**30,
        "macos": _sh("sw_vers", "-productVersion"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "onnx": onnx.__version__,
        "onnx_default_opset": onnx.defs.onnx_opset_version(),
        "onnxruntime": onnxruntime.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "onnxruntime_providers": onnxruntime.get_available_providers(),
        "power_source": _sh("pmset", "-g", "batt").splitlines()[0] if _sh("pmset", "-g", "batt") else "",
    }
    if info["mps_available"]:
        x = torch.randn(8, 16, device="mps", requires_grad=True)
        torch.nn.Linear(16, 1).to("mps")(x).sum().backward()
        info["mps_forward_backward_ok"] = bool(torch.isfinite(x.grad).all())
    if info["machine"] != "arm64" or info["translated_by_rosetta"]:
        print("WARNING: not running natively on arm64")
    atomic_write_json(RESULTS / "manifests" / "environment.json", info)
    for key, value in info.items():
        print(f"{key}: {value}")
    return 0


def prepare(args: argparse.Namespace) -> int:
    cfg = load_config()
    dcfg = cfg["dataset"]
    if not data.ARCHIVE.exists():
        if not args.download:
            print(f"archive missing; rerun with --download to fetch {dcfg['url']} (about 3 MB)")
            return 2
        data.ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        tmp = data.ARCHIVE.with_suffix(".part")
        urllib.request.urlretrieve(dcfg["url"], tmp)
        os.replace(tmp, data.ARCHIVE)
    archive_sha = data.verify_archive(dcfg["sha256"])
    data.extract_archive()
    ds = data.load_dataset()
    counts = data.check_inventory(ds, dcfg)
    files = {
        str(p.relative_to(data.SCIFACT_DIR)): sha256_file(p)
        for p in sorted(data.SCIFACT_DIR.rglob("*"))
        if p.is_file()
    }
    split = data.make_split(ds, cfg["split"]["seed"], cfg["split"]["dev_fraction"])
    test_qrels = data.load_test_qrels("integrity")
    test_docs = set().union(*test_qrels.values())
    overlap = {
        s: sum(bool(ds.train_qrels[q] & test_docs) for q in split[f"{s}_ids"]) for s in ("fit", "dev")
    }
    atomic_write_json(
        RESULTS / "manifests" / "dataset.json",
        {
            "name": dcfg["name"],
            "source": dcfg["url"],
            "license": SCIFACT_LICENSE,
            "archive_sha256": archive_sha,
            "file_sha256": files,
            "counts": counts,
            "document_text": "title + newline + abstract",
            "queries_sharing_a_positive_document_with_a_test_query": overlap,
            "note": "queries.jsonl metadata (evidence annotations) is never read",
        },
    )
    atomic_write_json(RESULTS / "manifests" / "split.json", split)

    index = retrieve.BM25Index(ds.docs, cfg["bm25"]["k1"], cfg["bm25"]["b"])
    manifest = {"bm25": cfg["bm25"], "tokenizer": "lowercase \\w+ Unicode word tokens, no stemming",
                "tie_break": "ascending document id (string order)", "splits": {}}
    for name, ids in (("fit", split["fit_ids"]), ("dev", split["dev_ids"]), ("test", ds.test_query_ids)):
        rows = retrieve.build_candidates(index, ds.queries, ids, cfg["bm25"]["top_k"])
        atomic_write_jsonl(ARTIFACTS / "candidates" / f"bm25_top20_{name}.jsonl", rows)
        entry = {"queries": len(rows), "fingerprint": retrieve.candidates_fingerprint(rows)}
        if name != "test":  # test recall needs the sealed judgments; reported only at final evaluation
            entry["recall@20"] = retrieve.recall_at_k(rows, ds.train_qrels)
        manifest["splits"][name] = entry
    atomic_write_json(RESULTS / "manifests" / "candidates.json", manifest)

    print("inventory:", counts)
    print("split:", {k: v for k, v in split.items() if not k.endswith("_ids")})
    print("positive-document overlap with test:", overlap)
    for name, entry in manifest["splits"].items():
        print(name, entry)
    return 0


def pilot(args: argparse.Namespace) -> int:
    from efficient_search import pilot as pilot_module

    return pilot_module.run(args.stage, args.queries, args.dry_run)


def score_teacher(args: argparse.Namespace) -> int:
    from efficient_search import workflow

    if args.split == "test":
        from efficient_search import final

        try:
            return final.score_teacher_test(args.confirm_single_test_run, args.dry_run)
        except final.FrozenGateError as error:
            print(f"refused: {error}")
            return 2

    return workflow.score_teacher(args.split, args.limit, args.dry_run)


def train(args: argparse.Namespace) -> int:
    from efficient_search import train as train_module

    return train_module.train(args.arm, args.seed, args.limit, args.dry_run)


def export(args: argparse.Namespace) -> int:
    from efficient_search import export as export_module

    return export_module.export(args.variant, export_module.source_seed())


def quantize(args: argparse.Namespace) -> int:
    from efficient_search import export as export_module

    return export_module.quantize("distilled", export_module.source_seed())


def benchmark(args: argparse.Namespace) -> int:
    from pathlib import Path

    from efficient_search import benchmark as bench

    if args.worker:
        return bench.worker(args.variant, args.run, Path(args.out))
    return bench.run_suite(args.suite, args.dry_run)


def evaluate(args: argparse.Namespace) -> int:
    if args.frozen:
        from efficient_search import final

        try:
            return final.run(args.split, args.confirm_single_test_run)
        except final.FrozenGateError as error:
            print(f"refused: {error}")
            return 2
    if args.milestone == 2 and args.split == "dev":
        from efficient_search import m2

        return m2.evaluate_dev()
    if args.split == "test":
        print("test evaluation runs only through the frozen final evaluator (`evaluate --split test --frozen`)")
        return 2
    from efficient_search import m1report

    return m1report.evaluate_dev()


def report(args: argparse.Namespace) -> int:
    if args.milestone == 2:
        from efficient_search import m2report

        return m2report.report()
    from efficient_search import m1report

    return m1report.report()


def compress(args: argparse.Namespace) -> int:
    from efficient_search import m2

    return m2.compress(args.budget, args.ranks.split(","))


def freeze(args: argparse.Namespace) -> int:
    from efficient_search import freeze as freeze_module

    return freeze_module.freeze(check_only=args.verify)


def pending(args: argparse.Namespace) -> int:
    print(f"`{args.command}` is not implemented yet; it follows the pilot decision.")
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="efficient_search")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight", help="record machine and software details").set_defaults(fn=preflight)
    p = sub.add_parser("prepare", help="verify data, build the split and BM25 candidates")
    p.add_argument("--download", action="store_true", help="fetch the pinned archive if missing")
    p.set_defaults(fn=prepare)
    p = sub.add_parser("pilot", help="50-query feasibility pilot on development data")
    p.add_argument("--queries", type=int, default=50)
    p.add_argument("--stage", choices=["teacher", "student", "smoke", "report"])
    p.add_argument("--dry-run", action="store_true", help="print the workload without loading models")
    p.set_defaults(fn=pilot)
    p = sub.add_parser("score-teacher", help="cache teacher scores for the fit or dev lists")
    p.add_argument("--split", choices=["fit", "dev", "test"], required=True)
    p.add_argument("--confirm-single-test-run", action="store_true", help="test split only, after approval")
    p.add_argument("--resume", action="store_true", help="default behaviour; cached pairs are skipped")
    p.add_argument("--limit", type=int, help="only the first N lists")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=score_teacher)
    p = sub.add_parser("train", help="fine-tune one student arm for one seed")
    p.add_argument("--arm", choices=["supervised", "distilled"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, help="smoke run on the first N fit and dev lists")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=train)
    p = sub.add_parser("export", help="export the selected checkpoint to ONNX and check parity")
    p.add_argument("--variant", choices=["distilled"], default="distilled")
    p.set_defaults(fn=export)
    p = sub.add_parser("quantize", help="dynamic INT8 quantization of the exported graph")
    p.add_argument("--precision", choices=["int8"], default="int8")
    p.set_defaults(fn=quantize)
    p = sub.add_parser("benchmark", help="fresh-process latency and memory benchmark")
    p.add_argument("--suite", choices=["milestone1", "milestone2"], default="milestone1")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--worker", action="store_true", help="internal: one variant in this process")
    p.add_argument("--variant")
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--out")
    p.set_defaults(fn=benchmark)
    p = sub.add_parser("evaluate", help="score every variant on a split")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--frozen", action="store_true", help="final evaluator; on dev this is the dry run")
    p.add_argument("--confirm-single-test-run", action="store_true", help="test split only, after approval")
    p.add_argument("--milestone", type=int, choices=[1, 2], default=1)
    p.set_defaults(fn=evaluate)
    p = sub.add_parser("report", help="regenerate the milestone report from saved outputs")
    p.add_argument("--milestone", type=int, choices=[1, 2], default=1)
    p.set_defaults(fn=report)
    p = sub.add_parser("compress", help="build and verify low-rank students at one rank budget")
    p.add_argument("--ranks", default="uniform,adaptive")
    p.add_argument("--budget", type=int, default=768)
    p.set_defaults(fn=compress)
    p = sub.add_parser("freeze", help="write the frozen configuration, or check it against local files")
    p.add_argument("--verify", action="store_true")
    p.set_defaults(fn=freeze)
    for name in PENDING:
        sub.add_parser(name, help="pending").set_defaults(fn=pending)
    args, _ = parser.parse_known_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
