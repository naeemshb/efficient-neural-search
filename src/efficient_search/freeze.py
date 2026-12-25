"""Frozen configuration and reproducibility manifest for the final test evaluation.

``freeze`` records what the final evaluator will run and a fingerprint of every
input it depends on.  ``verify`` recomputes those fingerprints from the local
files and reports any difference.  Nothing here loads a model or reads test
judgments; the test split is only tokenized to fix the exact text of its pairs.
"""

from __future__ import annotations

import datetime
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

from efficient_search.ioutil import (
    ARTIFACTS,
    RESULTS,
    ROOT,
    atomic_write_json,
    load_config,
    read_jsonl,
    sha256_file,
    sha256_json,
)

CODE_PATHS = ("src", "configs", "scripts", "pyproject.toml", "uv.lock")
PACKAGES = ("torch", "transformers", "tokenizers", "safetensors", "huggingface-hub", "numpy", "scipy",
            "rank-bm25", "onnx", "onnxruntime", "onnxscript")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.txt", "vocab.json", "merges.txt",
                   "special_tokens_map.json", "chat_template.jinja")
PROBE = ("Vitamin D deficiency is unrelated to birth weight.",
         "A probe title\nA probe abstract with 3 numbers, (brackets) and hyphen-ated words.")
PROPOSED_PATH = RESULTS / "frozen" / "proposed_frozen_config.json"
FROZEN_PATH = RESULTS / "frozen" / "frozen_config.json"
DRY_RUN_DIR = RESULTS / "final" / "dry_run_dev"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def code_state() -> dict[str, Any]:
    return {
        "head": _git("rev-parse", "HEAD"),
        "last_commit_touching_code": _git("log", "-1", "--format=%H", "--", *CODE_PATHS),
        "git_objects": {p: _git("rev-parse", f"HEAD:{p}") for p in CODE_PATHS},
        "uncommitted_changes_in_code": _git("status", "--porcelain", "--", *CODE_PATHS).splitlines(),
    }


def _hub_files(model: str, revision: str, names) -> dict[str, str]:
    """Hashes of the named files of a pinned model revision that are present in the local cache."""
    from huggingface_hub import try_to_load_from_cache

    out = {}
    for name in names:
        cached = try_to_load_from_cache(model, name, revision=revision)
        if isinstance(cached, str):
            out[f"hf://{model}@{revision}/{name}"] = sha256_file(Path(cached))
    return out


def _factor_shapes(path: Path, targets: list[str]) -> dict[str, list[int]]:
    from safetensors import safe_open

    with safe_open(str(path), "np") as fh:
        return {k: list(fh.get_slice(k).get_shape()) for k in sorted(fh.keys())
                if any(k.startswith(t + ".") for t in targets)}


def _json_tree(directory: Path) -> dict[str, str]:
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(directory.rglob("*.json"))}


def fingerprints() -> dict[str, Any]:
    """Everything the final evaluation depends on, recomputed from local files."""
    from efficient_search import compression as C
    from efficient_search import data, final, retrieve
    from efficient_search.export import onnx_dir
    from efficient_search.pilot import TEACHER_RUNTIME, Context, _teacher_cache, build_spans
    from efficient_search.train import CKPT_DIR
    from efficient_search.workflow import load_tokenizers

    ctx = Context()
    cfg = ctx.cfg
    tcfg, scfg, lcfg = cfg["teacher"], cfg["student"], cfg["lowrank"]
    if tuple(cfg["training"]["seeds"]) != final.SEEDS or cfg["training"]["source_seed"] != final.SOURCE_SEED \
            or lcfg["total_rank"] != final.BUDGET or lcfg["source"] != final.DENSE:
        raise RuntimeError("final evaluator constants differ from the protocol file")
    ttok, stok = load_tokenizers(ctx)

    # Dataset, split and candidates, recomputed rather than copied from manifests.
    split = data.make_split(ctx.ds, cfg["split"]["seed"], cfg["split"]["dev_fraction"])
    cand_files = {s: ARTIFACTS / "candidates" / f"bm25_top20_{s}.jsonl" for s in ("fit", "dev", "test")}
    dataset = {
        "archive_sha256": sha256_file(data.ARCHIVE),
        "extracted_files_sha256": {
            str(p.relative_to(data.SCIFACT_DIR)): sha256_file(p)
            for p in sorted(data.SCIFACT_DIR.rglob("*")) if p.is_file()
        },
        "split_fingerprint": split["fingerprint"],
        "fit_queries": len(split["fit_ids"]),
        "dev_queries": len(split["dev_ids"]),
        "test_queries": len(ctx.ds.test_query_ids),
        "candidate_fingerprints": {s: retrieve.candidates_fingerprint(read_jsonl(p)) for s, p in cand_files.items()},
        "candidate_files_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in cand_files.values()},
    }

    # Exact model inputs for both evaluation splits (tokenization only).
    inputs = {}
    for name in ("dev", "test"):
        pair_lists, _ = final.split_inputs(ctx, name)
        spans = build_spans(ctx, pair_lists, ttok, stok)
        inputs[name] = {
            "queries": len(pair_lists),
            "candidates_per_query": sorted({len(d) for _, d in pair_lists}),
            "pairs": len(spans),
            "query_ids_sha256": sha256_json([q for q, _ in pair_lists]),
            "candidates_fingerprint": final.lists_fingerprint(pair_lists),
            "text_span_fingerprint": final.spans_fingerprint(pair_lists, spans),
            "truncated_pairs": sum(v["truncated"] for v in spans.values()),
            "max_teacher_tokens": max(v["teacher_tokens"] for v in spans.values()),
            "max_student_tokens": max(v["student_tokens"] for v in spans.values()),
            "variants_sharing_these_inputs": list(final.VARIANTS),
        }

    tokenizers = {
        "student_files_sha256": _hub_files(scfg["model"], scfg["revision"], TOKENIZER_FILES),
        "teacher_files_sha256": _hub_files(tcfg["model"], tcfg["revision"], TOKENIZER_FILES),
        "student_probe_encoding_sha256": sha256_json(stok(*PROBE, truncation=False)["input_ids"]),
        "teacher_probe_encoding_sha256": sha256_json(list(ttok.encode(*PROBE))),
        "token_ceiling": {"teacher": tcfg["max_length"], "student": scfg["max_length"]},
    }

    odir = onnx_dir("distilled", final.SOURCE_SEED)
    weight_files = {
        **{f"{arm}_seed{seed}": CKPT_DIR / f"{arm}_seed{seed}" / "model.safetensors"
           for arm in ("supervised", "distilled") for seed in final.SEEDS},
        "onnx_fp32": odir / "model_fp32.onnx",
        "onnx_int8": odir / "model_int8.onnx",
        final.UNIFORM: C.LOWRANK_DIR / final.UNIFORM / "model.safetensors",
        final.ADAPTIVE: C.LOWRANK_DIR / final.ADAPTIVE / "model.safetensors",
    }
    checkpoints = {
        "weights_sha256": {
            "qwen_teacher": next(iter(_hub_files(tcfg["model"], tcfg["revision"], ["model.safetensors"]).values())),
            "minilm_pretrained": next(iter(_hub_files(scfg["model"], scfg["revision"], ["model.safetensors"]).values())),
            **{name: sha256_file(path) for name, path in weight_files.items()},
        },
        "weight_files": {name: str(path.relative_to(ROOT)) for name, path in weight_files.items()},
        "model_config_sha256": {
            **_hub_files(tcfg["model"], tcfg["revision"], ["config.json"]),
            **_hub_files(scfg["model"], scfg["revision"], ["config.json"]),
            **{str(p.parent.relative_to(ROOT) / "config.json"): sha256_file(p.parent / "config.json")
               for n, p in weight_files.items() if not n.startswith("onnx")},
        },
        "selected_epochs": {
            name: json.loads((RESULTS / "milestone1" / f"train_{name}.json").read_text())["selected_epoch"]
            for name in weight_files if "_seed" in name
        },
        "source_checkpoint": final.DENSE,
    }

    comp_path = RESULTS / "milestone2" / f"compression_budget{final.BUDGET}.json"
    comp = json.loads(comp_path.read_text())
    targets = comp["target_paths"]
    factorization: dict[str, Any] = {
        "source_checkpoint": lcfg["source"],
        "source_weights_sha256": checkpoints["weights_sha256"][final.DENSE],
        "source_matches_compression_record": comp["source_weights_sha256"] == checkpoints["weights_sha256"][final.DENSE],
        "target_paths": targets,
        "total_rank": final.BUDGET,
        "svd": {k: lcfg[k] for k in ("svd_q", "svd_niter", "svd_seed_base")},
        "variants": {},
    }
    for kind, name in (("uniform", final.UNIFORM), ("adaptive", final.ADAPTIVE)):
        vdir = C.LOWRANK_DIR / name
        manifest = json.loads((vdir / "rank_manifest.json").read_text())
        ranks = {m["path"]: m["rank"] for m in manifest["matrices"]}
        shapes = _factor_shapes(vdir / "model.safetensors", targets)
        factorization["variants"][kind] = {
            "ranks": ranks,
            "total_rank": sum(ranks.values()),
            "ranks_match_compression_record": ranks == comp["variants"][kind]["ranks"],
            "factor_tensor_shapes": shapes,
            "factor_weights": sum(s[0] * s[1] for k, s in shapes.items() if k.endswith(".weight")),
            "rank_manifest_sha256": sha256_file(vdir / "rank_manifest.json"),
            "manifest_weights_hash_matches_file": manifest["weights_sha256"] == checkpoints["weights_sha256"][name],
            "structure_fingerprint": sha256_json([ranks, shapes]),
        }

    _, teacher_fp = _teacher_cache(ctx)
    return {
        "code": {k: v for k, v in code_state().items() if k == "git_objects"},
        "protocol_file_sha256": sha256_file(ROOT / "configs" / "protocol.toml"),
        "dependencies": {
            "uv_lock_sha256": sha256_file(ROOT / "uv.lock"),
            "python": platform.python_version(),
            "machine": platform.machine(),
            "packages": {p: metadata.version(p) for p in PACKAGES},
        },
        "dataset": dataset,
        "tokenizers": tokenizers,
        "inputs": inputs,
        "teacher_protocol": {"fingerprint": teacher_fp, "runtime": TEACHER_RUNTIME},
        "checkpoints": checkpoints,
        "factorization": factorization,
        "saved_results_sha256": {
            **_json_tree(RESULTS / "manifests"),
            **_json_tree(RESULTS / "pilot"),
            **_json_tree(RESULTS / "milestone1"),
            **_json_tree(RESULTS / "milestone2"),
            **_json_tree(DRY_RUN_DIR),
        },
    }


def deep_diff(expected: Any, actual: Any, path: str = "") -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = []
        for key in sorted(set(expected) | set(actual)):
            where = f"{path}/{key}"
            if key not in expected:
                out.append(f"{where}: not in the frozen configuration")
            elif key not in actual:
                out.append(f"{where}: missing locally")
            else:
                out.extend(deep_diff(expected[key], actual[key], where))
        return out
    return [] if expected == actual else [f"{path}: frozen {expected!r} != local {actual!r}"]


def untouched_test_state() -> dict[str, Any]:
    """Evidence that the test split is untouched: no cached teacher score and no result file."""
    from efficient_search.pilot import Context, _teacher_cache

    ctx = Context()
    cache, _ = _teacher_cache(ctx)
    test_ids = set(ctx.ds.test_query_ids)
    return {
        "teacher_cache_rows": len(cache.scores),
        "test_pairs_in_teacher_cache": sum(q in test_ids for q, _, _ in cache.scores),
        "test_result_files": sorted(str(p.relative_to(ROOT)) for p in (RESULTS / "final" / "test").glob("*"))
        if (RESULTS / "final" / "test").exists() else [],
        "test_score_files": sorted(str(p.relative_to(ROOT)) for p in (ARTIFACTS / "final" / "test").glob("*"))
        if (ARTIFACTS / "final" / "test").exists() else [],
    }


def verify(frozen: dict[str, Any] | None = None) -> list[str]:
    """Differences between the frozen fingerprints and the local files.  Empty means verified."""
    frozen = frozen or json.loads(FROZEN_PATH.read_text())
    problems = deep_diff(frozen["fingerprints"], fingerprints())
    state = code_state()
    problems += [f"uncommitted change in code: {line}" for line in state["uncommitted_changes_in_code"]]
    return problems


def _cross_check_proposal(proposed: dict[str, Any], fp: dict[str, Any]) -> list[str]:
    """The reviewed proposal and the recomputed fingerprints must describe the same objects."""
    problems = []
    checks = {
        "protocol file": (proposed["protocol_file_sha256"], fp["protocol_file_sha256"]),
        "dataset archive": (proposed["dataset_archive_sha256"], fp["dataset"]["archive_sha256"]),
        "split": (proposed["split_fingerprint"], fp["dataset"]["split_fingerprint"]),
        "candidates": (proposed["candidate_fingerprints"], fp["dataset"]["candidate_fingerprints"]),
        "teacher protocol": (proposed["teacher"]["protocol_fingerprint"], fp["teacher_protocol"]["fingerprint"]),
        "selected epochs": (proposed["selected_epochs"], fp["checkpoints"]["selected_epochs"]),
        "ranks": (proposed["lowrank"]["ranks"],
                  {k: v["ranks"] for k, v in fp["factorization"]["variants"].items()}),
    }
    for name, sha in proposed["weights_sha256"].items():
        checks[f"weights {name}"] = (sha, fp["checkpoints"]["weights_sha256"][name])
    for name, (a, b) in checks.items():
        if a != b:
            problems.append(f"{name}: reviewed proposal and local state differ")
    return problems


def freeze(check_only: bool = False) -> int:
    from efficient_search import final

    if check_only:
        problems = verify()
        state = untouched_test_state()
        print(json.dumps(state, indent=2))
        print("VERIFIED: every frozen fingerprint matches the local files" if not problems
              else "MISMATCH:\n" + "\n".join(problems))
        return 0 if not problems else 1

    state = code_state()
    if state["uncommitted_changes_in_code"]:
        raise SystemExit("commit the code before freezing: " + ", ".join(state["uncommitted_changes_in_code"]))
    dry = json.loads((DRY_RUN_DIR / "summary.json").read_text())
    check = json.loads((DRY_RUN_DIR / "reproduction_check.json").read_text())
    if not check["passed"]:
        raise SystemExit("the development dry run did not reproduce the saved results")
    if dry["code"]["git_objects"] != state["git_objects"] or dry["code"]["uncommitted_changes_in_code"]:
        raise SystemExit("the dry run was produced by different code; run it again at this commit")
    untouched = untouched_test_state()
    if untouched["test_pairs_in_teacher_cache"] or untouched["test_result_files"] or untouched["test_score_files"]:
        raise SystemExit(f"the test split has already been touched: {untouched}")

    fp = fingerprints()
    proposed = json.loads(PROPOSED_PATH.read_text())
    problems = _cross_check_proposal(proposed, fp)
    for kind, v in fp["factorization"]["variants"].items():
        if not (v["ranks_match_compression_record"] and v["manifest_weights_hash_matches_file"]
                and v["total_rank"] == final.BUDGET):
            problems.append(f"factorization record for {kind} is inconsistent")
    if not fp["factorization"]["source_matches_compression_record"]:
        problems.append("low-rank source checkpoint differs from the compression record")
    if fp["inputs"]["dev"]["text_span_fingerprint"] != dry["inputs"]["text_span_fingerprint"]:
        problems.append("dry-run inputs differ from the recomputed development inputs")
    if fp["inputs"]["test"]["queries"] != 300 or fp["inputs"]["test"]["candidates_per_query"] != [20]:
        problems.append("test inputs are not 300 queries with 20 candidates each")
    if problems:
        raise SystemExit("cannot freeze:\n" + "\n".join(problems))

    cfg = load_config()
    carried = ("bm25", "teacher", "student", "training", "lowrank", "inference", "benchmark")
    frozen = {
        "status": "FROZEN - no official test pair has been scored and no test evaluation has been run",
        "frozen_on": datetime.date.today().isoformat(),
        "code_commit": state["last_commit_touching_code"],
        "head_at_freeze": state["head"],
        "approved_proposal_sha256": sha256_file(PROPOSED_PATH),
        "settings": {k: proposed[k] for k in carried},
        "evaluation": {
            **cfg["evaluation"],
            "split": "official test, 300 queries, original BM25 top 20 lists, all queries kept",
            "primary_metric": proposed["evaluation"]["primary_metric"],
            "secondary_metrics": proposed["evaluation"]["secondary_metrics"],
            "variants": final.VARIANTS,
            "planned_comparisons": [c[0] for c in final.COMPARISONS if c[3]],
            "planned_comparisons_as_reviewed": proposed["evaluation"]["planned_comparisons"],
            "sensitivity_analyses": proposed["evaluation"]["sensitivity_analyses"],
            "not_included": proposed["evaluation"]["not_included"],
        },
        "rules": [
            "each of the 13 variants is scored once on the same 300 test queries and the same 20 candidates per query",
            "test judgments are read only by the final evaluator, after all scores are written",
            "nothing is selected, tuned or retrained on test outcomes",
            "the evaluator refuses to run if any fingerprint below differs from the local files",
        ],
        "development_dry_run": {
            "passed": check["passed"],
            "values_compared_with_saved_results": check["values_compared"],
            "max_abs_diff": check["max_abs_diff"],
            "max_abs_raw_score_diff": check["max_abs_raw_score_diff"],
        },
        "test_split_state_at_freeze": untouched,
        "fingerprints": fp,
    }
    atomic_write_json(FROZEN_PATH, frozen)
    print(f"frozen configuration written; code commit {frozen['code_commit'][:7]}")
    return 0
