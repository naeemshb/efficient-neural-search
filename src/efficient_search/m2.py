"""Milestone 2 workflow: build, verify and evaluate uniform and adaptive low-rank students.

Development data only.  Both variants are built from fresh copies of the same
dense seed-42 distilled checkpoint and from the same decompositions.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from efficient_search import compression as C
from efficient_search import data, metrics
from efficient_search.ioutil import ARTIFACTS, RESULTS, atomic_write_json, load_config, sha256_file
from efficient_search.pilot import Context, build_spans
from efficient_search.train import CKPT_DIR
from efficient_search.workflow import load_tokenizers, split_lists

M2_DIR = RESULTS / "milestone2"


def variant_name(kind: str, budget: int) -> str:
    return f"{kind}_budget{budget}"


def _load_dense(cfg):
    import torch
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        CKPT_DIR / cfg["lowrank"]["source"], dtype=torch.float32
    ).eval()


def compress(budget: int, kinds: list[str]) -> int:
    import torch

    cfg = load_config()
    lcfg = cfg["lowrank"]
    primary = budget == lcfg["total_rank"]
    if not primary and budget not in lcfg["optional_sensitivity_budgets"]:
        raise SystemExit(f"budget {budget} is not in the protocol")
    torch.set_num_threads(cfg["benchmark"]["cpu_intra_op_threads"])
    source_dir = CKPT_DIR / lcfg["source"]
    dense = _load_dense(cfg)
    paths = C.target_paths(dense, lcfg["target_pattern"])
    shapes = [tuple(C.get_module(dense, p).weight.shape) for p in paths]
    expected = [(1536, 384), (384, 1536), (1536, 384), (384, 1536)]
    if shapes != expected or any("attention" in p for p in paths):
        raise SystemExit(f"live model does not match the expected feed-forward layout: {paths} {shapes}")
    dense_targeted = sum(o * i for o, i in shapes)
    total_dense = sum(p.numel() for p in dense.parameters())

    # One shared decomposition per matrix, reused by every allocation.
    decs = [
        C.decompose(C.get_module(dense, p).weight, lcfg["svd_q"], lcfg["svd_niter"], lcfg["svd_seed_base"] + i)
        for i, p in enumerate(paths)
    ]
    spectra, fro2 = [d["S"] for d in decs], [d["fro2"] for d in decs]

    # Numerical reference: exact reduced SVD on one predefined matrix at the uniform rank.
    k, r_check = lcfg["exact_check_matrix_index"], lcfg["uniform_rank"]
    w_check = C.get_module(dense, paths[k]).weight.detach().float()
    u, s, vh = torch.linalg.svd(w_check, full_matrices=False)
    exact_err = C.relative_error(w_check, (u[:, :r_check] * s[:r_check]) @ vh[:r_check])
    rand_err = C.relative_error(w_check, C.truncated_weight(decs[k], r_check))
    exact_check = {
        "matrix": paths[k],
        "rank": r_check,
        "relative_frobenius_error_exact_svd": exact_err,
        "relative_frobenius_error_randomized_svd": rand_err,
        "excess_of_randomized_over_exact": rand_err - exact_err,
        "max_relative_singular_value_error_top_rank": float(
            torch.max(torch.abs(decs[k]["S"][:r_check] - s[:r_check]) / s[:r_check])
        ),
    }

    uniform_rank = budget // len(paths)
    allocations: dict[str, Any] = {}
    if "uniform" in kinds:
        allocations["uniform"] = (C.allocate_uniform(len(paths), budget), None)
    if "adaptive" in kinds:
        allocations["adaptive"] = C.allocate_adaptive(
            spectra, fro2, paths, budget, lcfg["adaptive_min_rank"], lcfg["adaptive_max_rank"],
            lcfg["adaptive_step"],
        )
    counts = {kind: C.factor_parameter_count(shapes, ranks) for kind, (ranks, _) in allocations.items()}
    if len(set(counts.values())) != 1:
        raise SystemExit(f"unequal factor budgets: {counts}")

    torch.manual_seed(0)
    probe = {p: torch.randn(5, 7, s[1]) for p, s in zip(paths, shapes)}
    report: dict[str, Any] = {
        "budget_total_rank": budget,
        "primary": primary,
        "source_checkpoint": lcfg["source"],
        "source_weights_sha256": sha256_file(source_dir / "model.safetensors"),
        "target_paths": paths,
        "target_shapes": [list(s) for s in shapes],
        "excluded": "embeddings, attention (including attention.output.dense), layer normalization, biases, pooler, classifier",
        "svd": {"method": "torch.svd_lowrank", "q": lcfg["svd_q"], "niter": lcfg["svd_niter"],
                "seeds": [lcfg["svd_seed_base"] + i for i in range(len(paths))], "centering": "none",
                "device": "cpu", "dtype": "float32", "seconds": [d["seconds"] for d in decs]},
        "exact_svd_check": exact_check,
        "singular_values": {p: [float(x) for x in d["S"]] for p, d in zip(paths, decs)},
        "squared_frobenius_norm": dict(zip(paths, fro2)),
        "dense_targeted_weights": dense_targeted,
        "dense_total_parameters": total_dense,
        "cost_per_rank_per_matrix": [o + i for o, i in shapes],
        "uniform_rank": uniform_rank,
        "variants": {},
    }
    for kind, (ranks, trace) in allocations.items():
        model = C.apply_ranks(_load_dense(cfg), paths, decs, ranks)  # fresh copy of the dense checkpoint
        matrices, functional = [], []
        for p, shape, dec, rank in zip(paths, shapes, decs, ranks):
            original = C.get_module(dense, p)
            w_r = C.truncated_weight(dec, rank)
            with torch.no_grad():
                explicit = probe[p] @ w_r.T + original.bias
                functional.append(float(torch.max(torch.abs(C.get_module(model, p)(probe[p]) - explicit))))
            matrices.append({
                "path": p, "shape": list(shape), "rank": rank, "bias": original.bias is not None,
                "factor_weights": rank * (shape[0] + shape[1]),
                "retained_spectral_energy": float((dec["S"][:rank].double() ** 2).sum()) / dec["fro2"],
                "relative_frobenius_error": C.relative_error(original.weight, w_r),
            })
        name = variant_name(kind, budget)
        out_dir = C.LOWRANK_DIR / name
        manifest = {"variant": name, "kind": kind, "budget_total_rank": budget,
                    "source_checkpoint": lcfg["source"], "matrices": matrices}
        C.save_variant(model, out_dir, manifest, source_dir)
        reloaded = C.load_variant(out_dir)
        ids = torch.randint(1000, 5000, (3, 40))
        feeds = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "token_type_ids": torch.zeros_like(ids)}
        with torch.no_grad():
            reload_diff = float(torch.max(torch.abs(model(**feeds).logits - reloaded(**feeds).logits)))
        structure = C.structure_report(reloaded, paths)
        factor_weights = sum(m["factor_weights"] for m in matrices)
        assert structure["total_parameters"] == total_dense - dense_targeted + factor_weights
        assert not structure["dense_weight_keys_present"] and structure["targets_are_two_layer_sequences"]
        report["variants"][kind] = {
            "name": name,
            "ranks": dict(zip(paths, ranks)),
            "total_rank": sum(ranks),
            "matrices": matrices,
            "factor_weights": factor_weights,
            "targeted_weight_reduction": dense_targeted - factor_weights,
            "targeted_reduction_fraction": (dense_targeted - factor_weights) / dense_targeted,
            "total_parameters": structure["total_parameters"],
            "whole_model_parameter_reduction_fraction": (total_dense - structure["total_parameters"]) / total_dense,
            "serialized_bytes": (out_dir / "model.safetensors").stat().st_size,
            "dense_serialized_bytes": (source_dir / "model.safetensors").stat().st_size,
            "max_abs_two_layer_vs_explicit_truncated_weight": max(functional),
            "max_abs_logit_diff_after_reload": reload_diff,
            "strict_state_dict_load": True,
            "structure": structure,
            "allocation_trace": trace,
        }
        print(kind, ranks, "factor weights", factor_weights, "params", structure["total_parameters"],
              "reload diff", reload_diff, "functional", max(functional))
    if len(allocations) == 2:
        report["allocations_identical"] = allocations["uniform"][0] == allocations["adaptive"][0]
    atomic_write_json(M2_DIR / f"compression_budget{budget}.json", report)
    print("exact SVD check:", exact_check)
    return 0


def evaluate_dev() -> int:
    """Dense, uniform and adaptive students on all development queries, PyTorch CPU FP32."""
    import torch

    from efficient_search import student as S

    ctx = Context()
    cfg, scfg, lcfg, bcfg = ctx.cfg, ctx.cfg["student"], ctx.cfg["lowrank"], ctx.cfg["benchmark"]
    torch.set_num_threads(bcfg["cpu_intra_op_threads"])
    ttok, stok = load_tokenizers(ctx)
    dev_lists = split_lists(ctx, "dev")
    spans = build_spans(ctx, dev_lists, ttok, stok)
    qrels = ctx.ds.train_qrels
    pairs = {q: [(ctx.ds.queries[q], spans[(q, d)]["text"]) for d in docs] for q, docs in dev_lists}
    order = [q for q, _ in dev_lists]
    docs_of = dict(dev_lists)

    budgets = [lcfg["total_rank"]] + [
        b for b in lcfg["optional_sensitivity_budgets"] if (M2_DIR / f"compression_budget{b}.json").exists()
    ]
    models = {"dense": _load_dense(cfg)}
    for b in budgets:
        for kind in ("uniform", "adaptive"):
            models[variant_name(kind, b)] = C.load_variant(C.LOWRANK_DIR / variant_name(kind, b))
    scores = {
        name: {q: S.score_pairs(model, stok, scfg, pairs[q], "cpu", 20) for q in order}
        for name, model in models.items()
    }
    m1_scores = json.loads((ARTIFACTS / "milestone1" / "dev_scores_all.json").read_text())[lcfg["source"]]
    dense_vs_m1 = max(float(np.max(np.abs(np.subtract(scores["dense"][q], m1_scores[q])))) for q in order)

    rankings = {m: {q: metrics.rank_documents(docs_of[q], s[q]) for q in order} for m, s in scores.items()}
    per_query = {m: metrics.per_query_metrics(r, qrels) for m, r in rankings.items()}
    means = {m: metrics.mean_metrics(pq) for m, pq in per_query.items()}
    hit = [q for q in order if qrels[q] & set(docs_of[q])]
    conditional = {
        m: {k: float(np.mean([per_query[m][q][k] for q in hit])) for k in ("ndcg@10", "mrr@10", "recall@10")}
        for m in scores
    }
    position = {q: i for i, q in enumerate(order)}
    groups = [[position[q] for q in g] for g in data.group_queries(ctx.ds.queries, {q: qrels[q] for q in order})]
    ecfg = cfg["evaluation"]

    def vec(m: str) -> np.ndarray:
        return np.array([per_query[m][q]["ndcg@10"] for q in order])

    def compare(a: str, b: str) -> dict[str, Any]:
        va, vb = vec(a), vec(b)
        out = metrics.paired_bootstrap(va, vb, ecfg["bootstrap_seed"], ecfg["bootstrap_samples"])
        g = metrics.grouped_paired_bootstrap(va, vb, groups, ecfg["bootstrap_seed"], ecfg["bootstrap_samples"])
        out.update(grouped_ci95_low=g["ci95_low"], grouped_ci95_high=g["ci95_high"], groups=g["groups"],
                   queries_better=int(np.sum(va - vb > 1e-12)), queries_worse=int(np.sum(va - vb < -1e-12)))
        flat_a = np.array([x for q in order for x in scores[a][q]])
        flat_b = np.array([x for q in order for x in scores[b][q]])
        out.update(
            mean_abs_logit_difference=float(np.mean(np.abs(flat_a - flat_b))),
            max_abs_logit_difference=float(np.max(np.abs(flat_a - flat_b))),
            lists_with_any_order_change=int(sum(rankings[a][q] != rankings[b][q] for q in order)),
            lists_with_top1_change=int(sum(rankings[a][q][0] != rankings[b][q][0] for q in order)),
            mean_top10_overlap=float(np.mean([len(set(rankings[a][q][:10]) & set(rankings[b][q][:10])) / 10 for q in order])),
        )
        return out

    comparisons = {}
    for b in budgets:
        u, a = variant_name("uniform", b), variant_name("adaptive", b)
        tag = "primary" if b == lcfg["total_rank"] else "optional sensitivity"
        comparisons[f"adaptive - uniform, budget {b} ({tag})"] = compare(a, u)
        comparisons[f"uniform - dense, budget {b}"] = compare(u, "dense")
        comparisons[f"adaptive - dense, budget {b}"] = compare(a, "dense")
    summary = {
        "split": "development",
        "queries": len(order),
        "runtime": "PyTorch CPU FP32, batches of 20 pairs",
        "budgets": budgets,
        "mean_metrics_all_queries": means,
        "queries_with_a_retrieved_positive": len(hit),
        "conditional_on_retrieved_positive": conditional,
        "ndcg_differences": comparisons,
        "dense_scores_max_abs_diff_vs_milestone1": dense_vs_m1,
        "dense_logit_std": float(np.std([x for q in order for x in scores["dense"][q]])),
    }
    atomic_write_json(ARTIFACTS / "milestone2" / "dev_scores.json", scores)
    atomic_write_json(M2_DIR / "dev_per_query.json", per_query)
    atomic_write_json(M2_DIR / "dev_summary.json", summary)
    for m, v in means.items():
        print(f"{m:26s} {v['ndcg@10']:.4f} {v['mrr@10']:.4f} {v['recall@10']:.4f}")
    for name, c in comparisons.items():
        print(f"{name}: {c['mean_difference']:+.4f} [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}]")
    return 0
