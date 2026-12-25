"""Final evaluator plan, the test-split gate and the independent verifier."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from efficient_search import final, metrics
from efficient_search import freeze as freeze_module
from efficient_search.ioutil import ROOT, load_config


def load_verifier():
    spec = importlib.util.spec_from_file_location("verify_results", ROOT / "scripts" / "verify_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plan_has_thirteen_variants_and_valid_comparisons():
    assert len(final.VARIANTS) == 13
    names = [c[0] for c in final.COMPARISONS]
    assert len(names) == len(set(names))
    for _, left, right, _, (milestone, _) in final.COMPARISONS:
        assert set(left) | set(right) <= set(final.VARIANTS)
        assert milestone in (1, 2)
    planned = [c for c in final.COMPARISONS if c[3]]
    assert ("adaptive - uniform, total rank 768", (final.ADAPTIVE,), (final.UNIFORM,)) in [c[:3] for c in planned]


def test_plan_matches_protocol_file():
    cfg = load_config()
    assert tuple(cfg["training"]["seeds"]) == final.SEEDS
    assert cfg["training"]["source_seed"] == final.SOURCE_SEED
    assert cfg["lowrank"]["total_rank"] == final.BUDGET
    assert cfg["lowrank"]["source"] == final.DENSE
    assert (cfg["evaluation"]["bootstrap_seed"], cfg["evaluation"]["bootstrap_samples"]) == (2026, 10000)


def test_verifier_plan_is_the_same_as_the_evaluator_plan():
    v = load_verifier()
    assert v.VARIANTS == list(final.VARIANTS)
    assert {n: (list(a), list(b), p) for n, a, b, p, _ in final.COMPARISONS} == v.COMPARISONS


def test_test_split_is_refused_without_a_frozen_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(final, "FROZEN_PATH", tmp_path / "frozen_config.json")
    with pytest.raises(final.FrozenGateError, match="no frozen configuration"):
        final.check_gate("test", True, tmp_path)
    final.check_gate("dev", False, tmp_path)  # the dry run has no gate


def test_test_split_needs_frozen_status_single_run_matching_hashes_and_confirmation(tmp_path, monkeypatch):
    path = tmp_path / "frozen_config.json"
    monkeypatch.setattr(final, "FROZEN_PATH", path)
    path.write_text(json.dumps({"status": "PROPOSED"}))
    with pytest.raises(final.FrozenGateError, match="not marked FROZEN"):
        final.check_gate("test", True, tmp_path)
    path.write_text(json.dumps({"status": "FROZEN - test", "fingerprints": {}}))
    monkeypatch.setattr(freeze_module, "verify", lambda frozen: ["checkpoints/x: differs"])
    with pytest.raises(final.FrozenGateError, match="does not match local state"):
        final.check_gate("test", True, tmp_path)
    monkeypatch.setattr(freeze_module, "verify", lambda frozen: [])
    with pytest.raises(final.FrozenGateError, match="confirm-single-test-run"):
        final.check_gate("test", False, tmp_path)
    final.check_gate("test", True, tmp_path)
    (tmp_path / "summary.json").write_text("{}")
    with pytest.raises(final.FrozenGateError, match="scored once"):
        final.check_gate("test", True, tmp_path)


def test_cli_refuses_test_evaluation_without_the_frozen_flag(capsys):
    from efficient_search import cli

    assert cli.main(["evaluate", "--split", "test"]) == 2
    assert "frozen final evaluator" in capsys.readouterr().out


def test_deep_diff_reports_changed_missing_and_extra_entries():
    frozen = {"a": {"x": 1, "y": 2}, "b": [1, 2]}
    assert freeze_module.deep_diff(frozen, {"a": {"x": 1, "y": 2}, "b": [1, 2]}) == []
    problems = freeze_module.deep_diff(frozen, {"a": {"x": 9, "z": 0}, "b": [1, 2]})
    assert len(problems) == 3 and any("/a/x" in p for p in problems)


def test_fingerprints_depend_on_order_and_text():
    lists = [("1", ["a", "b"]), ("2", ["c", "d"])]
    spans = {(q, d): {"text_sha": f"{q}{d}"} for q, docs in lists for d in docs}
    assert final.lists_fingerprint(lists) != final.lists_fingerprint([("1", ["b", "a"]), ("2", ["c", "d"])])
    changed = dict(spans)
    changed[("2", "d")] = {"text_sha": "other"}
    assert final.spans_fingerprint(lists, spans) != final.spans_fingerprint(lists, changed)


def test_independent_verifier_agrees_with_package_metrics_and_bootstrap():
    v = load_verifier()
    rng = np.random.default_rng(0)
    docs = [f"d{i}" for i in range(20)]
    for _ in range(50):
        scores = np.round(rng.normal(size=20), 1).tolist()  # rounding creates ties
        positives = set(rng.choice(docs + ["missing1", "missing2"], size=int(rng.integers(1, 4)), replace=False))
        ranked = metrics.rank_documents(docs, scores)
        assert v.rank(docs, scores) == ranked
        mine = v.query_metrics(ranked, positives)
        assert mine["ndcg@10"] == pytest.approx(metrics.ndcg_at_k(ranked, positives), abs=1e-12)
        assert mine["mrr@10"] == pytest.approx(metrics.mrr_at_k(ranked, positives), abs=1e-12)
        assert mine["recall@10"] == pytest.approx(metrics.recall_at_k(ranked, positives), abs=1e-12)
    a, b = rng.random(60), rng.random(60)
    ref = metrics.paired_bootstrap(a, b, 2026, 2000)
    assert v.bootstrap(a - b, 2026, 2000) == pytest.approx((ref["mean_difference"], ref["ci95_low"], ref["ci95_high"]))
    groups = [list(range(i, i + 3)) for i in range(0, 60, 3)]
    gref = metrics.grouped_paired_bootstrap(a, b, groups, 2026, 2000)
    assert v.grouped_bootstrap(a - b, groups, 2026, 2000) == pytest.approx((gref["ci95_low"], gref["ci95_high"]))


def test_independent_grouping_matches_package_grouping():
    from efficient_search import data

    v = load_verifier()
    claims = {"1": "Cells divide.", "2": "cells  divide", "3": "Other claim", "4": "Fourth", "5": "Fifth", "10": "Tenth"}
    qrels = {"1": {"a"}, "2": {"b"}, "3": {"b", "c"}, "4": {"d"}, "5": {"e"}, "10": {"d"}}
    assert v.dependence_groups(claims, qrels) == data.group_queries(claims, qrels)


def test_verifier_does_not_import_the_package():
    source = Path(ROOT / "scripts" / "verify_results.py").read_text()
    assert "import efficient_search" not in source and "from efficient_search" not in source


@pytest.mark.integration
def test_official_test_lists_are_the_original_candidates_and_carry_no_judgments():
    from efficient_search.pilot import Context

    ctx = Context()
    lists, cands = final.split_inputs(ctx, "test")
    assert len(lists) == 300 and all(len(d) == 20 for _, d in lists)
    assert [q for q, _ in lists] == list(ctx.ds.test_query_ids)
    assert all(set(row) == {"query_id", "doc_ids", "scores"} for row in cands.values())
