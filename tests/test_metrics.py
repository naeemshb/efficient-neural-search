import math

import numpy as np
import pytest

from efficient_search import metrics


def test_ndcg_counts_missing_positives_in_ideal():
    # one of two positives retrieved at rank 1; ideal has both in the top two
    value = metrics.ndcg_at_k(["a", "x", "y"], {"a", "b"})
    assert value == pytest.approx(1.0 / (1.0 + 1.0 / math.log2(3)))


def test_retrieval_miss_scores_zero():
    ranked = ["x", "y", "z"]
    assert metrics.ndcg_at_k(ranked, {"a"}) == 0.0
    assert metrics.mrr_at_k(ranked, {"a"}) == 0.0
    assert metrics.recall_at_k(ranked, {"a"}) == 0.0


def test_ties_break_by_ascending_doc_id_and_score_direction():
    assert metrics.rank_documents(["b", "a", "c"], [1.0, 1.0, 2.0]) == ["c", "a", "b"]


def test_cutoff():
    ranked = [f"d{i:02d}" for i in range(20)]
    assert metrics.mrr_at_k(ranked, {"d10"}) == 0.0
    assert metrics.mrr_at_k(ranked, {"d09"}) == pytest.approx(0.1)


def test_non_finite_scores_rejected():
    with pytest.raises(ValueError):
        metrics.rank_documents(["a"], [float("nan")])


def test_parity_with_ir_measures():
    ir_measures = pytest.importorskip("ir_measures")
    from ir_measures import RR, Qrel, R, ScoredDoc, nDCG

    qrels = {"q1": {"a", "b"}, "q2": {"c"}, "q3": {"z"}, "q4": {"a", "b", "c"}}
    runs = {
        "q1": (["a", "x", "b", "y"], [4.0, 3.0, 2.0, 1.0]),
        "q2": (["x", "y", "c"], [3.0, 2.0, 1.0]),
        "q3": (["x", "y"], [2.0, 1.0]),  # retrieval failure
        "q4": (["c", "x"], [2.0, 1.0]),  # positives missing from the shortlist
    }
    rankings = {q: metrics.rank_documents(d, s) for q, (d, s) in runs.items()}
    ours = metrics.per_query_metrics(rankings, qrels)
    ir_qrels = [Qrel(q, d, 1) for q, ds in qrels.items() for d in ds]
    ir_run = [ScoredDoc(q, d, s) for q, (ds, ss) in runs.items() for d, s in zip(ds, ss)]
    theirs = {}
    for m in ir_measures.iter_calc([nDCG @ 10, RR @ 10, R @ 10], ir_qrels, ir_run):
        theirs.setdefault(m.query_id, {})[str(m.measure)] = m.value
    for q in qrels:
        assert ours[q]["ndcg@10"] == pytest.approx(theirs[q]["nDCG@10"], abs=1e-9)
        assert ours[q]["mrr@10"] == pytest.approx(theirs[q]["RR@10"], abs=1e-9)
        assert ours[q]["recall@10"] == pytest.approx(theirs[q]["R@10"], abs=1e-9)


def test_paired_bootstrap_is_deterministic_and_paired():
    a = np.linspace(0, 1, 40)
    first = metrics.paired_bootstrap(a + 0.1, a)
    assert first == metrics.paired_bootstrap(a + 0.1, a)
    assert first["mean_difference"] == pytest.approx(0.1)
    assert first["ci95_low"] == pytest.approx(0.1) and first["ci95_high"] == pytest.approx(0.1)
