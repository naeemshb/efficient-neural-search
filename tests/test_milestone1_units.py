import numpy as np
import pytest

from efficient_search import metrics


def test_grouped_bootstrap_matches_query_bootstrap_for_singletons_in_mean():
    a, b = np.linspace(0, 1, 30), np.linspace(0, 1, 30) ** 2
    groups = [[i] for i in range(30)]
    g = metrics.grouped_paired_bootstrap(a, b, groups)
    q = metrics.paired_bootstrap(a, b)
    assert g["mean_difference"] == pytest.approx(q["mean_difference"])
    assert g["ci95_low"] < g["mean_difference"] < g["ci95_high"]


def test_grouped_bootstrap_is_wider_when_groups_move_together():
    rng = np.random.default_rng(0)
    base = np.repeat(rng.normal(size=10), 4)  # ten groups of four identical differences
    groups = [list(range(i, i + 4)) for i in range(0, 40, 4)]
    g = metrics.grouped_paired_bootstrap(base, np.zeros(40), groups)
    q = metrics.paired_bootstrap(base, np.zeros(40))
    assert g["ci95_high"] - g["ci95_low"] > q["ci95_high"] - q["ci95_low"]


def test_timing_aggregation():
    pytest.importorskip("torch")
    from efficient_search.benchmark import summarize

    out = summarize([10.0, 20.0, 30.0, 40.0])
    assert out["lists"] == 4 and out["p50_ms"] == pytest.approx(25.0)
    assert out["p95_ms"] == pytest.approx(np.percentile([10, 20, 30, 40], 95))
    assert out["lists_per_second"] == pytest.approx(4 / 0.1)  # completed lists / total timed seconds


def test_epoch_order_is_shared_by_arms_and_differs_by_seed_and_epoch():
    pytest.importorskip("torch")
    from efficient_search.train import epoch_order

    assert epoch_order(50, 42, 1) == epoch_order(50, 42, 1)
    assert sorted(epoch_order(50, 42, 1)) == list(range(50))
    assert epoch_order(50, 42, 1) != epoch_order(50, 42, 2) != epoch_order(50, 43, 2)


@pytest.mark.integration
def test_int8_graph_has_integer_operators():
    import onnx

    from efficient_search.export import onnx_dir, source_seed

    proto = onnx.load(str(onnx_dir("distilled", source_seed()) / "model_int8.onnx"))
    ops = {n.op_type for n in proto.graph.node}
    assert "MatMulInteger" in ops and "DynamicQuantizeLinear" in ops
    assert any(i.data_type == onnx.TensorProto.INT8 for i in proto.graph.initializer)
