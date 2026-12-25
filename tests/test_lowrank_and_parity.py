"""Low-rank factorization, checkpoint reload and ONNX parity.

Offline tests use a tiny randomly initialised BERT.  Tests marked
``integration`` need the trained artifacts on the Mac and are run separately.
"""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from efficient_search import compression as C  # noqa: E402
from efficient_search.ioutil import load_config  # noqa: E402

PATTERN = load_config()["lowrank"]["target_pattern"]


def tiny_bert(seed: int = 0):
    torch.manual_seed(seed)
    config = transformers.BertConfig(
        vocab_size=120, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=64, num_labels=1,
    )
    return transformers.BertForSequenceClassification(config).eval()


def feeds(batch: int, seq: int, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, 120, (batch, seq), generator=g)
    mask = torch.ones_like(ids)
    mask[0, seq // 2 :] = 0  # one padded row
    return {"input_ids": ids, "attention_mask": mask, "token_type_ids": torch.zeros_like(ids)}


def exact_dec(weight):
    u, s, vh = torch.linalg.svd(weight.detach(), full_matrices=False)
    return {"U": u, "S": s, "V": vh.T, "fro2": float((weight.double() ** 2).sum())}


def test_target_paths_exclude_attention_output_dense():
    paths = C.target_paths(tiny_bert(), PATTERN)
    assert paths == [
        "bert.encoder.layer.0.intermediate.dense", "bert.encoder.layer.0.output.dense",
        "bert.encoder.layer.1.intermediate.dense", "bert.encoder.layer.1.output.dense",
    ]
    assert not any("attention" in p for p in paths)


def test_randomized_svd_is_seeded_and_sorted():
    w = torch.randn(96, 24, generator=torch.Generator().manual_seed(3))
    a, b = C.decompose(w, 16, 3, 42), C.decompose(w, 16, 3, 42)
    assert torch.equal(a["S"], b["S"]) and torch.equal(a["U"], b["U"])
    assert torch.all(a["S"][:-1] >= a["S"][1:])
    assert a["fro2"] == pytest.approx(float((w.double() ** 2).sum()))


def test_two_layer_output_equals_explicit_truncated_weight_plus_bias():
    torch.manual_seed(0)
    layer = torch.nn.Linear(24, 96)
    dec = exact_dec(layer.weight)
    x = torch.randn(4, 7, 24)
    for rank in (4, 16, 24):
        seq = C.make_factorized(layer, dec, rank)
        explicit = x @ C.truncated_weight(dec, rank).T + layer.bias
        assert torch.allclose(seq(x), explicit, atol=1e-5)
        assert len(seq) == 2 and seq[0].bias is None and torch.equal(seq[1].bias, layer.bias)
        assert seq[0].weight.shape == (rank, 24) and seq[1].weight.shape == (96, rank)
    assert torch.allclose(C.make_factorized(layer, dec, 24)(x), layer(x), atol=1e-4)  # full rank


def test_truncation_error_matches_discarded_singular_values():
    w = torch.randn(40, 30, generator=torch.Generator().manual_seed(5))
    dec = exact_dec(w)
    rank = 10
    expected = float(torch.sqrt((dec["S"][rank:].double() ** 2).sum() / dec["fro2"]))
    assert C.relative_error(w, C.truncated_weight(dec, rank)) == pytest.approx(expected, abs=1e-5)


def test_uniform_and_adaptive_budgets_are_equal_and_bounded():
    shapes = [(1536, 384), (384, 1536), (1536, 384), (384, 1536)]
    paths = [f"m{i}" for i in range(4)]
    # m0 decays fast, m3 is flat: the flat matrix should receive more rank
    spectra = [torch.exp(-torch.arange(304.0) / tau) for tau in (20.0, 60.0, 120.0, 1e6)]
    fro2 = [float((s.double() ** 2).sum()) for s in spectra]
    uniform = C.allocate_uniform(4, 768)
    adaptive, trace = C.allocate_adaptive(spectra, fro2, paths, 768, 64, 288, 16)
    assert uniform == [192] * 4 and sum(adaptive) == 768 and len(trace) == 32
    assert all(64 <= r <= 288 and r % 16 == 0 for r in adaptive)
    assert adaptive[0] < adaptive[3]
    assert C.factor_parameter_count(shapes, uniform) == C.factor_parameter_count(shapes, adaptive) == 1474560
    assert 4 * 1536 * 384 - 1474560 == 884736


def test_identical_spectra_give_uniform_ranks_with_path_tie_break():
    s = torch.linspace(2.0, 1.0, 304)
    ranks, trace = C.allocate_adaptive([s] * 4, [float((s.double() ** 2).sum())] * 4, list("abcd"), 768, 64, 288, 16)
    assert ranks == [192] * 4
    assert [t["chosen"] for t in trace[:5]] == ["a", "b", "c", "d", "a"]


def test_unreachable_budget_is_rejected():
    s = torch.ones(304)
    with pytest.raises(ValueError):
        C.allocate_adaptive([s] * 4, [304.0] * 4, list("abcd"), 770, 64, 288, 16)
    with pytest.raises(ValueError):
        C.allocate_adaptive([s] * 4, [304.0] * 4, list("abcd"), 4 * 288 + 16, 64, 288, 16)


def test_factorized_model_save_reload_parity_and_structure(tmp_path):
    dense = tiny_bert()
    dense.save_pretrained(tmp_path / "dense")
    paths = C.target_paths(dense, PATTERN)
    shapes = [tuple(C.get_module(dense, p).weight.shape) for p in paths]
    decs = [exact_dec(C.get_module(dense, p).weight) for p in paths]
    ranks = [8, 12, 16, 4]
    total_dense = sum(p.numel() for p in dense.parameters())
    model = C.apply_ranks(tiny_bert(), paths, decs, ranks)
    manifest = {"matrices": [
        {"path": p, "shape": list(s), "rank": r, "bias": True} for p, s, r in zip(paths, shapes, ranks)
    ]}
    C.save_variant(model, tmp_path / "lowrank", manifest, tmp_path / "dense")
    reloaded = C.load_variant(tmp_path / "lowrank")  # strict load after rebuilding the structure
    x = feeds(3, 12)
    with torch.no_grad():
        assert torch.equal(model(**x).logits, reloaded(**x).logits)
    report = C.structure_report(reloaded, paths)
    assert report["targets_are_two_layer_sequences"] and not report["dense_weight_keys_present"]
    assert not any(report["first_factor_has_bias"])
    assert not C.target_paths(reloaded, PATTERN)  # no dense feed-forward layer remains
    expected = total_dense - sum(o * i for o, i in shapes) + C.factor_parameter_count(shapes, ranks)
    assert report["total_parameters"] == expected
    stored = json.loads((tmp_path / "lowrank" / "rank_manifest.json").read_text())
    assert len(stored["weights_sha256"]) == 64


def test_full_rank_factorization_preserves_model_outputs():
    dense = tiny_bert()
    paths = C.target_paths(dense, PATTERN)
    decs = [exact_dec(C.get_module(dense, p).weight) for p in paths]
    full = C.apply_ranks(tiny_bert(), paths, decs, [32, 32, 32, 32])
    x = feeds(2, 10)
    with torch.no_grad():
        assert torch.allclose(dense(**x).logits, full(**x).logits, atol=1e-4)


def test_dense_load_into_factorized_structure_fails_strictly(tmp_path):
    from safetensors.torch import save_file

    dense = tiny_bert()
    dense.save_pretrained(tmp_path / "dense")
    paths = C.target_paths(dense, PATTERN)
    out = tmp_path / "bad"
    out.mkdir()
    (out / "config.json").write_bytes((tmp_path / "dense" / "config.json").read_bytes())
    save_file(dense.state_dict(), str(out / "model.safetensors"))
    (out / "rank_manifest.json").write_text(json.dumps({"matrices": [
        {"path": p, "shape": list(C.get_module(dense, p).weight.shape), "rank": 4, "bias": True} for p in paths
    ]}))
    with pytest.raises(RuntimeError):
        C.load_variant(out)


def test_checkpoint_reload_reproduces_logits(tmp_path):
    model = tiny_bert(seed=7)
    model.save_pretrained(tmp_path / "ckpt")
    again = transformers.AutoModelForSequenceClassification.from_pretrained(tmp_path / "ckpt").eval()
    x = feeds(4, 20)
    with torch.no_grad():
        assert torch.equal(model(**x).logits, again(**x).logits)
    for (name, a), (_, b) in zip(model.state_dict().items(), again.state_dict().items()):
        assert torch.equal(a, b), name


def test_onnx_export_parity_with_dynamic_batch_and_sequence(tmp_path):
    pytest.importorskip("onnxruntime")
    import onnx

    from efficient_search.export import INPUT_NAMES, export_logits_graph, make_session

    model = tiny_bert(seed=11)
    path = tmp_path / "tiny.onnx"
    export_logits_graph(model, path)
    onnx.checker.check_model(str(path))
    session = make_session(path, intra=1)
    for batch, seq in ((1, 5), (3, 17), (5, 33)):  # shapes differ from the export example
        x = feeds(batch, seq, seed=batch)
        with torch.no_grad():
            expected = model(**x).logits.numpy()
        got = session.run(["logits"], {n: x[n].numpy().astype(np.int64) for n in INPUT_NAMES})[0]
        assert got.shape == (batch, 1)
        assert np.allclose(got, expected, atol=1e-4, rtol=1e-4)


# ------------------------------------------------------------------ integration (Mac artifacts)


@pytest.mark.integration
def test_trained_checkpoint_reload_matches_recorded_scores():
    from efficient_search import student as S
    from efficient_search.ioutil import ARTIFACTS
    from efficient_search.pilot import Context, build_spans
    from efficient_search.train import CKPT_DIR
    from efficient_search.workflow import load_tokenizers, split_lists

    ctx = Context()
    ttok, stok = load_tokenizers(ctx)
    lists = split_lists(ctx, "dev")[:8]
    spans = build_spans(ctx, lists, ttok, stok)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        CKPT_DIR / "distilled_seed42", dtype=torch.float32
    ).eval()
    recorded = json.loads((ARTIFACTS / "milestone1" / "dev_scores_all.json").read_text())["distilled_seed42"]
    for q, docs in lists:
        pairs = [(ctx.ds.queries[q], spans[(q, d)]["text"]) for d in docs]
        got = S.score_pairs(model, stok, ctx.cfg["student"], pairs, "cpu", 20)
        assert np.allclose(got, recorded[q], atol=1e-4)


@pytest.mark.integration
def test_trained_onnx_fp32_matches_pytorch():
    from efficient_search import student as S
    from efficient_search.export import make_session, onnx_dir, ort_score, source_seed
    from efficient_search.pilot import Context, build_spans
    from efficient_search.train import CKPT_DIR
    from efficient_search.workflow import load_tokenizers, split_lists

    ctx = Context()
    ttok, stok = load_tokenizers(ctx)
    lists = split_lists(ctx, "dev")[:6]
    spans = build_spans(ctx, lists, ttok, stok)
    pairs = [(ctx.ds.queries[q], spans[(q, d)]["text"]) for q, docs in lists for d in docs]
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        CKPT_DIR / "distilled_seed42", dtype=torch.float32
    ).eval()
    session = make_session(onnx_dir("distilled", source_seed()) / "model_fp32.onnx")
    a = S.score_pairs(model, stok, ctx.cfg["student"], pairs, "cpu", 7)
    b = ort_score(session, stok, ctx.cfg["student"]["max_length"], pairs, 7)
    assert np.allclose(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.integration
def test_trained_lowrank_variants_have_equal_budgets_and_no_dense_layers():
    cfg = load_config()["lowrank"]
    counts = []
    for kind in ("uniform", "adaptive"):
        model = C.load_variant(C.LOWRANK_DIR / f"{kind}_budget{cfg['total_rank']}")
        assert not C.target_paths(model, cfg["target_pattern"])
        manifest = json.loads((C.LOWRANK_DIR / f"{kind}_budget{cfg['total_rank']}" / "rank_manifest.json").read_text())
        assert sum(m["rank"] for m in manifest["matrices"]) == cfg["total_rank"]
        counts.append(sum(p.numel() for p in model.parameters()))
    assert counts[0] == counts[1] == 15615745 - 884736
