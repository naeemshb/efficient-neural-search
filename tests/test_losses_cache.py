import json

import pytest

torch = pytest.importorskip("torch")

from efficient_search import losses, teacher


def _batch():
    torch.manual_seed(0)
    s, t = torch.randn(3, 6), torch.randn(3, 6)
    y = torch.tensor([[1, 0, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0]])
    return s, t, y, torch.ones(3, 6, dtype=torch.bool)


def test_alpha_zero_recovers_supervised_objective():
    s, t, y, m = _batch()
    loss, _ = losses.combined_loss(s, t, y, m, 0.0, 2.0)
    assert torch.equal(loss, losses.label_loss(s, y, m))


def test_label_loss_matches_manual_value():
    s, _, y, m = _batch()
    logp = torch.log_softmax(s, -1)
    manual = -(logp[0, 0] + 0.5 * (logp[1, 1] + logp[1, 2]) + logp[2, 3]) / 3
    assert losses.label_loss(s, y, m).item() == pytest.approx(manual.item(), abs=1e-6)


def test_identical_distributions_give_negligible_kl_and_shift_invariance():
    s, _, _, m = _batch()
    assert abs(losses.soft_loss(s, s.clone(), m, 2.0).item()) < 1e-6
    assert abs(losses.soft_loss(s, s + 5.0, m, 2.0).item()) < 1e-5


def test_kl_direction_has_teacher_as_target():
    s, t, _, m = _batch()
    T = 2.0
    p_t, log_p_s = torch.softmax(t / T, -1), torch.log_softmax(s / T, -1)
    manual = T**2 * (p_t * (torch.log(p_t) - log_p_s)).sum(-1).mean()
    assert losses.soft_loss(s, t, m, T).item() == pytest.approx(manual.item(), abs=1e-6)
    assert losses.soft_loss(s, t, m, T).item() != pytest.approx(losses.soft_loss(t, s, m, T).item())


def test_padding_has_no_effect():
    s, t, y, m = _batch()
    pad = torch.full((3, 4), 123.0)
    s2, t2 = torch.cat([s, pad], 1), torch.cat([t, -pad], 1)
    y2 = torch.cat([y, torch.ones(3, 4, dtype=y.dtype)], 1)
    m2 = torch.cat([m, torch.zeros(3, 4, dtype=torch.bool)], 1)
    a, _ = losses.combined_loss(s, t, y, m, 0.5, 2.0)
    b, _ = losses.combined_loss(s2, t2, y2, m2, 0.5, 2.0)
    assert a.item() == pytest.approx(b.item(), abs=1e-6)


def test_gradients_are_finite_with_padding():
    s, t, y, m = _batch()
    m = m.clone()
    m[:, -1] = False
    s = s.clone().requires_grad_()
    loss, _ = losses.combined_loss(s, t, y, m, 0.5, 2.0)
    loss.backward()
    assert torch.isfinite(s.grad).all() and (s.grad[:, -1] == 0).all()


def test_score_cache_resume_partial_line_and_stale_protocol(tmp_path, monkeypatch):
    monkeypatch.setattr(teacher, "ARTIFACTS", tmp_path)
    cache = teacher.ScoreCache("t", "a" * 64, {})
    cache.add_many([("q1", "d1", "h1", 1.5), ("q1", "d2", "h2", -2.0)])
    with open(cache.path, "a") as fh:
        fh.write('{"query_id": "q1", "doc_id": "d3", "te')  # interrupted write
    again = teacher.ScoreCache("t", "a" * 64, {})
    assert again.get("q1", "d1", "h1") == 1.5 and again.get("q1", "d3", "h3") is None
    assert again.get("q1", "d1", "changed-text") is None  # content hash invalidates
    assert not cache.path.read_text().endswith("\n")  # readers never modify the file
    again.add_many([("q1", "d3", "h3", 0.25)])
    assert cache.path.read_text().endswith("\n") and len(cache.path.read_text().splitlines()) == 3
    assert teacher.ScoreCache("t", "a" * 64, {}).get("q1", "d3", "h3") == 0.25
    with pytest.raises(RuntimeError):
        cache.add_many([("q1", "d4", "h4", float("nan"))])
    (again.dir / "protocol.json").write_text(json.dumps({"fingerprint": "b" * 64}))
    with pytest.raises(RuntimeError):
        teacher.ScoreCache("t", "a" * 64, {})


def test_score_cache_rejects_conflicting_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(teacher, "ARTIFACTS", tmp_path)
    cache = teacher.ScoreCache("t", "c" * 64, {})
    row = {"query_id": "q", "doc_id": "d", "text_sha": "h"}
    cache.path.write_text(json.dumps({**row, "score": 1.0}) + "\n" + json.dumps({**row, "score": 2.0}) + "\n")
    with pytest.raises(RuntimeError):
        teacher.ScoreCache("t", "c" * 64, {})


def test_protocol_fingerprint_changes_with_instruction():
    base = {"model": "m", "revision": "r", "instruction": "i", "max_length": 512}
    student = {"model": "s", "revision": "r", "max_length": 512}
    a = teacher.protocol_fingerprint(base, student, {"device": "mps"})
    b = teacher.protocol_fingerprint({**base, "instruction": "j"}, student, {"device": "mps"})
    assert a != b
