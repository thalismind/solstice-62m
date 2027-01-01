"""Closed-form checks independent of any teacher, checkpoint or trainer."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import original_image_reflow as rf


def test_teacher_direction_and_discrete_round_trip():
    start, _ = rf.fixture()
    x, z = rf.toy_pair(start.requires_grad_(), inverse=True)
    back, kept = rf.toy_pair(z, inverse=False)
    w = torch.tensor([1., 2.]).view(2, 1, 1, 1)
    assert not x.requires_grad and not z.requires_grad
    assert torch.equal(x, start) and torch.equal(kept, z)
    torch.testing.assert_close(z, x + 1.475 * w)
    torch.testing.assert_close(back, z - 1.525 * w)
    torch.testing.assert_close(back, x - w / 20)


def test_both_chord_endpoints_and_broken_pair():
    x, _ = rf.fixture()
    _, z = rf.toy_pair(x, inverse=True)
    t = torch.tensor([0.1, 0.8])
    state, target = rf.chord(x, z, t)
    dt = t[:, None, None, None]
    torch.testing.assert_close(state - dt * target, x)
    torch.testing.assert_close(state + (1 - dt) * target, z)
    # Keeping the state but substituting another noise in the target breaks recovery.
    assert not torch.allclose(state - dt * (z.flip(0) - x), x)


def test_reflected_times_and_bounds():
    u = torch.tensor([0., 0.25, 0.5, 1.], dtype=torch.float64)
    # Permutation prefix chooses a draw, its reflection, and both bounds.
    indices = [1, 5, 4, 7]
    for shaped in (True, False):
        t = rf.times(u, indices, u_shaped=shaped)
        q = (t[0].item() - 1e-5) / (1 - 2e-5)
        cdf = math.expm1(4 * q) / math.expm1(4) if shaped else q
        assert cdf == pytest.approx(0.25)
        assert t[0] + t[1] == pytest.approx(1.)
        assert t[2:].tolist() == pytest.approx([0.99999, 0.00001])


def test_per_image_weighting_and_common_metric():
    x, residual = rf.fixture()
    _, z = rf.toy_pair(x, inverse=True)
    t = torch.tensor([0.25, 0.75])
    pred = z - x + residual
    losses = rf.scores(x, z, t, pred)
    d = 4096
    c = d * 0.00054
    # Ring RGB and alpha on the first image, background red on the second.
    sums = [(3 * 1.5 + 2) / 4, 0.15]
    assert losses.mse.item() == pytest.approx(sum(sums) / (2 * d))
    expected = sum(math.sqrt(s + c * c) - c for s in sums) / (2 * d)
    assert losses.huber.item() == pytest.approx(expected)
    assert (pred - (z - x)).square().mean().item() == pytest.approx(1 / d)


def test_clean_auxiliaries_and_gradient_path():
    x, residual = rf.fixture()
    z = x + 2
    pred = (z - x + residual).requires_grad_()
    t = torch.tensor([0.5, 0.25], requires_grad=True)
    losses = rf.scores(x.requires_grad_(), z.requires_grad_(), t, pred)
    # Isolate the clean-space comparison: the predicted endpoint misses by -t * residual.
    clean = x - t[:, None, None, None] * residual
    graph, vector = rf.shading_terms(clean, x)
    assert graph > 0 and vector > 0
    torch.testing.assert_close(losses.graph, graph)
    torch.testing.assert_close(losses.vector, vector)
    torch.testing.assert_close(losses.pixel - losses.huber, 0.001 * (graph + vector), atol=1e-10, rtol=1e-5)
    (losses.pixel - losses.huber).backward()
    assert x.grad is z.grad is t.grad is None
    assert torch.isfinite(pred.grad).all() and pred.grad[0].abs().sum() > 0
    assert not pred.grad[1].any()
    exact = rf.scores(x, z, t, torch.full_like(pred, 2))
    assert all(term == 0 for term in exact)


def test_report_uses_uniform_unweighted_evaluation(capsys):
    rf.main()
    report = capsys.readouterr().out.splitlines()
    # Both residual templates have squared norm 1 before scaling by time.
    expected = sum((1e-5 + t * (1 - 2e-5)) ** 2 for t in [0.25, 0.5]) / (2 * 4096)
    assert float(report[-1].split()[-1]) == pytest.approx(expected, rel=1e-3)
