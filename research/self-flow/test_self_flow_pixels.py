"""CPU checks of the dual time assignment, pixel path and stopped teacher."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

import self_flow_pixels as sf


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)


def test_two_shared_draws_and_one_patch_marginal():
    t, s, use_s = sf.draw(32, 3302)
    rng = torch.Generator().manual_seed(3302)
    for actual in (t, s):
        close(actual, torch.rand(32, generator=rng, dtype=sf.DOUBLE))
    close(use_s.flatten(), torch.rand(2048, generator=rng, dtype=sf.DOUBLE) < 0.25)
    assert use_s.sum((1, 2)).unique().numel() > 1
    # Exhaust all 4 x 4 x 4 combinations at a single site, not a frequency estimate.
    a, b, selector = torch.cartesian_prod(*[torch.arange(4)] * 3).T
    tau, u = sf.times(a / 4, b / 4, (selector == 0)[:, None, None].expand(-1, 8, 8))
    assert torch.bincount((4 * tau[:, 0, 0]).long()).tolist() == [16] * 4
    assert torch.bincount((4 * u).long()).tolist() == [28, 20, 12, 4]


def test_order_and_shared_path():
    x, e, t, s, mask = sf.fixture()
    pair = sf.views(x, e, t, s, mask)
    close(pair, sf.views(x, e, s, t, ~mask))
    image, tau, reference, u, v = pair
    assert u.tolist() == [1 / 8, 1 / 64]
    assert (tau >= u[:, None, None]).all()
    close(tau > u[:, None, None], torch.stack((mask[0], ~mask[1])))
    expected = t[:, None, None] + (s - t)[:, None, None] * mask
    for k in (1, 2, 4):
        expanded = expected.repeat_interleave(k, 1).repeat_interleave(k, 2)
        close(sf.tile(tau, 8 * k), expanded)
    p, q = expanded[:, None], u[:, None, None, None]
    close(v, e - x)
    close(image, (1 - p) * x + p * e)
    close(reference, (1 - q) * x + q * e)
    close(image - reference, (p - q) * v)
    assert not torch.equal(p, p.transpose(2, 3))
    assert not torch.equal(reference, x + q * (e.flip(0) - x))


def test_unused_draw_ties_and_endpoints():
    x, e, t, s, mask = sf.fixture()
    for flag, active, gaps in [(False, t, [0, 47 / 64]), (True, s, [3 / 4, 0])]:
        tau, u = sf.times(t, s, torch.full_like(mask, flag))
        close(tau, active[:, None, None].expand_as(tau))
        assert (tau.amin((1, 2)) - u).tolist() == gaps
    tau, u = sf.times(t, t, mask)
    close(tau, u[:, None, None].expand_as(tau))
    image, tau, reference, u, v = sf.views(x, e, t * 0, torch.ones_like(s), mask)
    close(reference, x)
    close(v, e - x)
    selected = sf.tile(mask)[:, None]
    close(image, torch.where(selected, e, x))
    pred, _, estimate = sf.Backbone()(image, tau)
    close(pred, torch.where(selected, e - estimate, (x - estimate) / 0.05))


def test_scalar_control_and_local_floor():
    x, e, t, s, mask = sf.fixture()
    model = sf.Backbone()
    single = sf.views(x, e, t, t, mask)
    base = model(single[0], t)
    close(base, model(single[0], single[1]))
    rf, aux, total = sf.losses(model, None, None, single, x, gamma=0)
    assert aux is None
    close(rf, total)
    close(rf, (sf.weights(x) * (base[0] - (e - x)).square()).mean())
    image, tau, *_ = sf.views(x, e, t, s, mask)
    pred, early, estimate = model(image, tau)
    local = sf.tile(tau)[:, None]
    close(pred, (image - estimate) / torch.where(local < 0.05, 0.05, local))
    assert not torch.allclose(pred, (image - estimate) / local)
    close((early != model(image, t)[1]).any(-1), mask)
    at_floor, _, clean = model(image, torch.full_like(t, 0.05))
    close(image - 0.05 * at_floor, clean)


def test_loss_reductions_and_teacher_sign():
    x, e, t, s, mask = sf.fixture()
    pair = sf.views(x, e, t, s, mask)
    student, projector = sf.Backbone(), sf.Projection()
    teacher = sf.snapshot(student)
    rf, scores, total = sf.losses(student, projector, teacher, pair, x)
    prediction, early, _ = student(*pair[:2])
    fg = F.pad((x[:, 3:4] > 0).double(), (1, 1, 1, 1))
    ring = F.max_pool2d(fg, 3, 1) + F.max_pool2d(-fg, 3, 1)
    rgb = torch.where(x[:, 3:4] > 0, x.new_tensor(1), x.new_tensor(0.15))
    weights = torch.cat(((rgb + 0.5 * ring).expand(-1, 3, -1, -1), 1 + ring), dim=1)
    close(rf, ((prediction - e + x).square() * weights).sum() / x.numel())
    close(rf, sf.losses(student, None, None, pair, x, gamma=0)[2])
    p, y = projector(early), teacher.features(*pair[2:4])[1]
    close(scores, -(p * y).sum(-1) / (p.norm(dim=-1) * y.norm(dim=-1)))
    close(total, rf + 0.8 * scores.sum() / 128)
    assert not torch.isclose(scores.mean(), scores[mask].mean())
    teacher.deeper.neg_()
    other_rf, other_scores, _ = sf.losses(student, projector, teacher, pair, x)
    close(other_rf, rf)
    close(other_scores, -scores)


def test_teacher_no_graph_and_eval_alone(monkeypatch):
    x, e, t, s, mask = sf.fixture()
    student, projector = sf.Backbone(), sf.Projection()
    teacher = sf.snapshot(student)
    assert not teacher.training
    before = [w.clone() for w in teacher.parameters()]
    for w, v in zip(teacher.parameters(), student.parameters(), strict=True):
        assert not w.requires_grad and w.data_ptr() != v.data_ptr()
        close(w, torch.lerp(0.1 - 0.7 * v, v, 0.0001))
    pair = sf.views(x, e.requires_grad_(), t, s, mask)
    original = teacher.features
    observations = []

    def inspect(image, time):
        close((image, time), pair[2:4])
        result = original(image, time)
        observations.append((torch.is_grad_enabled(), image.requires_grad, result[1].requires_grad))
        return result

    with monkeypatch.context() as m:
        m.setattr(teacher, "features", inspect)
        sf.losses(student, projector, teacher, pair, x)[2].backward()
    assert observations == [(False, True, False)]
    for w, copy in zip(teacher.parameters(), before, strict=True):
        assert w.grad is None and torch.equal(w, copy)
    live = deepcopy(teacher).requires_grad_(True).eval()
    inputs = pair[2].detach(), pair[3]
    p, y = projector(student.features(*inputs)[0]), live.features(*inputs)[1]
    stopped = sf.patch_scores(p, y).mean()
    assert torch.autograd.grad(stopped, y, allow_unused=True)[0] is None
    leak = -F.cosine_similarity(p, y, dim=-1).mean()
    assert torch.autograd.grad(leak, live.deeper)[0].norm() > 0


def test_gradient_routes_and_analytic_cosine():
    x, *args = sf.fixture()
    pair = sf.views(x, *args)
    model, projector = sf.Backbone(), sf.Projection()
    teacher = sf.snapshot(model)
    rf, scores, total = sf.losses(model, projector, teacher, pair, x)
    params = (model.prefix, model.deeper, model.head, projector.up, projector.down)
    base, rep, combined = [
        torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True) for loss in (rf, scores.mean(), total)
    ]
    for i, (a, b, c) in enumerate(zip(base, rep, combined, strict=True)):
        assert (a is None) == (i in (3, 4)) and (b is None) == (i in (1, 2))
        assert all(g is None or (g.isfinite().all() and g.norm() > 0) for g in (a, b, c))
        close(c, (0 if a is None else a) + (0 if b is None else 0.8 * b))
    p = projector(model.features(*pair[:2])[0])
    y = teacher.features(*pair[2:4])[1]
    a, b = F.normalize(p, dim=-1), F.normalize(y, dim=-1)
    derivative = ((a * b).sum(-1, keepdim=True) * a - b) / (128 * p.norm(dim=-1, keepdim=True))
    actual = torch.autograd.grad(sf.patch_scores(p, y).mean(), p, retain_graph=True)[0]
    close(actual, derivative)
    assert (actual.norm(dim=-1) > 0).all()
    close(rep, torch.autograd.grad(p, params, derivative, allow_unused=True))


def test_bad_shapes_and_times():
    x, e, t, s, mask = sf.fixture()
    for bad in (mask[0], mask.float(), mask.flatten(1)):
        with pytest.raises(ValueError):
            sf.times(t, s, bad)
    for bad in (s[:1], s + 1, s * float("nan")):
        with pytest.raises(ValueError):
            sf.times(t, bad, mask)
    with pytest.raises(ValueError):
        sf.views(x, e[:1], t, s, mask)
    with pytest.raises(ValueError):
        sf.patch_scores(torch.ones(2, 8, 8, 6), torch.ones(1, 8, 8, 6))


def test_recorded_results():
    def compare(actual, expected):
        if isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for k in expected:
                compare(actual[k], expected[k])
        elif isinstance(expected, float):
            assert actual == pytest.approx(expected, abs=1e-3)
        else:
            assert actual == expected

    compare(sf.calculate(), json.loads(Path(__file__).with_name("results.json").read_text()))
