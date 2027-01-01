"""CPU contracts for the RF UniP/UniPC control. No weights, network or text model."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate as G  # noqa: E402


@pytest.mark.parametrize("correct", [False, True])
def test_bh2_nonuniform_predictor_inputs_and_zero_limit(correct):
    # Independent scalar form of wl-zhao/UniPC's bh update: negative h, normalized RHS, dense solve.
    grid = [1., .875, .625, .375, .125, .03125, 0.]
    seen = []

    def velocity(z, t):
        seen.append((t, z.item()))
        return .3 * z + t**2

    result = G._unipc(torch.tensor(2., dtype=torch.float64), grid, velocity, correct=correct)
    expected = [(1., 2.)]
    state = 2. + (grid[1] - 1) * 1.6
    prediction = state
    lambdas, values = [], []
    for i, s in enumerate(grid[1:-1], 1):
        expected.append((s, prediction))
        values.append(prediction - s * (.3 * prediction + s**2))
        lambdas.append(math.log((1 - s) / s))
        t = grid[i + 1]
        if not t:
            break
        hh = lambdas[-1] - math.log((1 - t) / t)
        b = math.expm1(hh)
        base = t / s * state - (1 - t) * b * values[-1]
        if i == 1:
            prediction = base
            past, current = 0., .5
        else:
            r = (lambdas[-2] - lambdas[-1]) / (-hh)
            slope = (values[-2] - values[-1]) / r
            prediction = base - (1 - t) * b * .5 * slope
            phi = b / hh - 1
            weights = np.linalg.solve([[1., 1.], [r, 1.]], [phi / b, 2 * (phi / hh - .5) / b])
            past, current = weights[0] * slope, weights[1]
        change = prediction - t * (.3 * prediction + t**2) - values[-1]
        state = base - (1 - t) * b * (past + current * change) if correct else prediction
    np.testing.assert_allclose(seen, expected, rtol=1e-12, atol=1e-12)
    assert result.item() == pytest.approx(values[-1], abs=1e-12, rel=1e-12)


def test_close_knot_moments():
    h = 1e-7
    first, second = G._unipc_moments(h)
    assert first / h == pytest.approx(.5 - h / 6, abs=1e-14)
    assert second / h == pytest.approx(1 / 3 - h / 12, abs=1e-14)


@pytest.mark.parametrize("sampler", ["unip", "unipc"])
def test_exact_endpoints_and_velocity_floor(sampler):
    # A head predicting 2 everywhere: last t=.01 leaves 80% of the incoming state in D.
    class Head:
        guided = False
        self_cond = True

        def call(self, x, t, condition, guidance, sc):
            assert t > 0
            if t == 1:
                assert sc is None
            else:
                assert torch.all(sc == 1)  # clamped SC, but unclamped solver history
            return (x - 2) / max(t, .05)

    for grid, target in [([1., 0.], 2.), ([1., .01, 0.], 2.008)]:
        x = G._integrate(Head(), torch.tensor([3.], dtype=torch.float64), grid, sampler, (), (), 1.)
        assert x.item() == pytest.approx(target)


@pytest.mark.parametrize("correct", [False, True])
def test_float32_rf_limits_and_close_knots(correct):
    # s-1 rounds to -1 in float32. With v(1)=x and zero afterwards the entire s*x must survive.
    s = 2.**-26
    x = torch.tensor([1.625], dtype=torch.float32)
    result = G._unipc(x, [1., s, 0.], lambda z, t: z if t == 1 else torch.zeros_like(z), correct=correct)
    assert torch.equal(result, s * x)

    # Neighbouring float32 knots. One ulp of spurious motion becomes O(1) in the next slope.
    grid = [1., .625, .625 - 2.**-24, .25, 0.]
    result = G._unipc(x, grid, lambda z, t: torch.zeros_like(z), correct=correct)
    assert torch.equal(result, x)


@pytest.mark.parametrize("correct,target", [(False, -.75), (True, -5 / 6)])
def test_first_observable_correction_and_cached_zero_limit(correct, target):
    # D(.75)=0, D(.5)=-1. UniC-1 changes the propagated state at .5 from 0 to -1/6,
    # not the cached D. At .25, r=-1 and the same history term contributes -1/4 to both.
    calls = []

    def velocity(z, t):
        calls.append(t)
        return torch.full_like(z, 2. if t == .5 else 0.)

    grid = [1., .75, .5, .25, 0.]
    result = G._unipc(torch.tensor(0., dtype=torch.float64), grid, velocity, correct=correct)
    assert calls == grid[:-1]
    assert result.item() == pytest.approx(target, abs=1e-14)


@pytest.mark.parametrize("grid", [[.9, 0.], [1., .1], [1., 0., 0.], [1., .5, .5, 0.], [1., .3, .4, 0.]])
def test_reject_singular_or_reversed_spacing_before_bootstrap(grid):
    with pytest.raises(ValueError, match="strictly decreasing"):
        G._unipc(torch.tensor(1.), grid, lambda *_: pytest.fail("invalid grid evaluated"), correct=True)


class Backend:
    device = torch.device("cpu")
    self_cond = True
    guided = False

    def __init__(self):
        self.calls = []

    def call(self, x, t, condition, guidance, sc):
        self.calls.append((t, x.clone(), condition[0].item(), sc))
        return torch.full_like(x, condition[0].item())


def cond(value):
    return (torch.tensor([value]),)


@pytest.mark.parametrize("sampler", ["unip", "unipc"])
def test_cfg_shared_sc_and_one_update_per_knot(sampler):
    backend = Backend()
    result = G.sample(backend, cond(.25), cond(0.), 4, 4., 7, sampler)
    assert [row[0] for row in backend.calls] == [1., .75, .75, .5, .5, .25, .25]
    assert [row[2] for row in backend.calls] == [.25, .25, 0., .25, 0., .25, 0.]
    assert backend.calls[0][3] is None
    previous = (backend.calls[0][1] - .25).clamp(-1, 1)
    for i in (1, 3, 5):
        t, predictor, _, sc = backend.calls[i]
        assert torch.equal(predictor, backend.calls[i + 1][1])
        assert torch.equal(sc, previous) and torch.equal(backend.calls[i + 1][3], previous)
        data = predictor - t  # CFG velocity = 0 + 4 * (.25 - 0)
        previous = data.clamp(-1, 1)
    assert torch.equal(result, data)


@pytest.mark.parametrize("sampler,steps", [("unip", 9), ("unipc", 9), ("euler", 9), ("heun", 5), ("fireflow", 8)])
@pytest.mark.parametrize("guidance,calls", [(4., 15), (1., 9)])
def test_regular_equal_call_controls(sampler, steps, guidance, calls):
    backend = Backend()
    G.sample(backend, cond(.25), cond(0.), steps, guidance, 0, sampler)
    grid = torch.linspace(1, 0, steps + 1).tolist()
    assert len(backend.calls) == G.evaluation_count(grid, sampler, False, guidance) == calls


@pytest.mark.parametrize("sampler", ["unip", "unipc"])
def test_fitted_cfg_tolerance_budget_and_distilled_bypass(sampler):
    backend = Backend()
    grid = [1., .875, .75001, .5, .03125, 0.]
    G.sample(backend, cond(.25), cond(0.), 5, 4., 0, sampler, timesteps=grid)
    assert [row[0] for row in backend.calls] == [1., .875, .75001, .75001, .5, .5, .03125, .03125]
    assert G.evaluation_count(grid, sampler, False, 4.) == 8
    backend.calls.clear()
    grid[2] = .75002
    assert G.evaluation_count(grid, sampler, False, 4.) == 7
    with pytest.raises(ValueError, match="CFG calls"):
        G.sample(backend, cond(.25), cond(0.), 5, 4., 0, sampler, timesteps=grid)
    assert not backend.calls
    backend.guided = True
    backend.self_cond = False
    G.sample(backend, cond(.25), cond(0.), 5, 4., 0, sampler, timesteps=grid)
    assert [row[0] for row in backend.calls] == grid[:-1]
    assert G.evaluation_count(grid, sampler, True, 4.) == 5


@pytest.mark.parametrize("sampler,label", [("unip", "UniP"), ("unipc", "UniPC")])
def test_opt_in_cli_metadata_and_exclusions(tmp_path, monkeypatch, capsys, sampler, label):
    class Encoder:
        def encode(self, prompt):
            return cond(.25), cond(0.)

    backend = Backend()
    monkeypatch.setattr(G, "make_backend", lambda *args: backend)
    monkeypatch.setattr(G, "TextEncoder", lambda *args: Encoder())
    path = tmp_path / "out.png"
    argv = ["generate.py", "x.safetensors", "--device", "cpu", "--steps", "5", "--sampler", sampler,
            "--prompt", "a brass key", "--output", str(path)]
    monkeypatch.setattr(sys, "argv", argv)
    G.main()
    with Image.open(path) as image:
        assert G.parse_a1111_parameters(image.info["parameters"])["Sampler"] == label
    monkeypatch.setattr(sys, "argv", argv + ["--tileset", "grass", "stone"])
    with pytest.raises(SystemExit):
        G.main()
    assert f"--tileset does not support --sampler {sampler}" in capsys.readouterr().err
    backend.calls.clear()
    monkeypatch.setattr(G, "make_backend", lambda *_: pytest.fail("loaded backend before rejecting image"))
    for key in ("init_image", "reference_image"):
        with pytest.raises(ValueError, match="text to image"):
            G.generate("a brass key", sampler=sampler, **{key: "missing.png"})
    for kw in ({"init": torch.zeros(1)}, {"reference": torch.zeros(1)},
               {"init": torch.zeros(1), "source_condition": cond(1.)}):
        with pytest.raises(ValueError, match="text to image"):
            G.sample(backend, cond(.25), cond(0.), 5, 4., 0, sampler, **kw)
    assert not backend.calls
