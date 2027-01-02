"""CPU equation checks for Flow Map Matching, arXiv:2406.07507v2."""

import json
from pathlib import Path

import pytest
import torch
from torch.func import jacrev, vmap

import flow_map_matching as fm


def close(a, b):
    torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


@pytest.fixture(scope="module")
def results():
    return fm.report()


def test_saved_values(results):
    def compare(actual, expected):
        if isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for key in expected:
                compare(actual[key], expected[key])
        elif isinstance(expected, (float, list)):
            assert actual == pytest.approx(expected, abs=1e-9, rel=1e-9)
        else:
            assert actual == expected

    compare(results, json.loads(Path(__file__).with_name("results.json").read_text()))


@pytest.mark.parametrize("p", [1, 2])
def test_equations_37_to_310(p):
    c, t, s = fm.C, fm.T, fm.S
    assert len(c) == 60 and len(set(fm.TIMES)) == 15
    assert set(fm.TIMES) == {(b, a) for a, b in fm.TIMES}
    x, y = fm.states(p), fm.states(p, s)
    jump = fm.make_map(p)
    batch = vmap(jump)
    assert torch.equal(batch(x, t, t), x)
    close(batch(x, t, s), y)
    close(batch(y, s, t), x)
    m = (5 * t + 3 * s) / 8
    close(batch(batch(x, t, m), m, s), y)
    slope = fm.K + p * t[:, None] ** (p - 1) * (c @ fm.B.T)
    arrival = fm.K + p * s[:, None] ** (p - 1) * (c @ fm.B.T)
    for candidate in (jump, fm.make_map(p, 0.125)):
        start, end = vmap(jacrev(candidate, argnums=(1, 2)))(x, t, t)
        assert torch.equal(vmap(candidate)(x, t, t), x)
        close(start, -slope)
        close(end, slope)
    close(vmap(lambda z, r: fm.interval(z, r, r, p))(x, t), slope)

    # In paper coordinates, compute the endpoint by recovering c, not by interval velocity.
    def paper(z, a, b):
        return fm.path(fm.origin(z, 1 - a, p), 1 - b, p)

    close(vmap(paper)(x, 1 - t, 1 - s), y)
    close(vmap(jacrev(paper, argnums=2))(x, 1 - t, 1 - s), -arrival)
    close(vmap(jacrev(jump, argnums=2))(x, t, s), arrival)


def test_equation_317_and_conditional_variance(results):
    r = results["direct"]
    assert max(r["derivative"], r["cycle"], r["collision_mean"]) < 1e-12
    assert r["skip_inverse"] > 0
    slopes = fm.C @ fm.B.T + fm.K
    assert r["total_instead"] == pytest.approx(fm.peak(slopes))
    assert r["collision_loss"] == 4
    assert r["translation_derivative_loss"] < 1e-24
    assert r["translation_cycle_loss"] == pytest.approx(0.25**2)
    assert r["translation_full_loss"] == pytest.approx(0.25**2)


def test_reverse_check_sees_the_translation_error():
    def jump(x, t, s):
        return x + (s - t) * fm.K + (s - t).clamp_min(0).square() * fm.number([0.25, 0])

    slope, offset = vmap(lambda c: fm.direct(jump, c, c + fm.K, fm.number(0), fm.number(1)))(fm.POINTS)
    close(fm.loss(slope), fm.number(0.25))
    close(fm.loss(offset), fm.number(0.0625))


def test_equations_311_and_313(results):
    r = results["differential"]
    assert max(r["lmd"], r["emd"]) < 1e-12
    assert all(value > 0 for key, value in r.items() if key not in ("lmd", "emd"))
    # Analytical changes to the two equations for F + b (t-s)^2 (x+k).
    x, t, s = fm.states(2), fm.T, fm.S
    d = (t - s)[:, None]
    offset = 0.125 * d**2 * (x + fm.K)
    dv = fm.K + 2 * t[:, None] * (fm.C @ fm.B.T)
    field_change = vmap(lambda r, z: 2 * r * fm.B @ torch.linalg.solve(fm.EYE + r**2 * fm.B, z))(s, offset)
    expected_l = -0.25 * d * (x + fm.K) - field_change
    expected_e = 0.25 * d * (x + fm.K) + 0.125 * d**2 * dv
    residuals = vmap(lambda *args: fm.differential(fm.make_map(2, 0.125), lambda z, r: fm.field(z, r, 2), *args))
    close(residuals(x, t, s), (expected_l, expected_e))


def test_parameter_gradients(results):
    for name in ("direct", "lmd"):
        r = results["gradients"][name]
        assert abs(r["gradient"] - r["central"]) < 1e-8
        assert abs(r["blocked"] - r["central"]) > 1e-8


def test_equation_323(results):
    x, t, s = fm.states(2), fm.T, fm.S
    calls = []
    exact = fm.make_map(2)

    def teacher(z, a, b):
        calls.append((a, b))
        return exact(z, a, b)

    close(fm.progressive(exact, teacher, x[0], t[0], s[0]), torch.zeros_like(x[0]))
    assert calls == [(1, 0.5), (0.5, 0)]
    residual = vmap(lambda *args: fm.progressive(fm.make_map(2, 1 / 8), exact, *args))(x, t, s)
    error_per_unit = (t - s)[:, None] ** 2 * (x + fm.K)
    close(residual, error_per_unit / 8)
    g = results["gradients"]["progressive"]
    assert g["teacher"] is None
    assert g["student"] == pytest.approx(fm.loss(error_per_unit).item() / 4)


def test_euler_and_composed_maps(results):
    assert max(results["euler_linear"]) < 1e-12
    a, b, c, d = results["euler_curved"]
    assert a > b > c > d > 0
    for p in (1, 2):
        assert results["linear" if p == 1 else "curved"]["wrong_sign"] > 0
        for n in (1, 4, 16, 64):
            x = vmap(lambda c: fm.path(c, 1, p))(fm.POINTS)
            step = vmap(fm.make_map(p), in_dims=(0, None, None))
            for i in range(n):
                x = step(x, 1 - i / n, 1 - (i + 1) / n)
            close(x, fm.POINTS)
