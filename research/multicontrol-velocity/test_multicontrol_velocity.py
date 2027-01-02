"""Synthetic CPU checks; no sampler, model, checkpoint or data imports."""

import pytest
import torch
from multicontrol_velocity import implied_endpoints, mixed_velocity

# Two rows of small RGBA fields. Each entry is a different signed multiple of 1/16.
FIELD = torch.arange(-16, 16, device="cpu", dtype=torch.float64).reshape(2, 4, 2, 2) / 16
X = FIELD.flip(-1)
SC = -X
VALUES = {"positive": {None: 2, 0: 5, 1: 10}, "empty": {None: -1, 0: 1, 1: 3}}


@pytest.fixture
def calls():
    return []


@pytest.fixture
def predict(calls):
    def lookup(x, t, arm, guidance, sc, index):
        calls.append((arm, index, x, t, guidance, sc))
        return VALUES[arm][index] * FIELD

    return lookup


@pytest.mark.parametrize(
    "weights, expected, indices",
    [
        ([], 2, [None]),
        ([0, 0], 2, [None]),
        ([1], 5, [None, 0]),
        ([0, 1], 10, [None, 1]),
        ([1, 1], 13, [None, 0, 1]),  # 5 + 10 - 2, not the sum or average
        ([0.5, 1], 11.5, [None, 0, 1]),
    ],
)
def test_full_weights(predict, calls, weights, expected, indices):
    v = mixed_velocity(predict, X, 0.5, weights)
    assert torch.equal(v, expected * FIELD)
    assert [(arm, i) for arm, i, *_ in calls] == [("positive", i) for i in indices]


@pytest.mark.parametrize("t", [1.0, 0.5, 0.375, 0.0])
@pytest.mark.parametrize("weights, joint", [([1], 5), ([1, 1], 13), ([0.5, 1], 11.5)])
def test_quadratic_interpolates_joint_with_base(predict, calls, t, weights, joint):
    v = mixed_velocity(predict, X, t, weights, schedule="quadratic")
    assert torch.equal(v, (t**2 * joint + (1 - t**2) * 2) * FIELD)
    assert len(calls) == 1 + (len(weights) if t else 0)


def test_cfg_uses_both_controls_and_one_base_per_arm_per_evaluation(predict, calls):
    # Independent order: guide each of base, first singleton and second singleton, then mix.
    base, first, second = -1 + 4 * (2 + 1), 1 + 4 * (5 - 1), 3 + 4 * (10 - 3)
    expected = (0.5 * first + second - 0.5 * base) * FIELD
    for state, history in [(X, None), (X + 1, SC)]:  # same time, new solver evaluation
        calls.clear()
        v = mixed_velocity(predict, state, 0.5, [0.5, 1], guidance=4, sc=history)
        assert torch.equal(v, expected)
        assert [(a, i) for a, i, *_ in calls] == [(a, i) for a in VALUES for i in (None, 0, 1)]
        for _, _, x, t, g, sc in calls:
            assert x is state and sc is history and t == 0.5 and g == 4


@pytest.mark.parametrize(
    "t, guidance, distilled, expected",
    [(0.75001, 4, False, 37), (0.75002, 4, False, 13), (0.5, 1, False, 13), (0.5, 4, True, 13)],
)
def test_cfg_gate_and_distilled_guidance(predict, calls, t, guidance, distilled, expected):
    v = mixed_velocity(predict, X, t, [1, 1], guidance=guidance, distilled=distilled)
    assert torch.equal(v, expected * FIELD)
    arms = ["positive", "empty"] if expected == 37 else ["positive"]
    assert [(a, g) for a, _, _, _, g, _ in calls] == [(a, guidance) for a in arms for _ in range(3)]


@pytest.mark.parametrize("t, expected, count", [(0.5, 17.5, 6), (0.0, 11, 2)])
def test_quadratic_cfg_fades_to_guided_no_map(predict, calls, t, expected, count):
    v = mixed_velocity(predict, X, t, [1, 1], schedule="quadratic", guidance=4)
    assert torch.equal(v, expected * FIELD)
    assert len(calls) == count


@pytest.mark.parametrize("t", [1.0, 0.5, 0.01, 0.0])
def test_implied_endpoints_commute_with_full_mix(predict, t):
    v = mixed_velocity(predict, X, t, [1, 1])
    clean, noise = implied_endpoints(X, t, v)
    b, first, second = (k * FIELD for k in (2, 5, 10))
    torch.testing.assert_close(clean, (X - t * first) + (X - t * second) - (X - t * b))
    torch.testing.assert_close(noise, (X + (1 - t) * first) + (X + (1 - t) * second) - (X + (1 - t) * b))
    torch.testing.assert_close(noise - clean, v)
    torch.testing.assert_close((1 - t) * clean + t * noise, X)
    torch.testing.assert_close(X + (0 - t) * v, clean)  # reverse Euler step to zero


@pytest.mark.parametrize(
    "steps, heun, distilled, evaluations, bases, backbones, branches",
    [(20, False, True, 20, 20, 60, 40), (20, False, False, 20, 35, 105, 70), (30, True, False, 59, 103, 309, 206)],
)
def test_two_map_logical_cost(predict, calls, steps, heun, distilled, evaluations, bases, backbones, branches):
    # Only the evaluation times matter here; no trajectory is generated.
    times = [i / steps for i in range(steps, 0, -1)]
    if heun:
        times += times[1:]  # a corrector at every next time except zero
    for t in times:
        mixed_velocity(predict, X, t, [1, 1], guidance=4, distilled=distilled)
    assert len(times) == evaluations
    assert len(calls) == backbones
    assert sum(i is None for _, i, *_ in calls) == bases
    assert sum(i is not None for _, i, *_ in calls) == branches


def test_reject_bad_inputs_before_prediction_and_broadcasting(predict, calls):
    with pytest.raises(ValueError):
        mixed_velocity(predict, X, -0.1, [1])
    with pytest.raises(ValueError):
        mixed_velocity(predict, X, 0.5, [float("nan")])
    with pytest.raises(ValueError):
        mixed_velocity(predict, X, 0.5, [1], schedule="linear")
    assert not calls
    with pytest.raises(ValueError, match="shape"):
        mixed_velocity(lambda *_: FIELD[0], X, 0.5, [1])
