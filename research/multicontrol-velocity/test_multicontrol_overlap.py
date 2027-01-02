"""Compare the saved examples, exact joint conditioning, and the floating-point mixer."""

import csv
from fractions import Fraction as F
from pathlib import Path

import pytest
import torch
from multicontrol_overlap import CASES, TIMES, rows, singular
from multicontrol_velocity import implied_endpoints, mixed_velocity


@pytest.fixture(scope="module")
def cases():
    with Path(__file__).with_name("cases.csv").open(newline="") as f:
        return {(r["case"], F(r["t"])): r for r in csv.DictReader(f)}


def test_exact_replay():
    with Path(__file__).with_name("cases.csv").open(newline="") as f:
        saved = list(csv.DictReader(f))
    assert len(saved) == len(CASES) * len(TIMES) == 120
    for row, expected in zip(rows(), saved, strict=True):
        assert {k: str(v) for k, v in row.items()} == {k: v for k, v in expected.items() if v != ""}


def test_hard_and_impossible_reports():
    singular()


def test_clean_changes_are_not_velocity_changes(cases):
    t = F(1, 2)
    r = cases["note", t]
    base = F(r["base"])
    dv = [F(r[k]) - base for k in ("sum_deltas", "joint")]
    assert dv == [-F(2, 27), -F(16, 31)]
    assert [-t * value for value in dv] == [F(1, 27), F(8, 31)]
    assert [F(r[k]) for k in ("w1", "w2")] == [F(27, 31), F(6, 31)]
    below = cases["note", F(1, 100)]
    assert F(below["returned_if_raw_clean"]) == F(below["joint"]) / 5 == -F(748, 9831)


def test_same_singles_different_joints(cases):
    for name, joint, variance in [("repeat", "-4/3", "2/3"), ("shared", "-8/7", "6/7"), ("copy", "-1", "1")]:
        r = cases[name, F(1, 2)]
        assert (r["base"], r["first"], r["second"]) == ("0", "-1", "-1")
        assert (r["sum_deltas"], r["average"], r["precision_mix"]) == ("-2", "-1", "-4/3")
        assert (r["joint"], r["joint_cov"]) == (joint, variance)


@pytest.mark.parametrize("time", TIMES)
@pytest.mark.parametrize("schedule", ["full", "quadratic"])
def test_gaussian_gains_with_cfg(cases, time, schedule):
    row = cases["note", time]
    t = float(time)
    weights = [float(F(row[k])) for k in ("w1", "w2")]
    # Reflect the second example. Empty text adds a fixed offset to all three velocities.
    sign = torch.tensor([1.0, -1.0], dtype=torch.float64, device="cpu")
    x, history = 0.3 * sign, 0.125 * sign
    fields = {i: float(F(row[k])) * sign for i, k in zip((None, 0, 1), ("base", "first", "second"), strict=True)}
    log = []

    def predict(state, time, arm, g, sc, index):
        assert state is x and time == t and sc is history and g == 3
        log.append((arm, index))
        return fields[index] + (0 if arm == "positive" else history)

    y = mixed_velocity(predict, x, t, weights, guidance=3, schedule=schedule, sc=history)
    cfg = t <= 0.75001
    scale = t * t if schedule == "quadratic" else 1
    expected = scale * float(F(row["joint"])) * sign + (1 - scale) * fields[None]
    if cfg:
        expected -= 2 * history
    arms = ("positive", "empty") if cfg else ("positive",)
    assert log == [(arm, i) for arm in arms for i in ((None, 0, 1) if scale else (None,))]
    clean, noise = implied_endpoints(x, t, y)
    for result in (y, noise - clean):
        torch.testing.assert_close(result, expected, rtol=0, atol=1e-12)


def test_no_scalar_per_map_recovers_mixed_axes(cases):
    # First coordinate from 'silent', second from 'axes'. Only map 2 changes the mean.
    def pair(k):
        return torch.tensor(
            [float(F(cases[c, F(1, 2)][k].split(";")[-1])) for c in ("silent", "axes")],
            device="cpu",
            dtype=torch.float64,
        )

    fields = {None: pair("base"), 0: pair("first"), 1: pair("second")}
    target = pair("joint")
    assert torch.equal(fields[None], fields[0])
    ratio = (target - fields[None]) / (fields[1] - fields[None])
    assert ratio.tolist() == [2 / 3, 1]
    for gains in ([1, 1], [0.5, 0.5], [2 / 3, 2 / 3]):
        y = mixed_velocity(lambda *args: fields[args[-1]], torch.zeros_like(target), 0.5, gains)
        assert not torch.allclose(y, target)
