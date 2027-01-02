"""Analytic checks on the records, then independent CPU backward checks on new RGB rows."""

import math
from fractions import Fraction as Q

import torch

import palette_margin as pm


def test_palette_margin_records():
    data = pm.verify()
    active = [r for (_, k, t), r in data.items() if k is not None and t == Q(1, 5) and r["B"]["q"]]
    assert len(active) == 54
    assert all(r["G"] == r["W"] for r in data.values())
    assert all(r["C"]["loss"] == r["K"]["loss"] for r in data.values())
    assert sum(r["C"] != r["K"] for r in data.values()) == 6
    assert sum(r["P"]["total_q"] < 0 for r in active) == 13
    for key, positives in [("G", 30), ("M", 36)]:
        assert sum(r[key]["q"] > 0 for r in active) == positives
        assert all(r[key]["total_q"] > 0 for r in active)
        assert all(r[key]["off_norm"] == 0 for r in data.values())
    assert sum(r["M"]["n"] > 0 and not math.isclose(r["M"]["cosine"], 1) for r in active) == 18
    assert all(r["M"] == r["F"] for r in active)
    assert sum(r["P"]["total_q"] < 0 for (_, k, t), r in data.items() if k == 4 and t == Q(1, 5)) == 2
    assert data["interior-axial", 4, Q(1, 5)]["P"]["q"] == Q(-8, 3)
    assert data["interior-offset", 5, Q(1, 5)]["M"]["q"] == Q(960, 91)
    assert data["tiny--1", None, Q(1, 5)]["F"]["total_q"] == -3
    assert {key[0] for key, r in data.items() if r["F"]["off_norm"]} == {
        "tiny--1",
        "tiny-0",
        "tiny-1",
        "conflict-16",
        "conflict-17",
    }
    assert data["conflict-16", None, Q(1, 5)]["M"]["q"] == Q(832, 293)
    assert data["conflict-17", None, Q(1, 5)]["M"]["q"] == Q(704, 163)
    repeats = [data[name, None, Q(1, 5)] for name in ("aab-10", "baa-10", "ab-10")]
    assert repeats[0]["M"] == repeats[1]["M"] == repeats[2]["M"]
    assert repeats[0]["P"]["gR"] == repeats[1]["P"]["gR"] != repeats[2]["P"]["gR"]
    assert data["interior-offset", 4, Q(1, 5)]["P"]["q"] == 0
    assert data["interior-offset", 4, Q(1, 5)]["P"]["n"] > 0
    for (_, _, t), rows in data.items():
        if t == Q(2, 5):
            assert all(rows[k]["loss"] == 0 and not rows[k]["n"] for k in "PHGWCKMF")


def rgb(x):
    return torch.tensor(x, dtype=torch.float64, device="cpu")


def probe(rivals, error):
    # One row of opaque pixels, teacher velocity nonzero. No gate or global factor.
    teacher = rgb([pm.ZERO, *rivals]) + rgb([3, -2, 5])
    t = 0.25
    target_v = rgb([-4, 8, 12]).expand_as(teacher)
    z = teacher + t * target_v
    v = target_v.clone()
    v[0] -= rgb(error) / t
    student = z - t * v.requires_grad_()
    palette = teacher.unique(dim=0)
    gaps = (teacher[:, None] - palette).square().sum(-1)
    distances = (student[:, None] - palette).square().sum(-1)
    wrong = distances.masked_fill(gaps == 0, torch.inf)
    nearest = distances.amin(-1)
    own = (student - teacher).square().sum(-1)
    anchor = t**2 * (v - target_v).square().sum(-1)
    inside = own < wrong.amin(-1)
    closed = own <= wrong.amin(-1)
    losses = {
        "P": (student[:, None] - teacher).square().sum(-1).amin(-1),
        "G": nearest * inside,
        "W": anchor * inside,
        "C": nearest * closed,
        "K": anchor * closed,
        "M": (own[:, None] - wrong + gaps / 2).amax(-1).relu(),
        "F": (own - wrong.amin(-1) + 192).relu(),
    }
    half = {k: torch.autograd.grad(loss.sum(), v, retain_graph=True)[0] / (-2 * t) for k, loss in losses.items()}
    for i, colour in enumerate([pm.ZERO, *rivals]):
        offsets = [pm.sub(c, colour) for c in [pm.ZERO, *rivals]]
        predicted = pm.pixel(error if i == 0 else pm.ZERO, offsets)
        for k in losses:
            value, vector = predicted[k]
            assert losses[k][i].item() == float(value)
            torch.testing.assert_close(half[k][i], rgb(list(map(float, vector))), rtol=0, atol=1e-13)
    return {k: val[0].item() for k, val in losses.items()}, half


def test_palette_margin_mask_jump_and_duplicate_tie():
    c = (12, 0, 0)
    rivals = [c, pm.ZERO, c, pm.ZERO]  # Three own, two rival. P weights pixels, C weights colours.
    left, _ = probe(rivals, (Q(95, 16), 2, 0))
    middle, g = probe(rivals, (6, 2, 0))
    right, _ = probe(rivals, (Q(97, 16), 2, 0))
    assert left["G"] > 39 and middle["G"] == right["G"] == 0
    assert middle["C"] == middle["K"] == 40
    assert not g["G"].any()
    torch.testing.assert_close(g["P"][0], rgb([1.2, 2, 0]))
    assert g["C"][0].tolist() == [0, 2, 0] and g["K"][0].tolist() == [6, 2, 0]


def test_palette_margin_hinge_and_tangent():
    c = (12, 0, 0)
    at, g = probe([c], (3, -5, 0))
    assert at["M"] == 0 and not g["M"].any()
    for e in [(Q(49, 16), -5, 0), (9, 4, 1), c]:
        values, g = probe([c], e)
        assert values["M"] > 0 and torch.equal(g["M"][0], rgb(c))
    assert not g["P"].any() and not g["G"].any()  # At the exact wrong colour.
    h = Q(1, 256)
    for i in range(3):
        delta = tuple(h if j == i else 0 for j in range(3))
        plus = probe([c], pm.add((9, 4, 1), delta))[0]["M"]
        minus = probe([c], pm.sub((9, 4, 1), delta))[0]["M"]
        assert (plus - minus) / float(2 * h) == 2 * c[i]


def test_palette_margin_competing_faces():
    a, b = (4, 0, 0), (-8, 8, 0)
    e = (3, 8, 2)
    initial, g = probe([a, b], e)
    normal = g["M"][0]
    assert normal.tolist() == [-2, 4, 0]
    assert (normal @ rgb(e)) > 0 and (normal @ rgb(a)) < 0
    moved = pm.sub(e, pm.mul((-2, 4, 0), Q(1, 32)))
    assert pm.sq(moved) < pm.sq(e) and probe([a, b], moved)[0]["M"] > initial["M"]
    for rivals in ([a, b], [b, a, a]):
        _, g = probe(rivals, (3, 9, 2))
        assert torch.equal(g["M"][0], rgb(b))


def test_palette_margin_fixed_spill():
    for e in (pm.ZERO, (-2, 1, 0)):
        _, g = probe([(2, 0, 0)], e)
        assert not g["M"].any()
        assert g["F"].tolist() == [[2, 0, 0], [-2, 0, 0]]
    assert g["F"][0] @ rgb(e) < 0
