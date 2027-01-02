"""Independent checks of the two branches and the patch pairing controls."""

import json
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F
from torch.testing import assert_close

from repa_alignment import alignment, fixture, flow, gradient, marker, pairings, pixels, results, student, target


def test_clean_cell_addresses_and_fill():
    raw, _, _ = fixture()
    x = pixels(raw).requires_grad_()
    y = target(x)
    with pytest.raises(ValueError):
        target(x.reshape(2, 4, 16, 64))
    assert not y.requires_grad
    visible = raw[:, 3:] == 128
    assert_close(x[:, 3:], 2 * visible.double() - 1)
    raw[:, :3] = torch.where(visible, raw[:, :3], 255 - raw[:, :3])
    assert_close(pixels(raw), x)
    native = F.avg_pool2d(x[:, :3], 2).movedim(1, -1)
    assert_close(y[..., :3], native)
    assert_close(y[..., 3], torch.ones_like(y[..., 3]))
    missing = F.avg_pool2d((~visible).double(), 2).movedim(1, -1)
    assert_close(target(x, 1)[..., :3] - native, missing.expand_as(native))
    assert_close(target(x.flip(3)), y.flip(2))


def test_patch_cosine_and_grid_guards():
    p = torch.zeros(2, 16, 16, 2, dtype=torch.double)
    p[..., 0] = 1
    y = p.clone()
    y[0, 0, 0] *= -100
    y[1, 0, 1] = torch.tensor([0, 7])
    assert alignment(p, y).item() == -1 + 3 / 512
    for bad in (y[:1], y[..., :1], y[:, :14, :14], y.flatten(1, 2), y.reshape(2, 8, 32, 2)):
        with pytest.raises(ValueError):
            alignment(p, bad)
    with pytest.raises(ValueError):
        alignment(p[:, :14, :14], y[:, :14, :14])


def test_weighted_velocity_and_gradient_routes():
    raw, noise, time = fixture()
    x = pixels(raw)
    velocity, p, nodes = student(x, noise, time)
    rf = flow(velocity, x, noise)
    mask = (x[:, 3:] > 0).double()
    pad = F.pad(mask, (1, 1, 1, 1))
    edge = F.max_pool2d(pad, 3, 1) + F.max_pool2d(-pad, 3, 1)
    rgb = mask + 0.15 * (1 - mask) + edge / 2
    weights = torch.cat([rgb, rgb, rgb, 1 + edge], 1)
    assert_close(rf, (weights * (velocity + x - noise).square()).mean())
    y = target(x).requires_grad_()
    aux = alignment(p, y)
    assert torch.autograd.grad(aux, y, allow_unused=True, retain_graph=True)[0] is None
    u, v = F.normalize(p, dim=-1), F.normalize(y, dim=-1)
    derivative = ((u * v).sum(-1, keepdim=True) * u - v) / (512 * p.norm(dim=-1, keepdim=True))
    assert_close(gradient(aux, p), derivative, rtol=1e-10, atol=1e-12)
    for name, node in nodes.items():
        a, b, combined = [
            torch.autograd.grad(loss, node, allow_unused=True, retain_graph=True)[0]
            for loss in (rf, aux, rf + 0.5 * aux)
        ]
        assert (a is None) == (name in ("first", "second", "third"))
        assert (b is None) == (name == "decoder")
        assert all(g.norm() > 0 for g in (a, b, combined) if g is not None)
        assert_close(combined, (0 if a is None else a) + (0 if b is None else 0.5 * b))


def test_joint_permutation_and_inverse_controls():
    raw, noise, time = fixture()
    x = pixels(raw)
    y = target(x)
    velocity, p, nodes = student(x, noise, time)
    rf = flow(velocity, x, noise)
    base = alignment(p, y)
    ref = gradient(rf + 0.5 * base, nodes["prefix"])
    for name, permute in pairings().items():
        other = permute(y)
        assert_close(other.mean((0, 1, 2)), y.mean((0, 1, 2)))
        restored = other.roll(-1, 2) if name == "one_cell_roll" else permute(other)
        assert torch.equal(restored, y)
        for correct in (alignment(permute(p), other), alignment(p, restored)):
            assert_close(correct, base)
            assert_close(gradient(rf + 0.5 * correct, nodes["prefix"]), ref)
        if name != "matched":
            assert alignment(y, other) > -1
            wrong = gradient(rf + 0.5 * alignment(p, other), nodes["prefix"])
            assert not torch.allclose(wrong, ref)


def test_marker_support():
    assert torch.equal(marker(8), marker(9))
    moves = results()["marker"]
    for x in ("8", "9"):
        assert moves[x]["gradient_sites"] == []
        assert moves[x]["loss"] == pytest.approx(-1, abs=1e-14)
    assert moves["10"]["gradient_sites"] == [52, 53]
    assert moves["10"]["loss"] == pytest.approx(-1 + 2 * (1 - 1 / math.sqrt(1 + 3 / 16)) / 256, abs=1e-14)


def test_recorded_numbers():
    saved = json.loads(Path(__file__).with_name("results.json").read_text())
    current = results()
    for key in ("rf", "alignment", "total"):
        assert current[key] == pytest.approx(saved[key], abs=1e-3)
    assert current["pairings"].keys() == saved["pairings"].keys()
    for name, row in current["pairings"].items():
        assert row == pytest.approx(saved["pairings"][name], abs=1e-3)
    for name, row in current["marker"].items():
        expected = saved["marker"][name]
        assert row["loss"] == pytest.approx(expected["loss"], abs=1e-12)
        assert row["gradient_sites"] == expected["gradient_sites"]
