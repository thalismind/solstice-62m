"""Offline CPU checks on the unchanged public 00629.png and its fixed manifest."""

import numpy as np
import pytest
import torch

import traced_seam_profiles as seam


@pytest.fixture(scope="module")
def original():
    item = next(r for r in seam.published() if r["png"] == "00629.png")
    x = seam.pg.load(seam.pg.HERE / item["png"], 32, item["sha256"])
    return x, seam.prepare(x)


def test_traces_and_normal_sampling(original):
    _, (lab, labels, ramp, paths, counts, _) = original
    assert counts["oblique"] and counts["sides"] > counts["single_sides"]
    graphs = seam.ridges(lab[:, 0].double().numpy(), labels, set(labels[ramp.members]))
    assert sum(sum(map(len, g.values())) for g in graphs.values()) == counts["sides"] * 2
    for path in paths:
        patch, vertices = path["patch"], path["vertices"]
        assert all(b in graphs[patch][a] for a, b in zip(vertices, vertices[1:]))
        assert all(len(graphs[patch][p]) == 2 for p in vertices[1:-1])
        assert not path["closed"] or not path["ends"]
        for line in path["stations"]:
            pixels = line["pixels"]
            assert (labels[pixels] == patch).all()
            assert len(pixels) == len(line["offsets"]) + 1
            assert np.all(np.diff(line["offsets"]) > 0)
            assert line["offsets"][line["center"]] == 0
            # Each recorded crossing lands on the indicated common cell side.
            n = np.array(line["normal"])
            origin = np.mean(line["edge"], axis=0)
            for t, p, q in zip(line["offsets"], pixels, pixels[1:]):
                a, b = np.array(divmod(p, 32)), np.array(divmod(q, 32))
                assert abs(a - b).sum() == 1
                point = origin + t * n / np.linalg.norm(n)
                for corner in (a, b):
                    assert np.all(abs(point - corner - 0.5) <= 0.50000001)


def test_unsigned_reversal_and_averaging(original):
    _, (lab, _, _, paths, _, _) = original
    light = lab[:, 0].requires_grad_()
    u = seam.UnsignedProfiles(paths, light)
    assert u.weights.sum().item() == pytest.approx(1.0)
    assert not u.ref.requires_grad and u(light) == 0 and u(-light) == 0
    assert seam.UnsignedProfiles([], light)(light) == 0
    assert any(s.get("gaps") for p in paths for s in p["stations"])
    assert any(p["ends"] for p in paths)


@pytest.mark.parametrize("kind", ["ending", "spacing"])
def test_profile_edit(original, kind):
    x, fields = original
    lab, labels, ramp, paths, counts, probes = fields
    row = next(r.copy() for r in probes if r["kind"] == kind)
    seam.score(x, (*fields[:-1], [row]))
    assert row["U"] > 0 and row["B"] > 0
    if kind == "ending":
        assert row["before"] > 0 and row["after"] == 0
    else:
        assert row["before"] > 0 and row["after"] != row["before"]
    # Rebuild the weighted profile mean without flattened weights and differentiate B directly.
    v = -x
    for p, q in row["copies"]:
        v.flatten(2)[0, :3, p] = -x.flatten(2)[0, :3, q]
    v.requires_grad_()
    pred = seam.pg.lab_flat(-v)

    def station_loss(line):
        idx = line["pixels"]
        return (pred[idx, 0].diff().abs() - lab[idx, 0].diff().abs()).square().mean()

    u = torch.stack(
        [torch.stack([station_loss(line) for line in path["stations"]]).mean() for path in paths]
    ).mean()
    assert row["U"] == pytest.approx(u.item(), rel=1e-4)
    b = (seam.pg.channel_weights(x) * (v + x).square()).mean()
    for arm, loss in [("unsigned", b + u), ("joint", b + (u + ramp(pred - lab)) / 2)]:
        grad = torch.autograd.grad(loss, v, retain_graph=True)[0]
        gain = (grad * (v + x)).sum() / (2 * b)
        assert row[arm + "_gain"] == pytest.approx(gain.item(), rel=1e-4, abs=1.0e-6)
        assert not grad.flatten(2)[:, :, labels != paths[row["path"]]["patch"]].any()
