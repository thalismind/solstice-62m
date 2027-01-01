"""Offline checks on one unmodified public prior and the recorded tables."""

import csv
from statistics import median

import pytest
import torch

import prior_gradients as pg


def rows(name):
    with (pg.HERE / name).open() as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def prior():
    record = next(r for r in rows("prior_subset.csv") if r["png"] == "00629.png")
    return record, pg.load(pg.HERE / record["png"], 32, record["sha256"])


def test_source_guards(prior):
    record, _ = prior
    path = pg.HERE / record["png"]
    with pytest.raises(ValueError, match="SHA256"):
        pg.load(path, 32, "invalid")
    with pytest.raises(ValueError, match="16 x 16"):
        pg.load(path, 16)


def test_padding_alignment(prior):
    record, x = prior
    original, padded = pg.padding(x, record["padding_pixel"])
    assert padded["area"] == original["area"]
    assert padded["J_fixed"] == pytest.approx(4 * original["J_fixed"])
    for w in ("canvas", "occupied"):
        assert padded["J_" + w] == pytest.approx(original["J_" + w])
        assert padded["error_" + w] < 1e-5
    assert not any(mode == "matched" for mode, _ in pg.choose({32: pg.sites(x), 64: []}, "00629"))


def test_peak_response(prior):
    record, x = prior
    fields = pg.layout(x)
    lab, fill, _, graph, local, peaks = fields
    for steps in (graph, local):
        assert steps.weights.sum().item() == pytest.approx(1.0)
        assert all(fill[p] for p in steps.members)
        assert steps(pg.lab_flat(x) - lab) == 0
    probes = [pg.evaluate(x, fields, p, q) for p, q in peaks]
    for row in probes:
        assert row["local_outside"] == 0
        assert row["local_zero"] == (row["patch_pixels"] == 1)
        if row["local_zero"]:
            assert row["local_gain"] == 1 and row["B"] > 0
    saved = next(r for r in rows("ramps.csv") if r["png"] == record["png"])
    for key, value in pg.ramp_stats(probes).items():
        assert value == pytest.approx(float(saved[key]), rel=2e-5)

    # Independent differentiation of the combined objective at a covered peak.
    p, q = next((r["pixel"], r["donor"]) for r in probes if not r["local_zero"])
    row = pg.evaluate(x, fields, p, q)
    v = -x
    v.flatten(2)[0, :3, p] = v.flatten(2)[0, :3, q]
    v.requires_grad_()
    b = (pg.channel_weights(x) * (v + x).square()).mean()
    assert row["B"] == pytest.approx(b.item())
    for arm, steps in [("global", graph), ("local", local)]:
        (grad,) = torch.autograd.grad(b + steps(pg.lab_flat(-v) - lab), v, retain_graph=True)
        direct = (grad * (v + x)).sum() / (2 * b)
        assert row[arm + "_gain"] == pytest.approx(direct.item(), rel=2e-6)


def test_published_coverage():
    subset = rows("prior_subset.csv")
    pads = rows("padding.csv")
    ramps = rows("ramps.csv")
    assert len({r["sha256"] for r in subset}) == len(subset) == 35
    assert [r["png"] for r in ramps] == [r["png"] for r in subset]
    eligible = [r["png"] for r in subset if r["padding_pixel"] != "-"]
    assert len(eligible) == 34 and len(pads) == 68
    for side in ("32", "64"):
        assert [r["png"] for r in pads if r["side"] == side] == eligible
    assert sum(int(r["peaks"]) for r in ramps) == 2024
    assert sum(int(r["local_zero"]) for r in ramps) == 81
    assert sum(int(r["global_spread"]) for r in ramps) == 450
    assert median(float(r["paired_delta"]) for r in ramps) == pytest.approx(-0.475, abs=0.0005)
