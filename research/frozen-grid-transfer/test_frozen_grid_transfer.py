"""Replay the recorded fit and reductions without weights or network access."""

import json

import numpy as np
import pytest
import torch

from transfer import DEV, F, LABELS, PAGE, bound_grid, fit, improves, mse, solve, subset
from transfer_report import differences, means, metrics


def read(name):
    return json.loads((PAGE / name).read_text())


def test_search_and_budget():
    record = read("search.json")
    losses = {}
    assert len(record["proposals"]) == 33
    for proposal in record["proposals"]:
        grid = proposal["times"]
        assert proposal["calls"] == F.evaluation_count(grid, "euler", False, 4.0)
        assert proposal["feasible"] == (proposal["calls"] == 14)
        if proposal["feasible"]:
            losses[tuple(grid)] = proposal["mse"]
        else:
            assert "mse" not in proposal
    assert len(losses) == 29
    assert fit(lambda grid: losses[tuple(grid)]) == (record["grids"], record["stats"])
    audit = read("audit.json")
    assert audit["packs"] == {"regular": [29, 3], "turbo": [1, 1]}
    assert sum(len(t["trace"]) for t in audit["traces"]) == audit["packed_calls"] == 464
    assert audit["row_calls"] == 32 * 464
    for t in audit["traces"]:
        assert t["seed"] == DEV["seeds"][t["pack"]]
        assert t["trace"] == [
            [v, k] for v in t["times"][:-1] for k in ("CU" if t["model"] == "regular" and v <= 0.75001 else "C")
        ]
    assert improves(audit["scores"]["regular"][1])
    assert not improves(audit["scores"]["turbo"][1])
    assert not improves(dict(uniform=1.0, shifted=2.0, fitted=1.0))


def test_checkpoint_bindings_and_sampler():
    class Toy:
        device = torch.device("cpu")

        def call(self, x, t, group, guidance, sc):
            return torch.zeros_like(x)

    groups = [(torch.ones(32, 1),), (torch.zeros(1, 1),)]
    for model in ("regular", "turbo"):
        toy = Toy()
        toy.guided = model == "turbo"
        toy.self_cond = not toy.guided
        digest = read(f"grids/{model}-uniform.json")["checkpoint_sha256"]
        for label, grid in read("search.json")["grids"].items():
            assert bound_grid(PAGE / "grids", model, label, digest) == grid
            with pytest.raises(ValueError, match="checkpoint"):
                bound_grid(PAGE / "grids", model, label, "wrong")
        raw, _ = solve(toy, groups, 0, grid)
        if not toy.guided:
            reference, _ = solve(toy, groups, 0)
            assert np.array_equal(raw, reference)


def test_paired_scores():
    cases = read("cases.json")
    summary = read("summary.json")
    assert len(cases) == 64 and len(set(r["prompt"] for r in DEV["rows"])) == 32
    for model in ("regular", "turbo"):
        for p, split in enumerate(("fit", "replay")):
            rows = [r for r in cases if r["model"] == model and r["split"] == split]
            assert [(r["design"], r["seed"]) for r in rows] == [
                (r["design"], DEV["seeds"][p]) for r in DEV["rows"][subset(p)]
            ]
            for r in rows:
                check = {k: r[k] for k in LABELS}
                differences(check)
                assert check.items() <= r.items()
            assert means(rows) == summary[model][split]
            for k in LABELS:
                assert summary[model][split][k]["mse"] == pytest.approx(read("audit.json")["scores"][model][p][k])


def test_raw_and_visible_metrics():
    ref = np.zeros((32, 4, 32, 32), np.float32)
    raw = ref.copy()
    raw[16:, 3] = 2
    assert mse(raw, ref, 0) == 0 and mse(raw, ref, 1) == 1
    assert metrics(raw[16], ref[16]) == dict(xor=1024, mae=None, mse=1.0)
