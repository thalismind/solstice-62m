"""Verify the frozen path and report paired endpoint comparisons without a model."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from bellman import shortest_path

ROOT = Path(__file__).parent


def read(file):
    return json.loads((ROOT / file).read_text())


def verify():
    plan, grid, calls = map(read, ("inputs.json", "grid.json", "calls.json"))
    assert plan["steps"] == 10 and plan["seeds"] == [101, 102, 103, 104]
    assert len(plan["prompts"]) == len(set(plan["prompts"])) == 16
    with np.load(ROOT / "costs.npz") as z:
        edges, packs = z["edges"], z["packs"]
    assert packs.shape == (4, 41, 41) and np.array_equal(edges, packs.mean(axis=0))
    path, value = shortest_path(edges, 10)
    uniform = list(range(0, 41, 4))
    assert grid["path"] == path and grid["uniform"] == uniform and value == grid["cost"]
    assert grid["grid"] == [grid["times"][i] for i in path]
    assert grid["grid_sha256"] == hashlib.sha256(np.array(grid["grid"], dtype="<f4").tobytes()).hexdigest()
    base = sum(edges[i, j] for i, j in zip(uniform, uniform[1:]))
    assert base == grid["uniform_cost"]
    print("path", path, "local cost uniform/boss", base, value, "reduction", 1 - value / base)
    expected = [(seed, list(range(parity, 16, 2))) for seed in plan["seeds"] for parity in (0, 1)]
    assert sorted((c["seed"], c["ids"]) for c in calls) == expected
    for c in calls:
        assert c["entries"] == [8] * 10 and c["times"] == grid["grid"][:-1]
    print(
        "BOSS batch forwards",
        sum(len(c["entries"]) for c in calls),
        "row evaluations",
        sum(sum(c["entries"]) for c in calls),
    )
    fields = ("mse", "alpha_xor", "rgb_mae")
    scores = np.full((2, 4, 16, 3), np.nan)
    with (ROOT / "metrics.csv").open() as f:
        for r in csv.DictReader(f):
            a = ["uniform", "boss"].index(r["method"])
            i, j = plan["seeds"].index(int(r["seed"])), int(r["index"])
            assert 0 <= j < 16 and r["prompt"] == plan["prompts"][j] and np.isnan(scores[a, i, j]).all()
            scores[a, i, j] = [float(r[k]) for k in fields]
    assert np.isfinite(scores).all()
    return plan["seeds"], scores


def main():
    seed_ids, scores = verify()
    delta = scores[1] - scores[0]
    print("overall uniform, boss (mse, alpha_xor, rgb_mae)", scores.mean((1, 2)))
    for seed, values in zip(seed_ids, scores.mean(2).transpose(1, 0, 2)):
        print(seed, values.tolist())
    print("BOSS lower / tied / higher", (delta < 0).sum((0, 1)), (delta == 0).sum((0, 1)), (delta > 0).sum((0, 1)))
    rng = np.random.default_rng(231216414)
    seeds = rng.integers(4, size=(10000, 4, 1))
    prompts = rng.integers(16, size=(10000, 1, 16))
    draws = delta[seeds, prompts].mean((1, 2))
    print(
        "paired mean delta", delta.mean((0, 1)), "crossed percentile range", np.quantile(draws, [0.025, 0.975], axis=0)
    )
    lower = (delta[seeds, prompts, 0] < 0).mean((1, 2))
    print("fraction lower MSE, crossed percentile range", np.quantile(lower, [0.025, 0.975]))
    print("MSE reduction", 1 - scores[1, :, :, 0].mean() / scores[0, :, :, 0].mean())


if __name__ == "__main__":
    main()
