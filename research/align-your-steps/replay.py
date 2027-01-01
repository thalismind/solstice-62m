"""Replay the saved AYS search and pair each score by design, without the generator."""

import csv
import json
from pathlib import Path

import numpy as np

from ays import fit

ROOT = Path(__file__).resolve().parent
METHODS = ("uniform", "shifted", "fitted", "ays")


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def calls(times):
    return [[t, branch] for t in times for branch in ("C" if t > 0.75001 else "CU")]


def replay_search():
    search = read("search")
    knots = search["knots"]
    cost = np.asarray(search["cost"])
    grids = {name: read(name)["timesteps"] for name in METHODS}
    assert knots == sorted(set([i / 64 for i in range(3, 65)] + grids["fitted"][:-1]))
    points = sorted(knots + [(a + b) / 2 for a, b in zip(knots, knots[1:])])
    assert search["probes"] == calls(points)
    assert cost.shape == (len(knots), len(knots)) and np.isfinite(cost).all()
    grid, trace = fit(knots, cost)
    assert grid == grids["ays"]
    # JSON object keys (the candidate indices) are strings in the saved trace.
    assert json.loads(json.dumps(trace)) == search["trace"]
    for times in grids.values():
        assert times[0] == 1 and times[-1] == 0 and np.all(np.diff(times) < 0)
        assert len(times) == 9 and len(calls(times[:-1])) == 14
    audit = read("audit")
    assert [run["seed"] for run in audit] == read("development")["seeds"]
    assert all(run["calls"] == calls(grid[:-1]) for run in audit)

    totals = {}
    for method in ("fitted", "ays"):
        indices = [knots.index(t) for t in grids[method][:-1]]
        totals[method] = float(sum(cost[a, b] for b, a in zip(indices, indices[1:])))
    return grid, totals


def paired_scores():
    """Each array has columns raw MSE, mask XOR and visible RGB MAE, in prompt order."""
    designs = [row["design"] for row in read("development")["rows"]]
    with (ROOT / "metrics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    scores = {(r["split"], r["method"], r["design"]): [float(r[k]) for k in ("mse", "xor", "mae")] for r in rows}
    assert len(set(designs)) == 32 and len(scores) == len(rows) == 128
    result = {}
    for split, names in [("fit", designs[:16]), ("replay", designs[16:])]:
        result[split] = {m: np.array([scores[split, m, d] for d in names]) for m in METHODS}
    return result


if __name__ == "__main__":
    grid, totals = replay_search()
    print("Grid:", grid)
    print("Positive-time interval costs:", totals)
    for split, data in paired_scores().items():
        print(split, "means (MSE, mask XOR, visible RGB MAE)")
        for method, values in data.items():
            print(method, values.mean(axis=0))
            if method != "ays":
                delta = data["ays"][:, 0] - values[:, 0]
                print(f"  AYS minus {method}: {delta.mean():+.6f} MSE; lower on {(delta < 0).sum()}/{len(delta)}")
