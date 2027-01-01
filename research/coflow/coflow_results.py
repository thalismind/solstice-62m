"""Reconstruct fixed and assigned scores from measured rows. No model required."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from feasibility import crossover

ROOT = Path(__file__).resolve().parent


def summarize(folder=ROOT):
    def read(name):
        return json.loads((folder / name).read_text())

    manifest = json.loads((ROOT / "inputs.json").read_text())
    seeds, prompts, steps = (manifest[k] for k in ("seeds", "prompts", "steps"))
    values = {k: np.full((4, 16, 3), np.nan) for k in ("variation", "reward", "mse", "alpha_xor", "rgb_mae")}
    with (folder / "metrics.csv").open() as f:
        for row in csv.DictReader(f):
            i, j, k = seeds.index(int(row["seed"])), int(row["index"]), steps.index(int(row["steps"]))
            assert row["prompt"] == prompts[j] and np.isnan(values["mse"][i, j, k])
            for field, arr in values.items():
                arr[i, j, k] = float(row[field])
    assert all(np.isfinite(arr).all() for arr in values.values())
    np.testing.assert_array_equal(values["reward"], np.maximum(0.0, 1.0 - values["variation"] - np.array(steps) / 20))
    print("Zero rewards per arm:", (values["reward"] == 0).sum((0, 1)))
    for field, arr in values.items():
        print(field, "overall", arr.mean((0, 1)), "replay", arr[2:].mean((0, 1)))
    # Paired prompt bootstrap, conditional on these two shared replay noises and frozen choices.
    rng = np.random.default_rng(261003202)
    for metric, sign in [("reward", 1), ("mse", -1)]:
        utility = sign * values[metric]
        result = crossover(utility)
        frozen = read("choices.json")[metric]
        assert all(result[k] == v for k, v in frozen.items())
        print(metric, result)
        fit, replay = utility[:2].mean(0), utility[2:].mean(0)
        for label, a in [("fit", fit), ("replay", replay)]:
            print(
                label,
                "choices",
                np.bincount(a.argmax(1), minlength=3),
                "top ties",
                ((a == a.max(1, keepdims=True)).sum(1) > 1).sum(),
                "best fixed steps",
                steps[a.mean(0).argmax()],
            )
        print(
            "same best action",
            (fit.argmax(1) == replay.argmax(1)).sum(),
            "replay strict 10 over 20",
            [p for p, a in zip(prompts, replay) if a[0] > a[2]],
        )
        for mode, control in [("lookup", result["fixed_index"]), ("balanced", 1)]:
            ids = result[mode + "_indices"]
            scores = values[metric][2:, np.arange(16), ids]
            reference = values[metric][2:, :, control]
            delta = scores - reference
            # Resample within the chosen action to preserve the exact work budget.
            strata = [np.flatnonzero(np.array(ids) == k) for k in sorted(set(ids))]
            samples = np.column_stack([rng.choice(g, (10000, len(g))) for g in strata])
            band = np.quantile(delta.mean(0)[samples].mean(1), [0.025, 0.975])
            print(
                mode,
                "steps",
                np.mean(np.array(steps)[ids]),
                "mean",
                scores.mean(),
                "by seed",
                scores.mean(1),
                "vs fixed",
                reference.mean(1),
                "difference",
                delta.mean(),
                "prompt interval",
                band,
            )
            if mode == "balanced":
                for parity in (0, 1):
                    split = 2 * ((np.arange(16) + parity) % 2)
                    print("parity", parity, "replay", values[metric][2:, np.arange(16), split].mean())
    times = {}
    for r in read("timing.json"):
        n, idx = r["steps"], r["ids"]
        assert idx == list(range(16) if n == 15 else range(idx[0], 16, 2))
        assert len(r["times"]) == n and r["rows"] == n * len(idx)
        assert r["name"] == f"{r['seed']}-{n}-{idx[0]}" and r["name"] not in times
        times[r["name"]] = r["seconds"]
    assert len(times) == 20
    elapsed = np.array(
        [
            [times[f"{s}-15-0"], times[f"{s}-10-0"] + times[f"{s}-20-1"], times[f"{s}-10-1"] + times[f"{s}-20-0"]]
            for s in seeds
        ]
    )
    print("fixed, even short, odd short", elapsed, "means", elapsed.mean(0))
    print("split mean", elapsed[:, 1:].mean(), "ratio", elapsed[:, 1:].mean() / elapsed[:, 0].mean())


if __name__ == "__main__":
    summarize(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
