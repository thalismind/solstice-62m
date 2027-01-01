"""Rebuild the TeaCache fit, drift, actual work and endpoint reductions with NumPy."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def schedule(xs, threshold):
    ids = [0]
    total = 0.0
    for i, v in enumerate(xs, 1):
        total += v
        if total >= threshold or i == 39:
            ids.append(i)
            total = 0.0
    return ids


def report(root):
    def scaled(x):
        return np.maximum(0, np.polyval(coef, x))

    traces = json.loads((root / "traces.json").read_text())
    rows = list(csv.DictReader((root / "metrics.csv").read_text().splitlines()))
    keys = [(s, p) for s in range(101, 105) for p in json.loads((HERE / "inputs.json").read_text())["evaluation"]]
    assert len(rows) == 320
    train, val = np.split(np.array([traces[f"dense-{s}"]["changes"] for s in range(311, 315)]), 2)
    coef = np.polyfit(train[:, :, 1].ravel(), train[:, :, 2].ravel(), 4)
    assert np.allclose(coef, traces["fit"]["coef"])
    delta = traces["fit"]["delta"]

    pred = scaled(train[:, :, 1])
    opt = min(np.linspace(0, pred.sum(1).max(), 1001), key=lambda d: abs(sum(len(schedule(x, d)) for x in pred) - 22))
    assert np.isclose(delta, opt)
    print("delta", delta, "calibration anchors", [len(schedule(x, delta)) for x in pred])
    target = val[:, :, 2]
    for label, x in [
        ("raw", val[:, :, 0]),
        ("modulated", val[:, :, 1]),
        ("quartic", scaled(val[:, :, 1])),
        ("time-only", np.broadcast_to(train[:, :, 2].mean(0), target.shape)),
    ]:
        print(
            label,
            "r",
            np.corrcoef(x.ravel(), target.ravel())[0, 1],
            "MAE",
            np.mean(np.abs(x - target)),
            "per seed",
            np.abs(x - target).mean(1),
            "r without final",
            np.corrcoef(x[:, :-1].ravel(), target[:, :-1].ravel())[0, 1],
        )
    held = []
    counts = []
    for seed in (313, 314):
        start = len(held)
        trace = traces[f"dense-{seed}"]
        increments = scaled(np.array(trace["changes"])[:, 1])
        ids = schedule(increments, delta)
        for i, last, prediction, actual in trace["drift"]:
            assert last == max(j for j in ids if j < i)
            assert np.isclose(prediction, sum(increments[last:i]))
            if i not in ids:
                held.append([prediction, actual])
        counts.append((sum(x >= delta for _, x in held[start:]), len(held) - start))
    print("at or above threshold / skipped by seed", counts)
    held = np.array(held)
    print(
        "dense replay skipped sites",
        len(held),
        "mean predicted/actual",
        held.mean(0),
        "at or above threshold",
        int((held[:, 1] >= delta).sum()),
        "max",
        held[:, 1].max(),
    )
    for seed in range(101, 105):
        tea = traces[f"tea-{seed}"]
        fixed = traces[f"fixed-{seed}"]
        n = len(tea["indices"])
        assert len(tea["change"]) == 39 and tea["indices"] == schedule(scaled(tea["change"]), delta)
        assert fixed["indices"] == np.rint(np.linspace(0, 39, n)).astype(int).tolist()
        for item in (tea, fixed):
            assert item["blocks"] == dict(encoder=4 * n, core=24 * n, decoder=8 * n, pixel=80)
        print(seed, "anchors", tea["indices"], "avoided blocks", 36 * (40 - n))
    errors = {}
    for arm in ("full", "tea", "fixed", "ta", "short"):
        sub = [r for r in rows if r["arm"] == arm]
        assert len(sub) == 64
        t = np.array([float(x["seconds_per_pack"]) for x in sub]).reshape(4, 16)
        assert [(int(x["seed"]), x["prompt"]) for x in sub] == keys
        assert (t == t[:, :1]).all()
        if arm in ("tea", "fixed"):
            assert all(t[i, 0] == traces[f"{arm}-{seed}"]["seconds"] for i, seed in enumerate(range(101, 105)))
        vals = np.array([[float(x[k]) for k in ["alpha_xor", "rgb_mae", "mse", "isolated"]] for x in sub])
        errors[arm] = vals[:, 2]
        print(
            arm,
            "seconds",
            t[:, 0],
            t.mean(),
            "means",
            vals.mean(0),
            "isolated total",
            int(vals[:, 3].sum()),
            "seed MSE",
            vals[:, 2].reshape(4, 16).mean(1),
        )
    # Paired prompt bootstrap, keeping each prompt's four seeds together as in TACache.
    sample = np.random.default_rng(42).integers(16, size=(10000, 16))
    for arm in ("fixed", "ta", "short"):
        wins = (errors["tea"] < errors[arm]).reshape(4, 16).sum(0)
        print(
            "Tea lower MSE vs", arm, wins.sum(), "/ 64; 95% interval", np.percentile(wins[sample].sum(1), [2.5, 97.5])
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=HERE)
    report(parser.parse_args().folder)
