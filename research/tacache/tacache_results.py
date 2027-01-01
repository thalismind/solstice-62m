"""Score matched draws or check the saved scores and call logs without inference."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROMPTS = (HERE / "prompts.txt").read_text().splitlines()
ARMS = ["full", "ta", "reuse", "short"]
SEEDS = range(101, 105)
EXAMPLES = [("pineapple", 103), ("pear", 103), ("bicycle", 103), ("train engine", 104)]


def metrics(raw, image, ref, base):
    alpha, target = image[..., 3] > 0, base[..., 3] > 0
    both = alpha & target
    n = np.lib.stride_tricks.sliding_window_view(np.pad(alpha, 1), (3, 3)).sum((-1, -2))
    delta = np.abs(image[..., :3].astype(float) - base[..., :3])
    return dict(
        alpha_xor=int((alpha != target).sum()),
        blank=int(not alpha.any()),
        isolated=int((alpha & (n == 1)).sum()),
        common=int(both.sum()),
        rgb_mae=float(delta[both].mean()) if both.any() else None,
        mse=float(np.square(raw.astype(float) - ref).mean()),
    )


def measure(out, arrays):
    rows = []
    for seed in SEEDS:
        ref, base = arrays["full", seed]
        for i, prompt in enumerate(PROMPTS):
            for arm in ARMS:
                raw, images = arrays[arm, seed]
                rows.append(dict(prompt=prompt, seed=seed, arm=arm, **metrics(raw[i], images[i], ref[i], base[i])))
    with (out / "sprites.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    sheet = Image.new("RGB", (32 * len(EXAMPLES), 32 * len(ARMS)), "#939393")
    for col, (prompt, seed) in enumerate(EXAMPLES):
        for row, arm in enumerate(ARMS):
            image = Image.fromarray(arrays[arm, seed][1][PROMPTS.index(prompt)])
            sheet.paste(image, (32 * col, 32 * row), image)
    sheet.resize((sheet.width * 5, sheet.height * 5), Image.Resampling.NEAREST).save(out / "comparison.png")


def report(folder):
    table = json.loads((folder / "table.json").read_text())
    records = json.loads((folder / "calls.json").read_text())
    anchors = table["anchors"]
    print("anchors:", anchors)
    times = {a: [] for a in ARMS}
    assert len(records) == 16
    for j, r in enumerate(records):
        i, pos = divmod(j, 4)
        arm = ARMS[(i + pos) % 4]
        assert (r["seed"], r["arm"]) == (SEEDS[i], arm)
        expected = anchors if arm in ("ta", "reuse") else list(range(40 if arm == "full" else len(anchors)))
        assert r["indices"] == expected and r["seconds"] > 0
        times[arm].append(r["seconds"])
    rows = list(csv.DictReader((folder / "sprites.csv").read_text().splitlines()))
    pairs = {(r["prompt"], int(r["seed"]), r["arm"]): r for r in rows}
    assert len(rows) == len(pairs) == 256
    errors = {}
    for arm in ARMS:
        chosen = [pairs[p, s, arm] for p in PROMPTS for s in SEEDS]
        errors[arm] = np.array([float(r["mse"]) for r in chosen]).reshape(16, 4)
        print(
            arm,
            "mean seconds, range, speedup",
            np.mean(times[arm]),
            min(times[arm]),
            max(times[arm]),
            sum(times["full"]) / sum(times[arm]),
        )
        for metric in ["alpha_xor", "rgb_mae", "mse", "isolated", "blank"]:
            values = [float(r[metric]) for r in chosen if r[metric]]
            print(metric, len(values), "mean, median, total", np.mean(values), np.median(values), sum(values))
    # Resample prompts, keeping the four fixed seeds and matched methods together.
    sample = np.random.default_rng(42).integers(16, size=(10000, 16))
    for control in ("reuse", "short"):
        wins = (errors["ta"] < errors[control]).sum(1)
        print("lower MSE than", control, wins.sum(), "95% interval", np.percentile(wins[sample].sum(1), [2.5, 97.5]))


if __name__ == "__main__":
    report(HERE)
