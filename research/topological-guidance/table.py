"""The tables and the intervals in README.md, from results.csv and eye.csv.

    python research/topological-guidance/table.py

results.csv has a line for each prompt and method. `right` holds a group of digits for every group of seeds, a digit for
every sprite: 1 where the count is right. In the Turbo test a group costs 60 model runs, which is three sprites without
guidance or two with it. Group g starts at seed 600000 + 3g. The 95% intervals resample the prompts, then the groups of
each, 10,000 times. eye.csv has the sprites that were marked with the method hidden.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SUBJECTS = {"Rings and mugs": ("ring", "mug"), "Scissors": ("scissors",), "Chains": ("chain",), "Separate coins": ("coins",),
            "Counting by colour": ("colour",), "**The last four together**": ("scissors", "chain", "coins", "colour")}


def read():
    """{(model, method): {(subject, prompt): right [groups, sprites in a group]}}"""
    out = defaultdict(dict)
    with open(HERE / "results.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[r["model"], r["method"]][r["subject"], r["prompt"]] = np.array([[int(c) for c in g] for g in r["right"].split()])
    return out


def marks():
    """{(subject, prompt): {method: [bad or not]}}"""
    out = defaultdict(lambda: {"none": [], "guided": []})
    with open(HERE / "eye.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[r["subject"], r["prompt"]][r["method"]].append(int(r["bad"]))
    return out


def interval(gains, draws=10000, seed=0):
    """Percent points: the mean of gains [prompts, groups], and its 95% interval."""
    pick, means = np.random.default_rng(seed), []
    for _ in range(draws):
        p, g = pick.integers(len(gains), size=len(gains)), pick.integers(gains.shape[1], size=gains.shape)
        means.append(gains[p[:, None], g].mean())
    low, high = np.percentile(means, [2.5, 97.5])
    return f"{100 * gains.mean():+.0f} [{100 * low:+.0f}, {100 * high:+.0f}]"


def stack(data, subjects, other):
    return np.stack([v for k, v in data.items() if k[0] in subjects and k in other])


def equal_cost(data):
    """Turbo: right sprites, and groups of 60 model runs with at least one."""
    plain, guided = data["turbo", "none"], data["turbo", "guided"]
    for name, subjects in SUBJECTS.items():
        a, b = stack(plain, subjects, guided), stack(guided, subjects, plain)
        one, two = a.any(2), b.any(2)
        yield (f"| {name} | {100 * a.mean():.0f}% | {100 * b.mean():.0f}% | {100 * one.mean():.0f}% | {100 * two.mean():.0f}% "
               f"| {interval(two.astype(float) - one)} |")


def sprite_by_sprite(data, model, method):
    """Right sprites from the same seeds."""
    plain, other = data[model, "none"], data[model, method]
    for name, subjects in SUBJECTS.items():
        if any(k[0] in subjects for k in other):
            a, b = stack(plain, subjects, other), stack(other, subjects, plain)
            a = a[..., :b.shape[2]]
            yield f"| {name} | {100 * a.mean():.0f}% | {100 * b.mean():.0f}% | {interval((b - a).mean(2))} |"


def by_prompt(data):
    seen = marks()
    for k, a in data["turbo", "none"].items():
        b, m = data["turbo", "guided"][k], seen[k]
        bad = " | ".join(f"{sum(m[n])} of {len(m[n])}" if m[n] else "none to mark" for n in ("none", "guided"))
        yield f"| {k[1]} | {100 * a.mean():.0f}% | {100 * b.mean():.0f}% | {bad} |"


def by_eye():
    """Sprites marked bad among those with the right count, and the difference with its interval over prompts."""
    rows = list(marks().values())
    n = np.array([[sum(r[m]), len(r[m])] for r in rows for m in ("none", "guided")], dtype=float).reshape(-1, 2, 2)

    def gain(x):
        s = x.sum(0)
        return 100 * (s[1, 0] / s[1, 1] - s[0, 0] / s[0, 1])
    pick = np.random.default_rng(0)
    low, high = np.percentile([gain(n[pick.integers(len(n), size=len(n))]) for _ in range(10000)], [2.5, 97.5])
    (a, b), (c, d) = n.sum(0)
    return f"{c:.0f} of {d:.0f} with guidance and {a:.0f} of {b:.0f} without, a difference of {gain(n):+.0f} points [{low:+.0f}, {high:+.0f}]"


def main():
    data = read()
    print("\n".join(["Turbo 20-step, equal cost", *equal_cost(data), "", "By prompt", *by_prompt(data), "", "Marked bad: " + by_eye()]))
    for model, method in data:
        if method != "none":
            print("\n".join(["", f"{model}, {method}, the same seeds", *sprite_by_sprite(data, model, method)]))


if __name__ == "__main__":
    main()
