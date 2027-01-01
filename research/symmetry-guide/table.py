"""The table and the intervals in README.md, from results.csv.

    python research/symmetry-guide/table.py

Each prompt's score is the mean of its eight seeds. The 95% interval of a gain resamples the prompts with replacement,
20,000 times, and takes the 2.5th and 97.5th percentiles of the mean.
"""
import csv
import random
from pathlib import Path
from statistics import mean

KNIGHT = "knight in armour, front view, standing, holding a sword"


def read(path=Path(__file__).with_name("results.csv")):
    """{model: {method: {prompt: mean overlap}}}"""
    found = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            prompts = found.setdefault(row["model"], {}).setdefault(row["method"], {})
            prompts.setdefault(row["prompt"], []).append(float(row["overlap with mirror image"]))
    return {m: {k: {p: mean(v) for p, v in ps.items()} for k, ps in methods.items()} for m, methods in found.items()}


def interval(gains, draws=20000):
    pick = random.Random(0)
    means = sorted(mean(pick.choices(gains, k=len(gains))) for _ in range(draws))
    return means[draws * 25 // 1000], means[draws * 975 // 1000]


def main():
    for model, methods in read().items():
        print(f"\n{model:35s}eight objects   knight   gain on the eight objects over no guide")
        base = methods["no guide"]
        objects = [p for p in base if p != KNIGHT]
        for method, scores in methods.items():
            gains = [scores[p] - base[p] for p in objects]
            low, high = interval(gains)
            print(f"{method:35s}{mean(scores[p] for p in objects):13.3f}{scores[KNIGHT]:9.3f}   {mean(gains):+.3f} [{low:+.3f}, {high:+.3f}]")


if __name__ == "__main__":
    main()
