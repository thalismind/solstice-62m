"""The tables in README.md, from the scores in results/.

    python research/shared-attention/table.py

Each set and seed counts once. Brackets are 95% intervals of the gain over the same seed without sharing: the sets are
resampled with replacement, 20,000 times, and the 2.5th and 97.5th percentiles of the mean are taken.
"""
import json
import random
from pathlib import Path
from statistics import mean

from draw import METHODS

RESULTS = Path(__file__).with_name("results")


def interval(values, draws=20000):
    pick = random.Random(0)
    means = sorted(mean(pick.choices(values, k=len(values))) for _ in range(draws))
    return means[draws * 25 // 1000], means[draws * 975 // 1000]


def main():
    for path in sorted(RESULTS.glob("*.json")):
        scores = json.loads(path.read_text(encoding="utf-8"))
        names = list(scores["same"])
        items = [name for name in names if "views" not in name]
        print(f"\n{path.stem}: {', '.join(names)}; then the mean of the item sets and its gain over the same seed")
        for method, sets in scores.items():
            means = {name: mean(sets[name]) for name in names}
            gain = [means[name] - mean(scores["same"][name]) for name in items]
            print(f"{METHODS[method][0]:30s}" + "  ".join(f"{means[name]:.2f}" for name in names)
                  + f"   {mean(means[name] for name in items):.2f}  " + "{:+.2f} [{:+.2f}, {:+.2f}]".format(mean(gain), *interval(gain)))


if __name__ == "__main__":
    main()
