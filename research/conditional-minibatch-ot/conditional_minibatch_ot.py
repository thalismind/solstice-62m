"""Exact scalar source probabilities for one uniformly selected target occurrence."""

import json
from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb

TARGETS = (-7, 1, -5, 3, -1, 7, -3, 5)
LABELS = ("Ao", "Bo", "Ai", "Bi") * 2
NOISE = (-1, 0, 1)
ROWS = range(len(TARGETS))
DENOMINATOR = 3 ** len(ROWS)
LAYOUTS = {
    "mixed": "01234567",
    "one_coarse": "0246/1357",
    "one_per_exact": "0123/4567",
    "mixed_pairs": "01/23/45/67",
    "exact_pairs": "04/15/26/37",
    "singletons": "0/1/2/3/4/5/6/7",
}
KEYS = {
    "independent": ROWS,
    "global": ("*",) * len(ROWS),
    "coarse": tuple(c[0] for c in LABELS),
    "exact": LABELS,
}


def groups(rows, keys):
    return {key: [i for i in rows if keys[i] == key] for key in {keys[i] for i in rows}}


def sorted_counts(n):
    """Collapse all ordered draws with the same two cut positions into one case."""
    counts = [[0, 0, 0] for _ in range(n)]
    for a, b in combinations_with_replacement(range(n + 1), 2):
        # a negatives, b-a zeros, n-b positives. Other blocks are unrestricted.
        ways = comb(n, b) * comb(b, a) * 3 ** (len(ROWS) - n)
        for rank in range(n):
            atom = (rank >= a) + (rank >= b)
            counts[rank][atom] += ways
    return counts


def distribution(counts, rows):
    return [Fraction(sum(counts[i][j] for i in rows), DENOMINATOR * len(rows)) for j in range(3)]


def tv(counts, rows):
    return sum(abs(p - Fraction(1, 3)) for p in distribution(counts, rows)) / 2


def measure(batches, keys):
    counts = [None] * len(ROWS)
    for batch in batches:
        for block in groups(batch, keys).values():
            for i, hist in zip(sorted(block, key=TARGETS.__getitem__), sorted_counts(len(block)), strict=True):
                counts[i] = hist

    def label_tv(labels):
        return sum(len(g) * tv(counts, g) for g in groups(ROWS, labels).values()) / len(ROWS)

    cost = sum(
        k * (x - z) ** 2 for x, hist in zip(TARGETS, counts, strict=True) for k, z in zip(hist, NOISE, strict=True)
    )
    return {
        "row_counts": counts,
        "cost": str(Fraction(cost, DENOMINATOR * len(ROWS))),
        "pooled_tv": str(tv(counts, ROWS)),
        "coarse_tv": str(label_tv(KEYS["coarse"])),
        "exact_tv": str(label_tv(LABELS)),
        "max_exact_in_batch_tv": str(max(tv(counts, g) for b in batches for g in groups(b, LABELS).values())),
    }


def results():
    layouts = {}
    for name, spec in LAYOUTS.items():
        batches = [list(map(int, part)) for part in spec.split("/")]
        layouts[name] = {arm: measure(batches, key) for arm, key in KEYS.items()}
    return dict(
        targets=list(TARGETS),
        labels=list(LABELS),
        noise=list(NOISE),
        denominator=DENOMINATOR,
        batches=LAYOUTS,
        layouts=layouts,
    )


def gaussian_pair_cdfs(u):
    """u = standard Gaussian CDF at the threshold. Return CDFs of min, max."""
    return 1 - (1 - u) ** 2, u**2


if __name__ == "__main__":
    print(json.dumps(results(), indent=2))
