"""One independent output step per setting. RGB coordinates relative to T, in units of 1/128."""

import csv
import sys
from collections import Counter
from decimal import Decimal as D
from itertools import product


COLOURS = {"T": (0, 0, 0), "a": (8, 0, 0), "b": (-16, 16, 0)}
WEIGHTS = {"interior": D(1), "outline": D("2.5"), "diagonal": D("1.5"), "background": D(".15")}
XS = (0, 2, 3.5, 3.96875, 4, 4.03125, 5, 6)
RS = (-6, -0.5, 0, 0.5, 1, 3, 6, 10)
DENOMINATORS = (4096, 2048, 512, 256, 128, 64, 32, 16, 8)


def error(x, r):
    return D(x), 3 * D(x) / 2 + 7 + D(r), D(1)


def squared(v):
    return sum(u * u for u in v)


def distances(e):
    return {k: squared([u - v for u, v in zip(e, c)]) for k, c in COLOURS.items()}


def nearest(e):
    d = distances(e)
    return "".join(k for k in d if d[k] == min(d.values()))


def centre(keys):
    # For P each of the three swatches occurs nine times, so multiplicities cancel.
    return tuple(D(sum(COLOURS[k][j] for k in keys)) / len(keys) for j in range(3))


def directions(e, weight):
    """Total F in e' = e - h F at t = .2. Only this pixel has a residual."""
    d = distances(e)
    scores = {k: d["T"] - d[k] + D(squared(COLOURS[k])) / 2 for k in ("a", "b")}
    peak = max(scores.values())
    normal = centre([k for k in scores if scores[k] == peak]) if peak > 0 else COLOURS["T"]
    margin = tuple(weight * u + 8 * v for u, v in zip(e, normal))
    rgb = tuple((weight + 8) * u for u in e)
    ratio = (squared(margin) / squared(rgb)).sqrt()
    palette = tuple(u - 8 * v for u, v in zip(rgb, centre(nearest(e))))
    return {"M": margin, "matched": tuple(ratio * u for u in rgb), "RGB": rgb, "P": palette}


def step(e, f, denominator):
    return tuple(u - v / denominator for u, v in zip(e, f))


def counts():
    rows = {n: Counter() for n in DENOMINATORS}
    for x, r, weight in product(XS, RS, WEIGHTS.values()):
        e = error(x, r)
        start = nearest(e)
        wrong = start in ("a", "b")
        fields = directions(e, weight)
        for n, row in rows.items():
            post = {k: step(e, f, n) for k, f in fields.items()}
            end = {k: nearest(p) for k, p in post.items()}
            row["start_T"] += start == "T"
            row["start_wrong"] += wrong
            row["start_tie"] += len(start) > 1
            for arm, label in end.items():
                row[arm + "_evict"] += start == "T" and label in ("a", "b")
                row[arm + "_fix"] += wrong and label == "T"
            m, control = end["M"], end["matched"]
            short = squared(fields["M"]) < n * n * squared(e)
            row["short_improving_evictions"] += (
                start == "T" and m in ("a", "b") and short and squared(post["M"]) < squared(e)
            )
            row["both_fix"] += wrong and m == control == "T"
            row["M_only"] += wrong and m == "T" and control in ("a", "b")
            row["matched_only"] += wrong and control == "T" and m in ("a", "b")
            row["matched_fix_M_tie"] += wrong and control == "T" and len(m) > 1
    return rows


if __name__ == "__main__":
    result = counts()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["inverse_h", *next(iter(result.values()))])
    for n, row in result.items():
        writer.writerow([n, *row.values()])
