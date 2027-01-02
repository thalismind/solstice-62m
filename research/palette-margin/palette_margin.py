"""Check saved palette measurements by direct rational distances in 1/128 RGB units."""

import csv
import hashlib
import math
import struct
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = {
    "grid": "e38177971ca351979c1e71d0ae09d62f3fced31cd395a9c6c360cd6d0d6dbafb",
    "stress": "accbe46586da7e32874d265c700cf703287850635dbdb929693a7fbbaf97be91",
}
ZERO = (0, 0, 0)
C = (8, 16, -8)
N = 4096


def add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def mul(x, s):
    return tuple(a * s for a in x)


def sub(x, y):
    return add(x, mul(y, -1))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def sq(x):
    return dot(x, x)


def average(vectors):
    return tuple(Q(sum(channel), len(vectors)) for channel in zip(*vectors))


def settings():
    # Each entry after e is a list of 3x3 blocks, including repeats.
    for site, mode, r, step in product(
        ("interior", "outline"),
        ("axial", "offset"),
        (-128, 0, 64, 127, 128, 129, 192, 255, 256, 257, 320, 384, 512, 640),
        (1, 2),
    ):
        u = ZERO if mode == "axial" else (4, 0, 4)
        e = mul(add(mul(C, Q(r, 512)), u), step)
        yield (f"{site}-{mode}", Q(r, 64), Q(step, 5)), e, [ZERO, C, C]

    a, b = (16, 0, 0), (0, 16, 0)
    for label in ("aab-8", "baa-8", "aab-10", "baa-10", "ab-10"):
        letters, j = label.split("-")
        yield (label, None, Q(1, 5)), (int(j), int(j), 3), [ZERO] + [a if x == "a" else b for x in letters]
    conflict = [ZERO, (8, 0, 0), (-16, 16, 0)]
    tiny = [ZERO, (1, 0, 0)]
    for label, e, blocks in [
        ("conflict-16", (6, 16, 1), conflict),
        ("conflict-17", (6, 17, 1), conflict),
        ("opposite", (0, 12, 1), [ZERO, a, mul(a, -1)]),
        ("tiny--1", (-1, 1, 0), tiny),
        ("tiny-0", ZERO, tiny),
        ("tiny-1", (1, 0, 0), tiny),
        ("mono", (5, 2, -1), [ZERO]),
        ("singleton", (5, 2, -1), [ZERO]),
        ("empty", (5, 2, -1), []),
        ("background", (5, 2, -1), [ZERO, C, C]),
    ]:
        yield (label, None, Q(1, 5)), e, blocks


def pixel(e, offsets):
    """Unscaled loss and half clean gradient. Offset list preserves pixel multiplicity."""
    distances = {c: sq(sub(e, c)) for c in offsets}
    smallest = min(distances.values())
    winners = [c for c in offsets if distances[c] == smallest]
    own = (sq(e), e)
    silent = (0, ZERO)
    strict = set(winners) == {ZERO}
    closed = ZERO in winners
    terms = {
        "P": (smallest, sub(e, average(winners))),
        "H": own,
        "G": (smallest, sub(e, average(set(winners)))) if strict else silent,
        "W": own if strict else silent,
        "C": (smallest, sub(e, average(set(winners)))) if closed else silent,
        "K": own if closed else silent,
    }
    for term in "MF":
        # Minimise the margin-adjusted rival distance. Differentiate the two distances separately.
        adjusted = {c: d - (192 if term == "F" else Q(sq(c), 2)) for c, d in distances.items() if c != ZERO}
        best = min(adjusted.values(), default=sq(e))
        if best < sq(e):
            residuals = [sub(e, c) for c, value in adjusted.items() if value == best]
            terms[term] = (sq(e) - best, sub(e, average(residuals)))
        else:
            terms[term] = silent
    return terms


def predict(key, e, blocks):
    name, _, t = key
    opaque = name not in ("background", "empty")
    edge = name.startswith("outline") or name == "singleton"
    # channel_weights constructs the mask in float32 even for double inputs.
    background = Q(struct.unpack("f", struct.pack("f", 0.15))[0])
    w = Q(3, 2) if edge else Q(1) if opaque else background
    # (sum of losses, site half-gradient, sum of squared half-gradients elsewhere)
    terms = {k: (s * sq(e), mul(e, s), 0) for k, s in [("B", w), ("O", int(edge))]}
    lam = 8 if t == Q(1, 5) else 0
    fg = blocks * (1 if name == "singleton" else 9)
    site = pixel(e, fg) if opaque else {k: (0, ZERO) for k in "PHGWCKMF"}
    for k, (value, g) in site.items():
        terms[k] = lam * value, mul(g, lam), 0
    others = Counter(fg)
    if opaque:
        others[ZERO] -= 1
    for colour, count in others.items():
        # An unchanged pixel has its own target and its own list of rival offsets.
        for k, (value, g) in pixel(ZERO, [sub(c, colour) for c in fg]).items():
            total, v, spill = terms[k]
            terms[k] = total + count * lam * value, v, spill + count * lam**2 * sq(g)
    return len(fg), terms


def metrics(e, t, terms, k):
    value, g, spill = terms[k]
    base = terms["B"][1]
    total = add(add(base, terms["O"][1]), g)
    scale = -2 / (N * 128 * t)
    length = math.sqrt(sq(g) + spill)
    valid = bool(sq(e))
    combined = valid and k not in "BO"
    return {
        "loss": value / (N * (t * 128) ** 2),
        "off_norm": abs(scale) * math.sqrt(spill),
        **dict(zip(("gR", "gG", "gB"), mul(g, scale))),
        "q": Q(dot(g, e), dot(base, e)) if valid else None,
        "n": length / math.sqrt(sq(base)) if valid else None,
        "cosine": dot(g, e) / (math.sqrt(sq(e)) * length) if valid and length else None,
        "total_q": Q(dot(total, e), dot(base, e)) if combined else None,
        "total_n": math.sqrt((sq(total) + spill) / sq(base)) if combined else None,
    }


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    records = {}
    for group, sha in PINS.items():
        path = ROOT / (group + ".csv")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, path
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                assert bool(row["k"]) == (group == "grid")
                key = row["case"], Q(row["k"]) if row["k"] else None, Q(row["t"])
                pair = key, row["term"]
                assert pair not in records
                records[pair] = row
    checked = {}
    for key, e, blocks in settings():
        name, k, t = key
        count, terms = predict(key, e, blocks)
        checked[key] = {}
        for term in terms:
            row = records.pop((key, term))
            assert int(row["fg"]) == count and tuple(Q(row["e" + c]) for c in "RGB") == e
            if k in (1, 3, 5) and t == Q(1, 5):
                assert 0 <= float(row["fd_max"]) < 1e-10
            else:
                assert not row["fd_max"]
            expected = metrics(e, t, terms, term)
            for field, want in expected.items():
                got = row[field]
                ok = got == "" if want is None else math.isclose(float(got), want, rel_tol=1e-11, abs_tol=1e-13)
                assert ok, (key, term, field, got, want)
            checked[key][term] = expected
    assert not records and len(checked) == 127
    return checked


def summary(data):
    active = [rows for (_, k, t), rows in data.items() if k is not None and t == Q(1, 5) and rows["B"]["q"]]
    print(
        len(data), "settings;", sum(map(len, data.values())), "measurements;", len(active), "nonzero gate-on grid cases"
    )
    for term in "PGM":
        rows = [r[term] for r in active]
        print(
            term,
            "q (-, 0, +):",
            *(sum((r["q"] > 0) - (r["q"] < 0) == s for r in rows) for s in (-1, 0, 1)),
            "negative with B+O:",
            sum(r["total_q"] < 0 for r in rows),
        )
    print(
        "C vs K backward differences:",
        sum(any(r["C"]["g" + c] != r["K"]["g" + c] for c in "RGB") for r in data.values()),
    )
    print("F off-site gradients:", [key[0] for key, rows in data.items() if rows["F"]["off_norm"]])
    print("interior-offset k : P G C K M q ; M cosine")
    for (name, k, t), rows in data.items():
        if name == "interior-offset" and t == Q(1, 5):
            print(k, ":", *(round(float(rows[x]["q"]), 4) for x in "PGCKM"), ";", rows["M"]["cosine"])


if __name__ == "__main__":
    summary(verify())
