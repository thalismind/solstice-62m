"""Independent scalar replay of nearest-palette projections. Standard library only."""

import csv
import hashlib
import io
import math
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path

PINS = {
    "pixels.csv": "b1c8f14360cc67d38e2e5086bc5cb9fa0e141893e8785ff2e142e9a5b11926b8",
    "stripes.csv": "26e876f1874095fe0d394ddafba7364b12a1d7af7b249baf5cc2188b0469f358",
}
RADII = (-12, 0, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 20, 40, 45, 50, 60, 70, 80, 90, 100)
MODES = ("clean", "velocity")
TIMES = tuple(F(k, 5) for k in range(1, 6))
N = 4096


def saved(name, fields):
    raw = Path(__file__).with_name(name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError(f"Changed measurements: {name}")
    result = {}
    for row in csv.DictReader(io.StringIO(raw.decode())):
        key = tuple(row.pop(k) for k in fields.split())
        if key in result:
            raise ValueError(f"Duplicate: {key}")
        result[key] = row
    return result


def compare(row, predicted):
    if row.keys() != predicted.keys():
        raise ValueError("Unexpected columns")
    for key, value in predicted.items():
        actual = row[key]
        if isinstance(value, str):
            ok = actual == value
        else:
            # Immutable float64 measurements versus scalar arithmetic. The graph
            # uses a numerical derivative. Check its sign separately below.
            tol = 1e-13 if key.endswith("_loss") else 1e-7
            ok = math.isclose(float(actual), value, abs_tol=tol, rel_tol=tol)
        if not ok:
            raise ValueError((key, actual, value, row))


def lab(rgb):
    """Scalar form of palette.oklab for the in-range, high sRGB branch used here."""
    r, g, b = (((float(x) + 0.0001) / 1.0001 + 0.055) / 1.055 for x in rgb)
    r, g, b = r**2.4, g**2.4, b**2.4
    ell = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (
        0.2104542553 * ell + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * ell - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * ell + 0.7827717662 * m - 0.8086757660 * s,
    )


def graph_q(target, error, factor, base_loss):
    """Only one swatch mean changes. Inputs are sRGB, error is in network units."""
    ref = lab(target)

    def energy(scale):
        rgb = [a + scale * float(e) / 2 for a, e in zip(target, error)]
        return factor * math.dist(lab(rgb), ref) ** 2

    # Scale the entire velocity residual: dA/d(scale) = grad_v A dot d; for B it's 2B.
    h = 1e-4
    return (energy(1 + h) - energy(1 - h)) / (4 * h * float(base_loss))


def pixel(site, ray, r, mode, t):
    w, o = (F(1), 0) if site == "interior" else (F(3, 2), 1)
    x = F(r) if mode == "clean" else t * r
    y = x / 2 if ray == "oblique" else F(0)
    own, other = x * x + y * y, (x - 18) ** 2 + y * y
    pick = "T" if own < other else "C" if own > other else "tie"
    lam = 8 if t == TIMES[0] else 0
    unit = 1 / (128**2 * N * t * t)
    row = dict(
        red=x, closest=pick, weight=lam, w=w, outline=o, P_loss=lam * min(own, other) * unit, H_loss=lam * own * unit
    )
    if own:
        # At the tie the backward pass averages over 64 own + 128 other pixels.
        c = {"T": 0, "C": 18, "tie": 12}[pick]
        p = lam * ((x - c) * x + y * y) / (w * own)
        a = graph_q([0.5] * 3, (x / 128, y / 128, 0), 1 / 64**2, w * own * unit)
    else:
        p = a = 0  # no ratios at zero residual
    bo, h = 1 + o / w, lam / w
    projections = dict(
        B=1,
        O=o / w,
        P=p,
        H=h,
        A=a,
        B_P=1 + p,
        BO=bo,
        BOA=bo + a,
        nearest=bo + p,
        anchor=bo + h,
        nearest_A=bo + p + a,
        anchor_A=bo + h + a,
    )
    row.update({"q_" + key: q if own else "" for key, q in projections.items()})
    return row


def replay_pixels():
    rows = saved("pixels.csv", "site ray r mode t")
    counts, reversals = Counter(), defaultdict(list)
    for site, ray, r, mode, t in product(("interior", "outline"), ("red", "oblique"), RADII, MODES, TIMES):
        row = rows.pop((site, ray, str(r), mode, str(float(t))))
        pred = pixel(site, ray, r, mode, t)
        compare(row, pred)
        if not r:
            counts["null"] += 1
            continue
        for key in ("q_BOA", "q_anchor", "q_anchor_A", "q_nearest_A"):
            if (float(row[key]) > 0) != (pred[key] > 0):
                raise ValueError((key, row))
        counts["anchor_nonpositive"] += min(pred["q_anchor"], pred["q_anchor_A"]) <= 0
        counts["baseline_nonpositive"] += pred["q_BOA"] <= 0
        if not pred["weight"]:
            counts["off"] += 1
        elif pred["closest"] == "tie":
            counts["tie"] += 1
        else:
            counts["active_unique"] += 1
            counts["competitor"] += pred["closest"] == "C"
            for field in ("P", "B_P", "nearest", "nearest_A"):
                counts[field] += pred["q_" + field] < 0
            q = pred["q_nearest"]
            counts["zero"] += q == 0
            counts["positive"] += q > 0
            if q < 0:
                reversals[site, ray, mode].append(r)
                counts[mode] += 1
            if (q < 0) != (pred["q_nearest_A"] < 0) or not pred["q_nearest_A"]:
                raise ValueError("Graph changed reversal set or left a cancellation")
    if rows:
        raise ValueError("Extra pixel settings")
    return counts, dict(reversals)


def replay_stripes():
    rows = saved("stripes.csv", "case mode t recipe arm")
    greys = {"middle": (76, 120, 164, 92, 120, 180), "continuous": (72, 96, 120, 144, 168, 192)}
    summary = []
    for case, mode, t in product(greys, MODES, TIMES):
        target = greys[case][1]
        shift = 16 * (1 if mode == "clean" else t)
        nearest = min(greys[case], key=lambda g: abs(target - shift - g))
        # Eight of the 32 edited pixels are on the silhouette and the outline.
        w, outline = F(9, 8), F(1, 4)
        beta = (shift + nearest - target) / shift
        p = (8 if t == TIMES[0] else 0) * beta / w
        error = -float(shift) / 127.5
        base = 32 * 3 * float(w) * (error / float(t)) ** 2 / N
        a = graph_q([target / 255] * 3, [error] * 3, 16 / 32, base)
        for recipe, arm in product(("B", "outline", "s5"), ("B", "panels")):
            row = rows.pop((case + "-0-stripe", mode, str(float(t)), recipe, arm))
            aux = a if arm == "panels" else 0
            q = 1 + (outline / w if recipe != "B" else 0) + (p if recipe == "s5" else 0)
            compare(row, dict(gain=q + aux, aux_gain=aux))
        if t == TIMES[0]:
            bo = 1 + outline / w
            critical = -(bo + a) * w / beta if beta < 0 else None
            summary.append((case, mode, nearest, float(p), a, bo + a, float(bo + p), bo + p + a, critical))
    if rows:
        raise ValueError("Extra stripe settings")
    return summary


if __name__ == "__main__":
    stats, negative = replay_pixels()
    print("840 pixel settings:", dict(stats))
    for labels, values in negative.items():
        print(*labels, values)
    print("120 stripe rows checked; t=0.2: case mode nearest P A no_P no_A total critical_lambda")
    for name, mode, grey, *scores in replay_stripes():
        print(name, mode, grey, *(f"{q:.6f}" if q is not None else "-" for q in scores))
