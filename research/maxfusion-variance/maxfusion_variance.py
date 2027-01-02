"""Offline Eq. (4) measurements. CPU NumPy, constructed pairs only; no decoder."""

import argparse
import csv
from pathlib import Path
from statistics import fmean

import numpy as np

HERE = Path(__file__).resolve().parent
LINKS = {32: 128, 16: 384, 8: 384}  # side -> channels, in return order
CALLS = 20
CASES = ("moving", "rescaled", "nuisance", "flat", "reversal", "degenerate")


def ratio(x, denominator):
    return np.divide(x, denominator, out=np.full_like(x, np.nan), where=denominator != 0)


def measure(pair):
    """One call, one link, one pair [A/B,C,H,W]. NaN means undefined, not zero."""
    f = np.asarray(pair, dtype=np.float64)
    if f.ndim != 4 or f.shape[0] != 2 or not f.size or not np.isfinite(f).all():
        raise ValueError("expected a finite, nonempty pair [2,C,H,W]")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        mu = f.mean(axis=1)
        # A repeated non-binary constant can round away from its own mean.
        mu = np.where(np.ptp(f, axis=1) == 0, f[:, 0], mu)
        variance = np.mean((f - mu[:, None]) ** 2, axis=1)
        sigma = np.sqrt(variance)
        rms = np.sqrt(np.mean(f**2, axis=1))
        q = ratio(sigma, sigma.sum(axis=(1, 2), keepdims=True))
        cosine = ratio((f[0] * f[1]).mean(axis=0), rms[0] * rms[1])
    return dict(mu=mu, variance=variance, sigma=sigma, rms=rms, q=q, cosine=cosine)


def fixture(case, side, call):
    """Isolated post-link vectors and a separate, fixed linear response probe."""
    # Form the native mask first. Calls ten apart have complementary support.
    shift = 2 * (call % 10) + 16 * (call // 10)
    native = np.indices((32, 32))[1]
    stripe = (native - shift) % 32 < 16
    m = stripe.reshape(side, 32 // side, side, 32 // side).mean(axis=(1, 3))
    support = np.stack((m, 1 - m))
    u, v, w = np.tile([[1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], (1, LINKS[side] // 4))[:, :, None, None]
    a, b = 1 + 2 * support
    if case == "rescaled":
        a /= 8
    if case in ("moving", "rescaled"):
        pair = np.stack((a * u, b * v))
    elif case == "nuisance":
        pair = np.stack((a * u + 4 * (1 - m) * w, b * v + 4 * m * w))
    elif case == "flat":
        a.fill(5)
        b.fill(3)
        pair = np.stack((a * u, b * v + 4 * w))
    elif case == "reversal":
        a.fill(0)
        b.fill(0)
        a[0, :2], b[0, :2] = [2, 98], [1, 9]
        pair = np.stack((a * u, b * v))
    elif case == "degenerate":
        a.fill(0)
        b[:] = 1 - m
        pair = np.stack((np.ones_like(b * v), b * v))
    else:
        raise ValueError(case)

    # Magnitude of removing just that vector from the scalar probe. Never sum links.
    effect = np.abs((pair * (u + v)).mean(axis=1))
    np.testing.assert_array_equal(effect, np.stack((a, b)))
    fields = measure(pair)
    fields["effect"] = effect
    if case in ("moving", "rescaled", "nuisance"):
        fields["support"] = support
    return fields


def margin(field):
    return field[0] - field[1]


def mean(values):
    return float(values.mean()) if values.size else None


def compare(prediction, truth, eligible):
    """On identical cells: ties split credit and expected lost response equally."""
    predicted = np.sign(prediction[eligible])
    delta = truth[eligible]
    if not np.isfinite(predicted).all() or (delta == 0).any():
        raise ValueError("undefined comparison on eligible cells")
    credit = (1 + predicted * np.sign(delta)) / 2
    a, b = mean(credit[delta > 0]), mean(credit[delta < 0])
    return dict(
        accuracy=mean(credit),
        balanced=None if a is None or b is None else (a + b) / 2,
        regret=mean((1 - credit) * np.abs(delta)),
    )


def record(case, side, call, fields, controls):
    sigma, q, cosine = fields["sigma"], fields["q"], fields["cosine"]
    d, raw, truth = margin(q), margin(sigma), margin(fields["effect"])
    valid = np.isfinite(cosine)
    low = valid & (cosine < 0.7)
    defined = low & np.isfinite(d)
    eligible = defined & (truth != 0)
    row = dict(
        case=case,
        link=f"link_{side}",
        channels=LINKS[side],
        call=call,
        t=(CALLS - call) / CALLS,
        dt=-1 / CALLS,
        cells=d.size,
        undefined_cosine=(~valid).sum(),
        high_cosine=(valid & ~low).sum(),
        low_cosine=low.sum(),
        undefined_q_low=(low & ~defined).sum(),
        unresolved_effect=(defined & ~eligible).sum(),
        scored=eligible.sum(),
        effect_a=(eligible & (truth > 0)).sum(),
        effect_b=(eligible & (truth < 0)).sum(),
        q_a=(eligible & (d > 0)).sum(),
        q_b=(eligible & (d < 0)).sum(),
        q_ties=(eligible & (d == 0)).sum(),
        raw_q_flips=(eligible & (np.sign(raw) * np.sign(d) < 0)).sum(),
    )
    for i, branch in enumerate("ab"):
        s, p = sigma[i], q[i]
        total = s.sum()
        positive = p[p > 0]
        entropy = -np.sum(positive * np.log(positive)) if total else None
        spatial = dict(
            S=total,
            zero_S=not total,
            flat=np.ptp(s) == 0,
            q_sum=p.sum() if total else None,
            q_std=p.std() if total else None,
            q_min=p.min() if total else None,
            q_max=p.max() if total else None,
            entropy=entropy,
            area=np.exp(entropy) if total else None,
            mass=None,
            enrichment=None,
        )
        if total and "support" in fields:
            mask = fields["support"][i]
            spatial["mass"] = (p * mask).sum()
            spatial["enrichment"] = spatial["mass"] - mask.mean()
        row.update({f"{branch}_{k}": value for k, value in spatial.items()})
    predictions = dict(q=d, raw=raw, rms=margin(fields["rms"]), **controls)
    for name, prediction in predictions.items():
        metrics = compare(prediction, truth, eligible)
        row.update({f"{name}_{k}": value for k, value in metrics.items()})
    return row


def run():
    rows, maps = [], {}
    for case in CASES:
        for side in LINKS:
            trace = [fixture(case, side, k) for k in range(CALLS)]
            for key in trace[0]:
                maps[f"{case}_{side}_{key}"] = np.stack([f[key] for f in trace])
            margins = np.stack([margin(f["q"]) for f in trace])
            # Pair opposite phases before averaging to preserve exact symmetries.
            average = (margins[:10] + margins[10:]).mean(axis=0) / 2
            for k, fields in enumerate(trace):
                controls = dict(first=margins[0], average=average, shifted=margins[(k + 10) % CALLS])
                rows.append(record(case, side, k, fields, controls))
    return rows, maps


def summary(rows):
    """Equal weight per call. Only print a shared accuracy when every grid agrees."""
    for case in CASES:
        grids = [[r for r in rows if r["case"] == case and r["link"] == f"link_{side}"] for side in LINKS]
        counts = " / ".join(f"{fmean(r['scored'] for r in grid):g}" for grid in grids)
        cells = [case, counts]
        for name in ("q", "raw", "rms", "first", "average", "shifted"):
            scores = [[r[f"{name}_accuracy"] for r in grid] for grid in grids]
            if all(value is None for grid in scores for value in grid):
                cells.append("—")
            else:
                by_grid = [fmean(grid) for grid in scores]
                if len(set(by_grid)) != 1:
                    raise ValueError(f"{case}: {name} accuracy differs by grid: {by_grid}")
                cells.append(f"{by_grid[0]:g}")
        yield "| " + " | ".join(cells) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="also write diagnostic.csv and fields.npz in a new directory")
    args = parser.parse_args()
    rows, maps = run()
    print("| Case | Cells/call (32 / 16 / 8) | q | Raw σ | RMS | First q | Mean q | Shifted q |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    print(*summary(rows), sep="\n")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.out / "fields.npz", **maps)
        with (args.out / "diagnostic.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
