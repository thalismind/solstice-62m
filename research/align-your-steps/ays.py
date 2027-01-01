"""Sabour et al. AYS, Eqs. 10–12 on the RF path. Times increase in the cost table."""

import math
import numpy as np
import torch


def mass(a, b):
    if not 0 < a < b <= 1:
        raise ValueError("positive integration range required")

    def primitive(t):
        return -0.5 / t**2 + 3 / t + 3 * math.log(t) - t

    return primitive(b) - primitive(a)


def forward(x, a, b, eps):
    if not 0 <= a < b <= 1:
        raise ValueError("invalid forward interval")
    r = (1 - b) / (1 - a)
    return r * x + math.sqrt(b * b - (r * a) ** 2) * eps


def probe(knots, clean, denoise):
    """Two independent Markov paths for each of the sixteen calibration designs."""
    rng = torch.Generator(device="cpu").manual_seed(3101)
    x = clean.repeat(2, 1, 1, 1)
    prev = 0.0
    values = []
    points = sorted(knots + [(a + b) / 2 for a, b in zip(knots, knots[1:])])
    for t in points:
        x = forward(x, prev, t, torch.randn(x.shape, generator=rng))
        values.append(denoise(x, t).cpu())
        prev = t
    return torch.stack(values).numpy()


def interval_table(knots, values):
    """Cost [i,j] freezes D at upper knot j over all cells i..j-1."""
    w = np.array([mass(a, b) for a, b in zip(knots, knots[1:])])
    assert len(values) == 2 * len(knots) - 1 and np.all(w > 0) and np.isfinite(values).all()
    cost = np.zeros((len(knots), len(knots)))
    for j in range(1, len(knots)):
        d = values[1 : 2 * j : 2] - values[2 * j]
        loss = np.square(d).reshape(j, -1).mean(1, dtype=np.float64)
        cost[:j, j] = np.cumsum((loss * w[:j])[::-1])[::-1]
    return cost


def fit(knots, cost):
    def total(g):
        return float(sum(cost[lo, hi] for hi, lo in zip(g, g[1:])))

    grid = [knots.index(1 - i / 8) for i in range(7)] + [0]
    trace = []
    for sweep in range(2):
        for k in range(1, 7):
            low, high = grid[k + 1] + 1, grid[k - 1] - 1
            candidates = sorted(set(np.rint(np.linspace(low, high, 11)).astype(int).tolist() + [grid[k]]))
            before = grid.copy()
            scores = {}
            for idx in candidates:
                g = before.copy()
                g[k] = idx
                if sum(knots[i] <= 0.75001 for i in g) != 6:
                    continue
                scores[idx] = total(g)
                if scores[idx] < total(grid):
                    grid = g
            trace.append(dict(sweep=sweep, k=k, before=before, scores=scores, after=grid.copy()))
    return [knots[i] for i in grid] + [0.0], trace
