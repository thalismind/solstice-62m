"""Choose one SSC-compatible schedule from saved Guidance Euler traces."""

from functools import lru_cache

import numpy as np
import torch
from research.tacache.trajectory import Trace, indicators, schedule


def schedules(kdt, d, budget):
    """Keep original startup, tail, single-step exception and both skip bounds."""
    last = len(d) - 1  # penultimate evaluation

    @lru_cache(None)
    def paths(i, hops):
        if hops == 0:
            return [(i,)] if i == last else []
        if not hops <= last - i <= 12 * hops:
            return []
        result = []
        for j in range(i + 1, min(last, i + 12) + 1):
            if j > i + 1 and (sum(map(abs, kdt[i:j])) > 0.05 or sum(d[i:j]) > 0.5):
                break
            result.extend((i,) + p for p in paths(j, hops - 1))
        return result

    return [[0, 1, *p, last + 1] for p in paths(2, budget - 4)]


def band(alpha):
    a = torch.as_tensor(alpha > 0, dtype=torch.float64)
    pool = lambda y: torch.nn.functional.max_pool2d(y, 3, 1, 1)
    return (pool(a) + pool(-a)) > 0  # in-bounds mixed 3x3


def recover(z, times):
    x = z["initial"].astype(np.float64)
    v = []
    endpoints = z["endpoints"]
    assert endpoints.shape == (40, 16, 4, 32, 32)
    for a, b, e in zip(times, times[1:] + [0], endpoints):
        v.append((x - e) / a)
        x += (b - a) * v[-1]
    np.testing.assert_allclose(x, z["final"], atol=1e-7)
    return np.stack(v), band(endpoints[:, :, 3])


def curves(k, d, times):
    return dict(kdt=((k.mean(1) + k.std(1)) * -np.diff(times)).tolist(), d=(d.mean(1) + d.std(1)).tolist())


class Dense:
    guided, self_cond, device = True, False, "cpu"

    def __init__(self, times, v):
        self.v = dict(zip(times, v))

    def call(self, x, t, *args):
        return self.v[t]


def score(dense, mask, table):
    # At fixed dense state, endpoint error is -t * velocity error.
    trace = Trace(dense, len(mask), table, "ta")
    errors = []
    for t, m in zip(trace.times, mask):
        predicted = trace.call(None, t, None, 4, None)
        delta = (predicted[:, 3] - dense.v[t][:, 3]).abs() * t
        errors.append((delta * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1))
    assert trace.calls == table["anchors"]
    return torch.stack(errors).mean().item()


def select(packs, times):
    """Fit both schedules on dense traces ordered by seed, then prompt half."""
    vs, masks = [], []
    for pack in packs:
        v, m = recover(pack, times)
        vs.append(v)
        masks.append(m)
    assert len(vs) == 4
    v = np.concatenate(vs, axis=1)
    mask = torch.cat(masks, dim=1)
    k, d = indicators(v, times)
    pooled = curves(k, d, times)
    original = schedule(**pooled)
    if len(original) != 11:
        raise ValueError("Recalibration changed the call budget; use the supplied tables for the 11-call comparison")
    base = dict(pooled, times=times, anchors=original)
    possible = schedules(**pooled, budget=len(original))
    assert original in possible
    records = [dict(anchors=a, folds=[]) for a in possible]
    for half in range(2):
        val = np.arange(64) // 16 % 2 == half
        train = curves(k[:, ~val], d[:, ~val], times)
        dense = Dense(times, torch.from_numpy(v[:, val]))
        for r in records:
            r["folds"].append(score(dense, mask[:, val], dict(train, anchors=r["anchors"])))
    for r in records:
        r["mae"] = sum(r["folds"]) / 2
    records.sort(key=lambda r: (r["mae"], r["anchors"] != original, r["anchors"]))
    return base, dict(base, anchors=records[0]["anchors"]), records
