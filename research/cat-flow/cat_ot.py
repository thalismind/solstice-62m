"""Li et al., arXiv:2609.01746, Algorithm 1, with Solstice time decreasing."""

import math
import torch

# Regular uses the Python time, before casting model inputs to float32.
CFG_CUTOFF = 0.75 + 1e-5


def interval(remaining, scale, acceleration):
    if not (0 < remaining <= 1 and math.isfinite(scale) and scale > 0):
        raise ValueError("invalid remaining time or lambda")
    if acceleration is None:
        return min(remaining, 0.01)
    if not (math.isfinite(acceleration) and acceleration >= 0):
        raise ValueError("invalid acceleration")
    return min(remaining, max(0.01, scale / acceleration)) if acceleration else remaining


def matched_grid(times):
    n = len(times) - 1
    m = sum(t <= CFG_CUTOFF for t in times[:-1])
    if not 0 < m < n:
        return None
    return [1 - 0.25 * i / (n - m) for i in range(n - m)] + [0.75 * (m - i) / m for i in range(m + 1)]


@torch.inference_mode()
def solve(backend, conditions, noise, scale=None, grids=None):
    """Compact unfinished rows; no norm sharing, padding calls or extra probes."""
    assert (scale is None) != (grids is None)
    c, u = conditions
    n = len(noise)
    states = list(noise.unbind())
    times = [[1.0] for _ in states]
    norms = [[] for _ in states]
    counts = [[0, 0] for _ in states]
    history = [None] * n
    prev_h = [None] * n
    sc = [None] * n
    calls = [0, 0]
    for k in range(100):
        ids = [i for i in range(n) if times[i][-1] > 0 and (grids is None or grids[i] is not None)]
        if not ids:
            break
        x = torch.stack([states[i] for i in ids])
        t = torch.tensor([times[i][-1] for i in ids], device=x.device)
        prior = torch.stack([sc[i] for i in ids]) if k else None
        v = backend.call(x, t, tuple(a[ids] for a in c), 4.0, prior)
        calls[0] += 1
        cfg = [j for j, i in enumerate(ids) if times[i][-1] <= CFG_CUTOFF]
        for i in ids:
            counts[i][0] += 1
        if cfg:
            uncond = tuple(a.expand(len(cfg), *a.shape[1:]) for a in u)
            vu = backend.call(x[cfg], t[cfg], uncond, 4.0, None if prior is None else prior[cfg])
            calls[1] += 1
            v[cfg] = vu + 4.0 * (v[cfg] - vu)
            for j in cfg:
                counts[ids[j]][1] += 1
        a = [None] * len(ids)
        if scale is not None and k:
            prev = torch.stack([history[i] for i in ids])
            dt = torch.tensor([prev_h[i] for i in ids], device=x.device)
            a = torch.linalg.vector_norm((v - prev).flatten(1) / dt[:, None], dim=1).tolist()
        for j, i in enumerate(ids):
            now = times[i][-1]
            end = now - interval(now, scale, a[j]) if scale is not None else grids[i][k + 1]
            assert 0 <= end < now
            states[i] = x[j] + (end - now) * v[j]
            sc[i] = (x[j] - now * v[j]).clamp(-1, 1)
            history[i], prev_h[i] = v[j], now - end
            norms[i].append(a[j])
            times[i].append(end)
    assert all(ts[-1] == 0 or (grids is not None and grids[i] is None) for i, ts in enumerate(times))
    result = torch.stack(states)
    assert torch.isfinite(result).all()
    return result, dict(times=times, counts=counts, acceleration=norms, packed=calls)
