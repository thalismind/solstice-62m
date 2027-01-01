"""Sequential exact-GP expected improvement for eight-step Turbo. No model dependencies."""
import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import ndtr
import torch

D, SEED, POOL = 7, 41, 2048
LENGTHS = (1/16, 1/8, 1/4, 1/2, 1., 2.)


def checked(grid):
    """Never silently round or sort: observations and the sampler must use identical keys."""
    if (not isinstance(grid, (tuple, list)) or len(grid) != 9 or
            any(type(x) not in (int, float) or not 0 <= x <= 1 for x in grid) or
            grid[0] != 1 or grid[-1] != 0 or list(grid) != np.asarray(grid, np.float32).tolist() or
            any(a <= b for a, b in zip(grid, grid[1:]))):
        raise ValueError('expected nine strictly descending float32 times from 1 to 0')
    return tuple(grid)


def draw(engine, n):
    u = engine.draw(n, dtype=torch.double)
    # Order statistics of seven uniforms, largest first, via conditional ratios.
    ratios = u.pow(1. / torch.arange(D, 0, -1, dtype=torch.double))
    return [(1., *row, 0.) for row in ratios.cumprod(1).float().tolist()]


def kernel(distances, length):
    r = math.sqrt(5.) * distances / length
    return (1 + r + r*r/3) * np.exp(-r)


def improvement(delta, sigma):
    """E[max(incumbent - Y, 0)] with delta = incumbent minus predictive mean."""
    z = delta / sigma
    return delta * ndtr(z) + sigma * np.exp(-.5*z*z) / math.sqrt(2*math.pi)


def acquire(seen, pool):
    x = np.asarray(list(seen))[:, 1:-1]
    y = np.asarray(list(seen.values()), dtype=float)
    y = (y - y.mean()) / (y.std() or 1.)
    dist = cdist(x, x)
    fits = []
    for length in LENGTHS:
        chol = np.linalg.cholesky(kernel(dist, length) + 1e-6*np.eye(len(y)))
        white = solve_triangular(chol, y, lower=True)
        nll = .5 * (white @ white) + np.log(chol.diagonal()).sum()
        fits.append((nll, length, chol, white))
    _, length, chol, white = min(fits, key=lambda fit: fit[0])
    cross = kernel(cdist(x, np.asarray(pool)[:, 1:-1]), length)
    v = solve_triangular(chol, cross, lower=True)
    var = 1 - (v*v).sum(axis=0)
    if not (var > 0).all():
        raise ValueError('invalid GP variance')
    ei = improvement(y.min() - white @ v, np.sqrt(var))
    if not np.isfinite(ei).all():
        raise ValueError('nonfinite improvement')
    index = int(ei.argmax())
    return pool[index], dict(length=length, ei=float(ei[index]), index=index)


def search(controls, score):
    """Only this arm's observed scalar losses enter the GP. First minimum wins."""
    if len(controls) != 5 or len(set(map(checked, controls))) != 5:
        raise ValueError('need five distinct controls')
    seen, history = {}, []

    def propose(source, grid, **info):
        event = dict(source=source, times=list(grid), **info)
        history.append(event)
        try:
            key = checked(grid)
        except ValueError:
            event['skipped'] = 'invalid'
            return
        if key in seen:
            event['skipped'] = 'duplicate'
            return
        loss = float(score(key))
        if not math.isfinite(loss):
            raise ValueError('nonfinite loss')
        seen[key] = event['loss'] = loss

    for grid in controls:
        propose('control', grid)
    engine = torch.quasirandom.SobolEngine(D, scramble=True, seed=SEED)
    for grid in draw(engine, 2*D):
        propose('sobol', grid)
    for _ in range(2*D):
        # Pool screening costs no model calls. Never refill the pool.
        pool = {}
        for candidate in draw(engine, POOL):
            try:
                key = checked(candidate)
            except ValueError:
                continue
            if key not in seen:
                pool[key] = None
        if not pool:
            raise ValueError('no valid unobserved acquisition candidates')
        grid, info = acquire(seen, list(pool))
        propose('ei', grid, pool=len(pool), **info)
    return min(seen, key=seen.get), history
