"""The pulls we compared with the palette lock in palette.py: the ones that were worse, and the measurements.

palette.py edits the model's estimate of the finished sprite, x0, and the sampler goes on with the velocity
v = (x - x0') / t. The noisy picture x itself stays as it was. Flat is the same pull without the slow start. rewrite()
is the stronger update: it puts the edited estimate back into x at every step, x = (1 - t) x0' + t eps.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import palette as P  # noqa: E402


class Flat(P.PaletteHook):
    """A lock that pulls at full strength from t_start on, instead of rising slowly."""

    def weight(self, t):
        return self.strength if t <= self.t_start + 1e-6 else 0.0


@torch.inference_mode()
def rewrite(backend, condition, empty, steps, guidance, seeds, hook):
    """generate.sample for the Regular model (Heun, self-conditioning), with the edited estimate written into x."""
    device = backend.device
    x = torch.cat([torch.randn((1, 4, 32, 32), generator=torch.Generator(device).manual_seed(s), device=device)
                   for s in seeds])
    sc = None

    def velocity(x, t):
        v = backend.call(x, t, condition, guidance, sc)
        if not backend.guided and guidance != 1 and t <= 0.75 + 1e-5:
            u = backend.call(x, t, empty, guidance, sc)
            v = u + guidance * (v - u)
        return v
    grid = torch.linspace(1, 0, steps + 1).tolist()
    for i, (t, after) in enumerate(zip(grid, grid[1:])):
        v = velocity(x, t)
        x0, eps = hook(x - t * v, t), x + (1 - t) * v
        x, v = (1 - t) * x0 + t * eps, eps - x0
        if backend.self_cond:
            sc = x0.clamp(-1, 1)
        if backend.sampler == "heun" and i < steps - 1:
            ahead = x + (after - t) * v
            x0 = hook(ahead - after * velocity(ahead, after), after)
            if backend.self_cond:
                sc = x0.clamp(-1, 1)
            v = (v + (ahead - x0) / after) / 2
        x = x + (after - t) * v
    return hook.finish(x)


def isolated(sprite):
    """Share of opaque pixels whose colour matches none of their four neighbours."""
    a = sprite.astype(np.int64)
    key = np.where(a[..., 3] > 0, a[..., 0] << 16 | a[..., 1] << 8 | a[..., 2], -1)
    pad = np.pad(key, 1, constant_values=-1)
    same = np.zeros(key.shape, bool)
    for other in (pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]):
        same |= key == other
    inside = a[..., 3] > 0
    return float((~same & inside).sum() / max(inside.sum(), 1))


def colours(sprite):
    return len(np.unique(sprite[sprite[..., 3] > 0][:, :3], axis=0))


def reshaped(sprite, plain):
    """Share of the canvas that became opaque or clear."""
    return float(((sprite[..., 3] > 0) != (plain[..., 3] > 0)).mean())


def recoloured(sprite, snapped):
    """Share of the pixels opaque in both whose colour isn't the one plain snapping gives."""
    both = (sprite[..., 3] > 0) & (snapped[..., 3] > 0)
    return float((sprite[both][:, :3] != snapped[both][:, :3]).any(-1).mean()) if both.any() else 0.0


def interval(values, draws=10_000, seed=0):
    """Mean and 95% bootstrap interval. values: [prompts, seeds]; whole prompts are redrawn."""
    values = np.asarray(values, float).mean(1)
    means = values[np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))].mean(1)
    return values.mean(), *np.quantile(means, [0.025, 0.975])
