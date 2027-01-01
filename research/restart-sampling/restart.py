"""Xu et al., Algorithm 2, adapted to Solstice's linear signal/noise path."""

import math
import torch
import generate as G


def forward_jump(x, low, high, z):
    if not 0 <= low < high <= 1:
        raise ValueError("require increasing noise time")
    ratio = (1 - high) / (1 - low)
    return ratio * x + math.sqrt(high**2 - (ratio * low) ** 2) * z


def routes(arm):
    if arm in ("euler", "heun"):
        return arm, [torch.linspace(1, 0, 20 if arm == "euler" else 11).tolist()]
    main = torch.linspace(1, 0, 18).tolist()
    index = {"late": 16, "mid": 12}[arm]
    # The replay and continuation share self-conditioning, but the jump clears it.
    return "euler", [main[: index + 1], [main[index - 4], main[index - 2]] + main[index:]]


@torch.inference_mode()
def draw(backend, conditions, noise, z, arm):
    sampler, segments = routes(arm)
    x = noise.clone()
    for j, grid in enumerate(segments):
        if j:
            x = forward_jump(x, segments[j - 1][-1], grid[0], z)
        x = G._integrate(backend, x, grid, sampler, *conditions, 4.0)
    return x
