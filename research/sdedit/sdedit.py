"""SDEdit for Solstice, written from the paper.

    SDEdit   Meng et al. 2021, https://arxiv.org/abs/2108.01073   algorithms 1 and 4

Sprites are [batch, 4, 32, 32] in -1..1. At noise level t a noisy sprite is (1 - t) * sprite + t * noise, and the model
gives the velocity noise - sprite. `backend` is generate.py's TorchBackend.
"""
import torch

GUIDANCE_BELOW = 0.75   # generate.py guides Regular only at this noise level and below


@torch.inference_mode()
def sdedit(backend, sprite, new, empty, seeds, level, steps=None, guidance=4.0):
    """Add noise to `sprite` up to `level` (the paper's t0), then draw the prompt `new` from there.

    level   0 keeps the sprite, 1 is an ordinary new draw
    steps   of a whole draw; the edit takes `level` of them
    """
    steps = max(1, round((steps or backend.steps) * level))
    grid = torch.linspace(level, 0, steps + 1).tolist()
    noise = torch.cat([torch.randn((1, 4, 32, 32), generator=torch.Generator(backend.device).manual_seed(s),
                                   device=backend.device) for s in seeds])
    x, estimate = (1 - level) * sprite + level * noise, None

    def velocity(x, t):
        nonlocal estimate
        v = backend.call(x, t, new, guidance, estimate)
        if not backend.guided and guidance != 1 and t <= GUIDANCE_BELOW + 1e-5:   # Turbo has its guidance built in
            other = backend.call(x, t, empty, guidance, estimate)
            v = other + guidance * (v - other)
        if backend.self_cond:   # Regular gets its last estimate of the finished sprite back
            estimate = (x - t * v).clamp(-1, 1)
        return v

    for i, (t, below) in enumerate(zip(grid, grid[1:])):
        v = velocity(x, t)
        if backend.sampler == "heun" and i < steps - 1:
            v = (v + velocity(x + (below - t) * v, below)) / 2
        x = x + (below - t) * v
    return x
