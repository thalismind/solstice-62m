"""FlowEdit for Solstice, written from the paper, and the RF-Inversion edit it was compared with.

    FlowEdit      Kulikov et al. 2024, https://arxiv.org/abs/2412.08629  algorithm 1
    RF-Inversion  Rout et al. 2024, https://arxiv.org/abs/2410.10792     equations 8 and 15

Sprites are [batch, 4, 32, 32] in -1..1. At noise level t a noisy sprite is (1 - t) * sprite + t * noise, and the model
gives the velocity noise - sprite. Prompts are encoded as in generate.py, with one row for each sprite. `backend` is
generate.py's TorchBackend.
"""
import torch


def levels(steps, start=1.0):
    """generate.py's noise levels from `start` down to 0."""
    grid = [i / steps for i in range(steps, -1, -1)]
    grid = [t for t in grid if t < start - 1e-6]
    return [start] + grid


def noise(seeds, device):
    """One generator per sprite, so a sprite doesn't depend on the others in its batch."""
    return [torch.Generator(device).manual_seed(s) for s in seeds]


def draw_noise(generators, device):
    return torch.cat([torch.randn((1, 4, 32, 32), generator=g, device=device) for g in generators])


def velocity(backend, x, t, prompt, empty, guidance, estimate=None):
    """As in generate.sample: Regular is guided from noise level 0.75 down, Turbo has its guidance built in."""
    v = backend.call(x, t, prompt, guidance, estimate)
    if backend.guided or guidance == 1 or t > 0.75 + 1e-5:
        return v
    other = backend.call(x, t, empty, guidance, estimate)
    return other + guidance * (v - other)


@torch.inference_mode()
def flowedit(backend, sprite, old, new, empty, seeds, n_max=0.8, n_avg=2, steps=None, guidance=4.0):
    """Turn `sprite`, which the prompt `old` describes, into `new`.

    n_max  the noise level to start from. Higher changes more
    n_avg  noise draws per step; their velocities are averaged
    """
    generators, edit = noise(seeds, backend.device), sprite.clone()
    grid = levels(steps or backend.steps, n_max)
    for t, below in zip(grid, grid[1:]):
        change = 0
        for _ in range(n_avg):
            noisy = (1 - t) * sprite + t * draw_noise(generators, backend.device)
            change = change + (velocity(backend, noisy + edit - sprite, t, new, empty, guidance)
                               - velocity(backend, noisy, t, old, empty, guidance)) / n_avg
        edit = edit + (below - t) * change
    return edit


def _follow(x, grid, field, heun):
    for i, (a, b) in enumerate(zip(grid, grid[1:])):
        v = field(x, a, i)
        if heun and i < len(grid) - 2:
            v = (v + field(x + (b - a) * v, b, i)) / 2
        x = x + (b - a) * v
    return x


@torch.inference_mode()
def rf_inversion(backend, sprite, old, new, empty, seeds, eta=0.9, eta_steps=None, gamma=0.5, steps=None, guidance=4.0):
    """Turn the sprite into noise, then draw `new` from that noise. The first `eta_steps` steps of the drawing (default:
    a tenth of them) are pulled back towards the sprite."""
    grid, heun = levels(steps or backend.steps), backend.sampler == "heun"
    eta_steps = max(1, round((len(grid) - 1) / 10)) if eta_steps is None else eta_steps
    target = draw_noise(noise(seeds, backend.device), backend.device)
    last = {}

    def remember(x, t, v):   # the estimate of the finished sprite, which the model gets back in its next run
        if backend.self_cond:
            last["estimate"] = (x - t * v).clamp(-1, 1)
        return v

    def up(x, t, _):
        v = backend.call(x, t, old, 1.0 if not backend.guided else guidance, last.get("estimate"))
        remember(x, t, v)
        return v + gamma * ((target - x) / (1 - t) - v)

    def down(x, t, step):
        v = velocity(backend, x, t, new, empty, guidance, last.get("estimate"))
        if step < eta_steps:
            v = v + eta * ((x - sprite) / t - v)
        return remember(x, t, v)

    x = _follow(sprite, grid[::-1], up, heun)
    last.clear()
    return _follow(x, grid, down, heun)


def changed(a, b, far=48):
    """The share of the 32x32 pixels that differ, per sprite: opaque in only one of the two, or opaque in both with
    colours more than `far` apart (RGB distance, 0 to 255 per channel)."""
    inside = (a[:, 3] > 0), (b[:, 3] > 0)
    distance = ((a[:, :3].clamp(-1, 1) - b[:, :3].clamp(-1, 1)) * 127.5).norm(dim=1)
    return ((inside[0] != inside[1]) | (inside[0] & inside[1] & (distance > far))).float().mean((1, 2))
