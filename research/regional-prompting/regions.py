"""Regional prompting for Solstice: a prompt for each part of a sprite, or for each cell of a larger canvas.

At every step the model runs once per prompt, and each answer counts in its own part of the picture. Fusing the answers at
every step is MultiDiffusion (Bar-Tal et al. 2023, https://arxiv.org/abs/2302.08113); windows that count less towards their
edges are from Mixture of Diffusers (Barbero Jimenez 2023, https://arxiv.org/abs/2302.02412), here with sin^2 in place of a
Gaussian.

`Parts` and `Grid` stand in for the model in generate.py's sampling loop. A prompt is (tokens, mask, pool) with one row, as
generate.py's TextEncoder gives it.
"""
import torch

import generate as G

CELL = 32


def stack(prompts, count):
    """Prompts for a batch that holds `count` sprites for the first prompt, then `count` for the second, and so on."""
    return tuple(torch.cat([p[i].expand(count, *p[i].shape[1:]) for p in prompts]) for i in range(3))


def blend(prompts, shares):
    """The weighted mean of some prompts. A token counts if any of them uses it."""
    used = [(p, s) for p, s in zip(prompts, shares) if s]
    return (sum(p[0] * s for p, s in used), torch.stack([p[1] for p, _ in used]).any(0), sum(p[2] * s for p, s in used))


def part(name, soft=2):
    """A mask [1, 1, 32, 32] for one side of the sprite: top (12 rows), bottom (the rest), left or right (half each). The
    border fades over `soft` pixels."""
    cut = 12 if name in ("top", "bottom") else 16
    after = ((torch.arange(CELL) + 0.5 - cut) / soft + 0.5).clamp(0, 1)
    line = 1 - after if name in ("top", "left") else after
    return (line[:, None] if name in ("top", "bottom") else line[None]).expand(1, 1, CELL, CELL)


class Fused:
    """What Parts and Grid share. The loop passes either the empty prompt or None, which means the prompts given here."""

    def __init__(self, base):
        self.base = base

    def __getattr__(self, name):
        return getattr(self.base, name)

    @torch.inference_mode()
    def sample(self, noise, empty, guidance=4.0, steps=None):
        schedule = torch.linspace(1, 0, (steps or self.base.steps) + 1).tolist()
        return G._integrate(self, noise, schedule, self.base.sampler, None, empty, guidance)


class Parts(Fused):
    """One sprite with a prompt for each part. regions: [(prompt, mask)]. `whole`, a prompt for all of it, counts `weight`
    everywhere beside them."""

    def __init__(self, base, regions, whole=None, weight=0.3):
        super().__init__(base)
        self.prompts = [p for p, _ in regions]
        masks = [m for _, m in regions]
        if whole is not None and weight:
            self.prompts.append(whole)
            masks.append(torch.full((1, 1, CELL, CELL), float(weight)))
        masks = torch.stack(masks).to(base.device)
        self.masks = masks / masks.sum(0)

    def call(self, x, t, condition, guidance, sc=None):
        if condition is not None:
            return self.base.call(x, t, tuple(c.expand(len(x), *c.shape[1:]) for c in condition), guidance, sc)
        n = len(self.prompts)
        v = self.base.call(x.repeat(n, 1, 1, 1), t, stack(self.prompts, len(x)), guidance,
                           None if sc is None else sc.repeat(n, 1, 1, 1))
        return (v.unflatten(0, (n, len(x))) * self.masks).sum(0)


class Grid(Fused):
    """A canvas of 32x32 cells, each with its own prompt (in reading order). Between them, windows that lie across the
    borders join the cells; a window's prompt is the mean of the cells it covers, by area. seam 0 leaves them out."""

    def __init__(self, base, prompts, columns, seam=0.3):
        super().__init__(base)
        rows = len(prompts) // columns
        if rows * columns != len(prompts):
            raise ValueError(f"{len(prompts)} prompts don't fill rows of {columns}")
        self.height, self.width = rows * CELL, columns * CELL
        self.corners, self.prompts, weights = [], [], []
        for y in range(0, self.height - CELL + 1, CELL // 2):
            for x in range(0, self.width - CELL + 1, CELL // 2):
                shares = [max(0, CELL - abs(y - r * CELL)) * max(0, CELL - abs(x - c * CELL)) / CELL ** 2
                          for r in range(rows) for c in range(columns)]
                cell = max(shares) == 1
                if cell or seam:
                    self.corners.append((y, x))
                    self.prompts.append(blend(prompts, shares))
                    weights.append(1.0 if cell else seam)
        edge = torch.sin(torch.pi * (torch.arange(CELL) + 0.5) / CELL) ** 2
        self.windows = (edge[:, None] * edge * torch.tensor(weights)[:, None, None]).to(base.device)[:, None, None]

    def cut(self, x):
        return torch.cat([x[:, :, a:a + CELL, b:b + CELL] for a, b in self.corners])

    def call(self, x, t, condition, guidance, sc=None):
        n = len(self.corners)
        prompts = self.prompts if condition is None else [condition] * n
        v = self.base.call(self.cut(x), t, stack(prompts, len(x)), guidance, None if sc is None else self.cut(sc))
        total, weight = torch.zeros_like(x), torch.zeros_like(x[:, :1])
        for (a, b), part_v, w in zip(self.corners, v.unflatten(0, (n, len(x))), self.windows):
            total[:, :, a:a + CELL, b:b + CELL] += part_v * w
            weight[:, :, a:a + CELL, b:b + CELL] += w
        return total / weight


def noise(seeds, height, width, device):
    return torch.cat([torch.randn((1, 4, height, width), generator=torch.Generator(device).manual_seed(s), device=device)
                      for s in seeds])
