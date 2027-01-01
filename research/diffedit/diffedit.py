"""DiffEdit for Solstice: find the pixels that an edit should change, then redraw only those.

    DiffEdit  Couairon et al. 2022, https://arxiv.org/abs/2210.11427  the mask, from the difference between two prompts
    RePaint   Lugmayr et al. 2022, https://arxiv.org/abs/2201.09865   the repeated steps, so that new and kept parts fit

DiffEdit itself redraws from the sprite's own noise (DDIM encoding). Here the masked part is drawn from new noise instead.

Sprites are [batch, 4, 32, 32] in -1..1. At noise level t a noisy sprite is (1 - t) * sprite + t * noise, and the model
gives the velocity noise - sprite. Masks are [batch, 1, 32, 32], 1 where the sprite may change. Prompts are encoded as in
generate.py, with one row for each sprite. `backend` is generate.py's TorchBackend.
"""
import math

import torch
import torch.nn.functional as F


def levels(steps, start=1.0):
    """generate.py's noise levels from `start` down to 0."""
    grid = [i / steps for i in range(steps, -1, -1)]
    return [start] + [t for t in grid if t < start - 1e-6]


class Noise:
    """A generator per sprite, so a sprite doesn't depend on the others in its batch."""

    def __init__(self, seeds, device):
        self.generators, self.device = [torch.Generator(device).manual_seed(s) for s in seeds], device

    def __call__(self):
        return torch.cat([torch.randn((1, 4, 32, 32), generator=g, device=self.device) for g in self.generators])


def velocity(backend, x, t, prompt, empty, guidance, estimate=None):
    """As in generate.sample: Regular is guided from noise level 0.75 down, Turbo has its guidance built in."""
    v = backend.call(x, t, prompt, guidance, estimate)
    if backend.guided or guidance == 1 or t > 0.75 + 1e-5:
        return v
    other = backend.call(x, t, empty, guidance, estimate)
    return other + guidance * (v - other)


def tidy(x):
    """A finished sprite as the model learned them: clear pixels are 0 in colour and -1 in transparency."""
    inside = (x[:, 3:] > 0).to(x)
    return torch.cat([x[:, :3].clamp(-1, 1) * inside, inside * 2 - 1], 1)


# The mask

@torch.inference_mode()
def difference(backend, sprite, old, new, empty, seeds, draws=8, at=(0.4, 0.5, 0.6), guidance=4.0):
    """How much the model's picture of each pixel differs between two prompts, from 0 to 1: the same noisy sprite goes in
    with both, `draws` times at each noise level."""
    noise, total = Noise(seeds, backend.device), 0
    for t in at:
        for _ in range(draws):
            noisy = (1 - t) * sprite + t * noise()
            v = velocity(backend, noisy, t, new, empty, guidance) - velocity(backend, noisy, t, old, empty, guidance)
            total = total + (t * v).abs().sum(1, keepdim=True)
    return total / total.amax((1, 2, 3), keepdim=True).clamp(min=1e-8)


def grow(mask, pixels):
    return F.max_pool2d(mask, 2 * pixels + 1, 1, pixels) if pixels else mask


def pieces(inside):
    """The connected pieces of a [32, 32] mask, largest first, each a list of (y, x)."""
    left = {(y, x) for y, x in torch.nonzero(inside).tolist()}
    found = []
    while left:
        queue, piece = [left.pop()], []
        while queue:
            y, x = queue.pop()
            piece.append((y, x))
            for near in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if near in left:
                    left.remove(near)
                    queue.append(near)
        found.append(piece)
    return sorted(found, key=len, reverse=True)


def clean(mask, smallest=0.25):
    """Without pieces smaller than `smallest` of the largest one, and with holes filled."""
    out = torch.zeros_like(mask)
    for row, m in zip(out, mask):
        found = pieces(m[0] > 0.5)
        for piece in found:
            if piece is found[0] or len(piece) >= max(3, smallest * len(found[0])):
                row[0][tuple(torch.tensor(piece).T)] = 1
        for hole in pieces(row[0] < 0.5):
            if not any(p in (0, 31) for spot in hole for p in spot):
                row[0][tuple(torch.tensor(hole).T)] = 1
    return out


def to_mask(difference, sprite, threshold=0.5, room=3):
    """The pixels to redraw: blurred, cut at `threshold` of the largest difference, tidied and grown by a pixel for the
    outline. What is more than four pixels from the sprite is dropped. Clear pixels within `room` of the rest join in,
    so that the new item can have another shape."""
    soft = torch.tensor([1.0, 2.0, 1.0], device=sprite.device) / 4
    soft = F.conv2d(F.pad(difference, (1, 1, 1, 1), mode="replicate"), (soft[:, None] * soft)[None, None])
    mask = grow(clean((soft >= threshold * soft.amax((1, 2, 3), keepdim=True)).float()), 1)
    body = (sprite[:, 3:] > 0).float()
    mask = mask * grow(body, 4)
    return torch.maximum(mask, grow(mask, room) * (1 - body))


HUES = {"red": 25, "orange": 55, "brown": 60, "gold": 85, "yellow": 100, "green": 140, "blue": 255, "purple": 305, "pink": 350}
GREYS = {"white": (0.85, 1.01), "grey": (0.35, 0.8), "black": (-0.01, 0.3)}


def of_colour(sprite, name):
    """The opaque pixels of a colour: by hue, within 35 degrees, or by lightness for white, grey and black (OKLab,
    https://bottosson.github.io/posts/oklab/)."""
    c = ((sprite[:, :3] + 1) / 2).clamp(0, 1).movedim(1, -1)
    c = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lms = c @ c.new_tensor([[0.4122214708, 0.2119034982, 0.0883024619], [0.5363325363, 0.6806995451, 0.2817188376],
                            [0.0514459929, 0.1073969566, 0.6299787005]])
    light, a, b = (lms.clamp(min=0) ** (1 / 3) @ c.new_tensor(
        [[0.2104542553, 1.9779984951, 0.0259040371], [0.7936177850, -2.4285922050, 0.7827717662],
         [-0.0040720468, 0.4505937099, -0.8086757660]])).unbind(-1)
    strength = (a * a + b * b).sqrt()
    if name in HUES:
        away = (torch.rad2deg(torch.atan2(b, a)) - HUES[name] + 180) % 360 - 180
        hit = (away.abs() <= 35) & (strength >= 0.05)
    else:
        low, high = GREYS[name]
        hit = (light >= low) & (light <= high) & (strength < 0.06)
    return (hit & (sprite[:, 3] > 0)).float()[:, None]


def colour_mask(mask, sprite, name):
    """For a recolour: the pixels of the old colour in and close to the mask."""
    return clean(of_colour(sprite, name) * grow(mask, 2), 0.1) * (sprite[:, 3:] > 0).float()


# Redrawing

@torch.inference_mode()
def redraw(backend, sprite, mask, prompt, empty, seeds, strength=1.0, repeats=3, keep_outline=False, steps=None,
           guidance=4.0):
    """Redraw the masked pixels of a tidy sprite with `prompt`. The others come back exactly as they were.

    strength      the noise level to start from. Below 1, the masked part starts from the sprite
    repeats       how often each step is taken again after adding its noise back (RePaint)
    keep_outline  change colours only, not which pixels are clear
    """
    device = backend.device
    change = mask.expand(-1, 4, -1, -1).clone()
    if keep_outline:
        change[:, 3] = 0
    noise, again = Noise(seeds, device)(), Noise([s + 1_000_003 for s in seeds], device)
    estimate = None

    def put_back(x, t):   # the kept pixels, as noisy as the rest
        return change * x + (1 - change) * ((1 - t) * sprite + t * noise)

    def field(x, t):
        nonlocal estimate
        v = velocity(backend, x, t, prompt, empty, guidance, estimate)
        if backend.self_cond:
            estimate = change * (x - t * v).clamp(-1, 1) + (1 - change) * sprite
        return v

    def step(x, t, below):
        v = field(x, t)
        if backend.sampler == "heun" and below > 0:
            v = (v + field(put_back(x + (below - t) * v, below), below)) / 2
        return put_back(x + (below - t) * v, below)

    grid = levels(steps or backend.steps, strength)
    x = (1 - strength) * sprite + strength * noise
    for t, below in zip(grid, grid[1:]):
        x = step(x, t, below)
        for _ in range(repeats if below > 0 else 0):
            shrink = (1 - t) / (1 - below)
            x = step(shrink * x + math.sqrt(max(t * t - (shrink * below) ** 2, 0)) * again(), t, below)
    return tidy(x)
