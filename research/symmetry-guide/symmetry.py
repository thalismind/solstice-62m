"""Make a sprite symmetric while it is drawn: average the model's estimate of it with its own mirror image.

`Mirror` plugs into generate.sample(palette=...): the sampler passes it every estimate of the finished sprite, and carries
on from what it returns. `BothWays` is the method it was compared with, which also asks the model about the mirrored
sprite. It stands in for the model, and follows Visual Anagrams (Geng, Park and Owens 2023, https://arxiv.org/abs/2311.17919).

Sprites are [batch, 4, 32, 32] in -1..1: red, green, blue, and transparency (opaque above 0).
"""
import re

import torch


def mirrored(x, axis=None):
    """x flipped left to right: about the middle of the canvas, or about each sprite's own `axis`, in half pixels
    (31 is the middle). Columns that come from outside the canvas are empty."""
    if axis is None:
        return x.flip(-1)
    columns = axis[:, None] - torch.arange(x.shape[-1], device=x.device)
    inside = (columns >= 0) & (columns < x.shape[-1])
    out = torch.gather(x, 3, columns.clamp(0, x.shape[-1] - 1)[:, None, None].expand_as(x))
    empty = torch.tensor([0.0, 0, 0, -1], device=x.device, dtype=x.dtype).view(1, 4, 1, 1)
    return torch.where(inside[:, None, None], out, empty)


def own_axis(x):
    """The middle of each sprite's opaque columns, in half pixels; the middle of the canvas for an empty sprite."""
    axis = []
    for columns in (x[:, 3] > 0).any(1):
        used = columns.nonzero()
        axis.append(int(used[0] + used[-1]) if len(used) else x.shape[-1] - 1)
    return torch.tensor(axis, device=x.device)


class Mirror:
    """strength 1 makes the estimate exactly symmetric at noise levels t_end to t_start; below that, the model is free."""

    def __init__(self, strength=1.0, t_end=0.5, t_start=1.0, centre="canvas"):
        self.strength, self.t_end, self.t_start, self.centre = strength, t_end, t_start, centre

    def __call__(self, estimate, t):
        if not self.t_end - 1e-6 <= t <= self.t_start + 1e-6:
            return estimate
        other = mirrored(estimate, own_axis(estimate) if self.centre == "sprite" else None)
        return estimate + self.strength * (other - estimate) / 2

    def finish(self, x):
        return x


def swap_sides(prompt):
    """The prompt of the mirrored sprite: left and right change places."""
    return re.sub(r"\b(left|right)\b", lambda m: {"left": "right", "right": "left"}[m[0]], prompt)


class BothWays:
    """A backend for generate.sample. From t_start to t_end it runs the model on the sprite and on its mirror image,
    turns the second answer back, and averages the two."""

    def __init__(self, base, prompt, swapped, t_end=0.5, t_start=1.0):
        self.base, self.prompt, self.swapped, self.t_end, self.t_start = base, prompt, swapped, t_end, t_start

    def __getattr__(self, name):
        return getattr(self.base, name)

    def call(self, x, t, condition, guidance, sc=None):
        v = self.base.call(x, t, condition, guidance, sc)
        if not self.t_end - 1e-6 <= t <= self.t_start + 1e-6:
            return v
        # the empty prompt of classifier-free guidance has no sides to swap
        other = self.swapped if torch.equal(condition[0], self.prompt[0].expand_as(condition[0])) else condition
        other = tuple(c.expand(len(x), *c.shape[1:]) for c in other)
        back = self.base.call(x.flip(-1), t, other, guidance, None if sc is None else sc.flip(-1)).flip(-1)
        return (v + back) / 2


def symmetry(x):
    """How symmetric each outline is about the middle of the canvas: overlap with its mirror image (IoU, 1 = exactly)."""
    a = x[:, 3] > 0
    b = a.flip(-1)
    return (a & b).sum((1, 2)) / (a | b).sum((1, 2)).clamp(min=1)
