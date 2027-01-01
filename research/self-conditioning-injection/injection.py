"""Put a sprite into the model's self-conditioning input.

Solstice sees its own last estimate of the finished sprite as an extra input (self-conditioning, Chen, Zhang and Hinton
2022). Here part of that input is replaced by a sprite of ours for the first steps:

    seen = (1 - amount) estimate + amount sprite

The first step has no estimate yet and sees zeros, so there it is amount x sprite. The sampler in generate.py is unchanged.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class Injected:
    """A backend for generate.sample that adds the sprite and does the ordinary guidance. steps: how many get the sprite."""
    guided, self_cond = True, True

    def __init__(self, backend, empty, sprite, amount=1.0, steps=15):
        if backend.guided or not backend.self_cond:
            raise ValueError("this needs the Regular model, which uses its own estimate while it draws")
        self.backend, self.empty, self.sprite, self.amount, self.first = backend, empty, sprite, amount, steps
        self.device, self.steps, self.sampler, self.calls = backend.device, backend.steps, backend.sampler, 0

    def call(self, x, t, condition, guidance, sc=None):
        step = self.calls // 2 if self.sampler == "heun" else self.calls
        self.calls += 1
        if step < self.first:
            sc = torch.zeros_like(x) if sc is None else sc
            sc = sc + self.amount * (self.sprite.to(x) - sc)
        v = self.backend.call(x, t, condition, guidance, sc)
        if guidance != 1 and t <= 0.75 + 1e-5:
            empty = self.backend.call(x, t, self.empty, guidance, sc)
            v = empty + guidance * (v - empty)
        return v


def outline(x):
    """Which pixels are opaque, for sprites in the model's form [n, 4, 32, 32]."""
    return x[:, 3] > 0


def overlap(x, source):
    """IoU of the outlines, sprite by sprite."""
    a, b = outline(x), outline(source)
    return (a & b).flatten(1).sum(1) / (a | b).flatten(1).sum(1).clamp(min=1)


def dark_edge(x):
    """Share of the opaque pixels on the outline that are dark (mean of red, green and blue below a quarter). Our sprites
    have a dark outline, so a drop means a broken or missing one."""
    a = torch.nn.functional.pad(outline(x), (1, 1, 1, 1))
    inside = a[:, :-2, 1:-1] & a[:, 2:, 1:-1] & a[:, 1:-1, :-2] & a[:, 1:-1, 2:]
    edge = outline(x) & ~inside
    dark = (x[:, :3].clamp(-1, 1).mean(1) + 1) / 2 < 0.25
    return (edge & dark).flatten(1).sum(1) / edge.flatten(1).sum(1).clamp(min=1)
