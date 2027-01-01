"""Shared attention for Solstice: draw a set of sprites together, and let them look at each other.

A set is some neighbouring rows of one batch. In the chosen self-attention blocks, each sprite attends to its own positions
and to those of the set's first sprite ("anchor"), or of all the others ("mutual"). Written from StyleAligned (Hertz et al.
2023, https://arxiv.org/abs/2312.02133), which shares with the first image and also applies AdaIN.

`Shared` stands in for the model in generate.sample. model.py is unchanged.
"""
import math
from contextlib import contextmanager

import torch

STACKS = {"enc": "outer_encoder", "core": "bottleneck", "dec": "outer_decoder", "pix": "pix_blocks"}


def adain(x, anchor):
    """Move x to the anchor's mean and spread over the positions, for each channel of each head."""
    return (x - x.mean(-2, keepdim=True)) / (x.std(-2, keepdim=True) + 1e-5) * anchor.std(-2, keepdim=True) \
        + anchor.mean(-2, keepdim=True)


def _forward(layer, size, mutual, weight, positions, match):
    def forward(x, rope):
        b, n, _ = x.shape
        q, k, v = layer.qkv(x).view(b, n, 3, layer.heads, layer.hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = layer.q_norm(q), layer.k_norm(k)
        bare_q, bare_k = q, k
        q, k = rope(q, k)
        first = torch.arange(b, device=x.device) // size * size
        if match:
            q, k = adain(q, q[first]), adain(k, k[first])
            bare_q, bare_k = adain(bare_q, bare_q[first]), adain(bare_k, bare_k[first])
        if mutual:   # row i looks at the other rows of its set, in order
            step = torch.arange(1, size, device=x.device)
            others = first[:, None] + (torch.arange(b, device=x.device)[:, None] - first[:, None] + step) % size
        else:
            others = first[:, None]
        ask, keys = (q, k) if positions else (bare_q, bare_k)
        keys = keys[others].transpose(1, 2).flatten(2, 3)      # [b, heads, others * n, d]
        values = v[others].transpose(1, 2).flatten(2, 3)
        scores = torch.cat([q @ k.transpose(-1, -2), ask @ keys.transpose(-1, -2) + math.log(weight) * layer.hd ** 0.5], -1)
        if not mutual:   # the first sprite sees only itself, so it is the sprite the model draws alone
            scores[::size, :, :, n:] = -math.inf
        share = (scores.float() / layer.hd ** 0.5).softmax(-1).to(v.dtype)
        return layer.proj((share @ torch.cat([v, values], 2)).transpose(1, 2).reshape(x.shape))
    return forward


@contextmanager
def sharing(model, blocks, *how):
    layers = [block.self_attn for name in blocks for block in getattr(model, STACKS[name])]
    try:
        for layer in layers:
            layer.forward = _forward(layer, *how)
        yield
    finally:
        for layer in layers:
            layer.__dict__.pop("forward", None)


class Shared:
    """A backend for generate.sample: the rows of the batch are sets of `size` sprites, which share attention.

    blocks     enc and dec: 16x16 positions. core: 8x8. pix: every pixel
    mutual     False: look at the set's first sprite. True: look at all the others
    weight     how much the others count; 1 is as much as the sprite itself
    positions  False: score the others' keys without their rotary positions
    match      StyleAligned's AdaIN: queries and keys take the first sprite's mean and spread
    """

    def __init__(self, base, size, blocks=("enc", "dec"), mutual=False, weight=1.0, positions=True, match=False):
        if match and mutual:
            raise ValueError("match needs a first sprite to match")
        self.base, self.size, self.blocks, self.how = base, size, blocks, (mutual, weight, positions, match)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def call(self, x, t, condition, guidance, sc=None):
        if len(x) % self.size:
            raise ValueError(f"{len(x)} sprites are not whole sets of {self.size}")
        with sharing(self.base.model, self.blocks, self.size, *self.how):
            return self.base.call(x, t, condition, guidance, sc)


def agreement(x, size):
    """Per set: the mean overlap (IoU) of the outlines of every two of its sprites. 1 = all the same."""
    inside = (x[:, 3] > 0).unflatten(0, (-1, size)).flatten(2).float()
    both = inside @ inside.transpose(1, 2)
    area = inside.sum(-1)
    overlap = both / (area[:, :, None] + area[:, None] - both).clamp(min=1)
    return (overlap.sum((1, 2)) - overlap.diagonal(dim1=1, dim2=2).sum(1)) / (size * (size - 1))
