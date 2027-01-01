"""Reference attention for Solstice: while a sprite is drawn, let it look at a finished one.

The reference is noised to the same level as the sprites being drawn and goes through the model beside them. In the chosen
self-attention blocks, each sprite attends to its own positions and to the reference's. The reference attends only to
itself. Written from StyleAligned (Hertz et al. 2023, https://arxiv.org/abs/2312.02133), without its AdaIN step; starting it
only once the layout has formed is from MasaCtrl (Cao et al. 2023, https://arxiv.org/abs/2304.08465).

`Reference` stands in for the model in generate.sample. model.py is unchanged.
"""
import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F

STACKS = {"enc": "outer_encoder", "core": "bottleneck", "dec": "outer_decoder", "pix": "pix_blocks"}
ALL = tuple(STACKS)


def _split(layer, x, rope):
    b, n, _ = x.shape
    q, k, v = layer.qkv(x).view(b, n, 3, layer.heads, layer.hd).permute(2, 0, 3, 1, 4).unbind(0)
    return *rope(layer.q_norm(q), layer.k_norm(k)), v


def _forward(layer, sprites, which, weight):
    """A SelfAttention.forward for a batch of `sprites` sprites followed by the references; which[i] is sprite i's."""
    def forward(x, rope):
        q, k, v = _split(layer, x, rope)
        n, own, theirs = x.shape[1], slice(None, sprites), [sprites + w for w in which]
        mask = None
        if weight != 1:   # adding log(weight) to the reference's scores multiplies its share of the attention
            mask = torch.zeros(2 * n, device=x.device, dtype=q.dtype)
            mask[n:] = math.log(weight)
            mask = mask.expand(n, 2 * n)
        seen = F.scaled_dot_product_attention(q[own], torch.cat([k[own], k[theirs]], 2), torch.cat([v[own], v[theirs]], 2),
                                              attn_mask=mask)
        alone = F.scaled_dot_product_attention(q[sprites:], k[sprites:], v[sprites:])
        return layer.proj(torch.cat([seen, alone]).transpose(1, 2).reshape(x.shape))
    return forward


@contextmanager
def looking(model, blocks, sprites, which, weight):
    layers = [block.self_attn for name in blocks for block in getattr(model, STACKS[name])]
    try:
        for layer in layers:
            layer.forward = _forward(layer, sprites, which, weight)
        yield
    finally:
        for layer in layers:
            layer.__dict__.pop("forward", None)


class Reference:
    """A backend for generate.sample whose sprites look at `reference` [R, 4, 32, 32] at noise level `until` and below.

    prompt   the references' own prompts, encoded, one row each
    which    the reference of each sprite, by number (default: all the first)
    blocks   enc and dec: 16x16 positions. core: 8x8. pix: every pixel
    weight   how much the reference counts: 0 is off, 1 is as much as the sprite itself
    until    1 looks at every step; 0.6 leaves the first steps, which set the pose, to the prompt
    """

    def __init__(self, base, reference, prompt, which=None, blocks=("enc", "dec"), weight=1.0, until=0.6, seed=7919):
        self.base, self.reference, self.prompt, self.which = base, reference, prompt, which
        self.blocks, self.weight, self.until = blocks, weight, until
        self.noise = torch.cat([torch.randn((1, 4, 32, 32), generator=torch.Generator(base.device).manual_seed(seed),
                                            device=base.device)] * len(reference))

    def __getattr__(self, name):
        return getattr(self.base, name)

    def call(self, x, t, condition, guidance, sc=None):
        if self.weight == 0 or t > self.until + 1e-6:
            return self.base.call(x, t, condition, guidance, sc)
        n, which = len(x), self.which or [0] * len(x)
        both = torch.cat([x, (1 - t) * self.reference + t * self.noise])
        condition = tuple(torch.cat([c.expand(n, *c.shape[1:]), p]) for c, p in zip(condition, self.prompt))
        if self.base.self_cond:   # the model's last estimate of each sprite; for a reference, the sprite itself
            sc = torch.cat([torch.zeros_like(x) if sc is None else sc, self.reference])
        with looking(self.base.model, self.blocks, n, which, self.weight):
            return self.base.call(both, t, condition, guidance, sc)[:n]


def same_colours(reference, x):
    """Per sprite: the share of its opaque pixels whose colour, cut to 4 bits per channel, is also in its reference."""
    def colours(s):
        rgb = ((s[:3].clamp(-1, 1) + 1) * 127.5).round().long()[:, s[3] > 0] // 16
        return rgb[0] * 256 + rgb[1] * 16 + rgb[2]
    out = []
    for a, b in zip(reference, x):
        mine = colours(b)
        out.append(torch.isin(mine, colours(a)).float().mean() if len(mine) else torch.tensor(0.0))
    return torch.stack([o.cpu() for o in out])


def same_outline(reference, x):
    """Per sprite: the overlap (IoU) of its outline with its reference's. Near 1 in another view means a copied pose."""
    a, b = reference[:, 3] > 0, x[:, 3] > 0
    return ((a & b).sum((1, 2)) / (a | b).sum((1, 2)).clamp(min=1)).cpu()
