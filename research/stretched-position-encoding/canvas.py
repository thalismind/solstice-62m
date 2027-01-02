"""Solstice on a canvas larger than 32x32, without training: in one piece, or as overlapping 32x32 patches.

Sprites are [batch, 4, size, size] in -1..1: red, green, blue, and transparency (opaque above 0).
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model import Rotary2D, sinusoidal  # noqa: E402


def positions(size, trained, how):
    """Where each row (or column) of the canvas is, as the model counts. "extended" keeps counting past the edge it was
    trained on; "stretched" spreads the trained range over the larger canvas."""
    p = np.arange(size, dtype=np.float64)
    return p if how == "extended" else (p + 0.5) * trained / size - 0.5


def rotary(trained, size, how):
    """The model's position encoding for a size x size grid. trained: its own module, made for a smaller grid."""
    side, pair = round(trained.cos_row.shape[0] ** 0.5), trained.cos_row.shape[1]
    angle = np.outer(positions(size, side, how), 1 / 10_000 ** (np.arange(pair) / pair))
    rows, columns = np.repeat(angle, size, 0), np.tile(angle, (size, 1))
    rope = Rotary2D(size, size, pair * 4)
    for name, value in (("cos_row", np.cos(rows)), ("sin_row", np.sin(rows)),
                        ("cos_col", np.cos(columns)), ("sin_col", np.sin(columns))):
        setattr(rope, name, torch.from_numpy(value).float())
    return rope.to(trained.cos_row.device)


def forward(m, ropes, x, t, pool, tokens, mask, w=None, sc=None):
    """SolsticeGenerator.forward for any size that divides by 4. ropes: encodings for size, size / 2 and size / 4."""
    b, n = x.shape[0], x.shape[-1]
    full, half, quarter = ropes
    flat, grid = (lambda h: h.flatten(2).transpose(1, 2)), (lambda z, s: z.transpose(1, 2).reshape(b, -1, s, s))
    noisy = x
    if m.self_cond:
        x = torch.cat([x, torch.zeros_like(x) if sc is None else sc.to(x.dtype)], 1)
    mask = mask.clone()
    mask[:, 0] = True
    cond = m.time_mlp(sinusoidal(t).to(x.dtype))
    if m.w_mlp is not None and w is not None:
        cond = cond + m.w_mlp(sinusoidal(w).to(x.dtype))
    if m.pool_dim:
        cond = cond + m.pool_mlp(m.pool_norm(pool))
    text = m.text_norm(tokens)
    outer, inner = m.text_proj_outer(text), m.text_proj_inner(text)
    shared_outer = m.ada_shared_outer(cond) if m.ada_rank else None
    shared_core = m.ada_shared_core(cond) if m.ada_rank else None
    h = m.stem_conv(x)
    for block in m.stem_blocks:
        h = block(h, cond)
    skip = h
    z = flat(m.down_32(h))
    for block in m.outer_encoder:
        z = block(z, cond, half, outer, mask, shared_outer)
    skip_half = grid(z, n // 2)
    z = flat(m.down_16(skip_half))
    for i in range(m.core_loops):
        c = cond if m.loop_emb is None else cond + m.loop_emb.weight[i]
        for block in m.bottleneck:
            z = block(z, c, quarter, inner, mask, shared_core)
    z = flat(m.fuse_16(torch.cat([m.up_16(grid(z, n // 4)), skip_half], 1)))
    for i in range(m.dec_loops):
        c = cond if m.dec_loop_emb is None else cond + m.dec_loop_emb.weight[i]
        for block in m.outer_decoder:
            z = block(z, c, half, outer, mask, shared_outer)
    h = m.fuse_32(torch.cat([m.up_32(grid(z, n // 2)), skip], 1))
    if len(m.pix_blocks):
        z, pixels = flat(h), m.text_proj_pix(text)
        for block in m.pix_blocks:
            z = block(z, cond, full, pixels, mask)
        h = grid(z, n)
    for block in m.out_blocks:
        h = block(h, cond)
    out = m.out_conv(F.silu(m.out_norm(h)))
    if m.pred == "x0":
        return (noisy - out) / t.float().clamp(min=0.05).to(out.dtype)[:, None, None, None]
    return out


class Whole:
    """The model on the whole canvas at once."""

    def __init__(self, base, how="stretched"):
        self.base, self.how, self.ropes = base, how, {}

    def call(self, x, t, condition, guidance, sc=None):
        m, n, device = self.base.model, x.shape[-1], x.device
        if n not in self.ropes:
            self.ropes[n] = (rotary(m.rope_32, n, self.how) if len(m.pix_blocks) else None,
                             rotary(m.rope_16, n // 2, self.how), rotary(m.rope_8, n // 4, self.how))
        tokens, mask, pool = condition
        level = torch.full((len(x),), t, device=device)
        w = torch.full_like(level, guidance) if self.base.guided else None
        with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
            return forward(m, self.ropes[n], x, level, pool, tokens, mask, w, sc).float()


class Patches:
    """2x2 overlapping 32x32 patches. Each is a normal run of the model at the same noise level, and all of them see
    their part of the shared last estimate (`sc`). fade: blend across the overlap, or cut in the middle of it."""

    def __init__(self, base, fade=True):
        self.base, self.fade = base, fade

    def weights(self, size, start):
        """How much a patch starting at `start` counts along one side of the canvas."""
        i, overlap = torch.arange(size) + 0.5, 64 - size
        if self.fade:
            ramp = ((i - (size - 32)) + 0.5) / (overlap + 1)
            second = ramp.clamp(0, 1)
        else:
            second = (i > size / 2).float()
        return second if start else 1 - second

    def call(self, x, t, condition, guidance, sc=None):
        size, out = x.shape[-1], torch.zeros_like(x)
        for top in (0, size - 32):
            for left in (0, size - 32):
                part = (..., slice(top, top + 32), slice(left, left + 32))
                v = self.base.call(x[part], t, condition, guidance, None if sc is None else sc[part])
                share = torch.outer(self.weights(size, top), self.weights(size, left)).to(x)
                out[part] += share[part[1:]] * v
        return out


@torch.inference_mode()
def sample(base, runner, condition, empty, x, start=1.0, stop=0.0, guidance=4.0, steps=None):
    """generate.sample for any canvas: from noise level `start` to `stop`. Returns the canvas and the last estimate of
    the finished sprite."""
    steps = max(1, round((steps or base.steps) * (start - stop)))
    times = torch.linspace(start, stop, steps + 1).tolist()
    last = None

    def velocity(x, t):
        nonlocal last
        sc = last if base.self_cond else None
        v = runner.call(x, t, condition, guidance, sc)
        if not base.guided and guidance != 1 and t <= 0.75 + 1e-5:
            u = runner.call(x, t, empty, guidance, sc)
            v = u + guidance * (v - u)
        last = (x - t * v).clamp(-1, 1)
        return v

    for i, (t, after) in enumerate(zip(times, times[1:])):
        v = velocity(x, t)
        if base.sampler == "heun" and (i < steps - 1 or stop > 0):
            v = 0.5 * (v + velocity(x + (after - t) * v, after))
        x = x + (after - t) * v
    return x, last


def finer_noise(noise, fresh):
    """32x32 noise as 48x48 or 64x64 noise that keeps its broad shapes: split every value over k x k smaller ones;
    k times their mean gives it back. fresh: new noise, 96x96 for 48 (k = 3, then joined 2x2) or 64x64 for 64 (k = 2, nothing to join).
    Neighbours stay independent, as the model expects."""
    k = fresh.shape[-1] // noise.shape[-1]

    def repeat(z):
        return z.repeat_interleave(k, -1).repeat_interleave(k, -2)
    fine = repeat(noise) / k + fresh - repeat(F.avg_pool2d(fresh, k))
    return F.avg_pool2d(fine, 2) * 2 if k == 3 else fine
