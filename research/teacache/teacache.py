"""TeaCache (Liu et al., arXiv:2411.19108v2) for Solstice Guidance 40."""

import numpy as np
import torch
import torch.nn.functional as F
from model import sinusoidal


def relative(current, previous):
    return (current.float() - previous.float()).abs().mean() / previous.float().abs().mean().clamp_min(1e-12)


def predicted(coef, change):
    value = 0.0
    for a in coef:
        value = a + change * value
    return max(0.0, value)


def anchors(estimates, delta):
    total, ids = 0.0, [0]
    for i, x in enumerate(estimates, 1):
        total += x
        if total >= delta or i == len(estimates):
            ids.append(i)
            total = 0.0
    return ids


def calibrate(dense):
    # Axes: calibration pack, transition, [raw change, modulated change, residual change].
    x = np.asarray(dense, dtype=float)
    coef = np.polyfit(x[:, :, 1].ravel(), x[:, :, 2].ravel(), 4).tolist()
    estimates = [[predicted(coef, v) for v in row] for row in x[:, :, 1]]

    def distance(delta):
        return abs(sum(len(anchors(e, delta)) for e in estimates) - 11 * len(estimates))

    delta = min(np.linspace(0, max(map(sum, estimates)), 1001).tolist(), key=distance)
    return coef, delta


def fixed(count):
    if not 2 <= count <= 40:
        raise ValueError("refresh both endpoints")
    return np.rint(np.linspace(0, 39, count)).astype(int).tolist()


class Cache:
    """One solve, one packed decision. The cache spans encoder, core and decoder only."""

    def __init__(self, model, mode, coef=None, delta=None, indices=None):
        assert mode in ("dense", "tea", "fixed") and model.pred == "x0" and not model.ada_rank
        self.model, self.mode = model, mode
        self.coef, self.delta, self.indices = coef, delta, indices
        self.calls, self.change, self.trace = [], [], []
        self.i, self.total = 0, 0.0
        self.drift = []

    def apply(self, z, cond, compute):
        i = self.i
        self.i += 1
        if self.mode == "fixed":
            refresh = i in self.indices
        else:
            block = self.model.outer_encoder[0]
            shift, scale = block.modulation(cond).chunk(6, -1)[:2]
            mod = block.norm_in(z) * (1 + scale[:, None]) + shift[:, None]
            refresh = True
            if i:
                diff = relative(mod, self.mod)
                if self.mode == "tea":
                    x = diff.item()  # includes device sync in the adaptive timer
                    self.change.append(x)
                    self.total += predicted(self.coef, x)
                    refresh = self.total >= self.delta or i == 39
                else:
                    self.change.append(torch.stack([relative(z, self.raw), diff]))
            self.mod = mod
        if not refresh:
            return (z.float() + self.residual).to(z.dtype)
        self.total = 0.0
        self.calls.append(i)
        out = compute(z)
        residual = out.float() - z.float()
        if self.mode == "dense":
            if i:
                self.trace.append(torch.cat([self.change[-1], relative(residual, self.residual)[None]]))
            if self.coef is not None:
                if i:
                    self.total_dense += predicted(self.coef, diff.item())
                    self.drift.append([i, self.last, self.total_dense, relative(residual, self.anchor).item()])
                if not i or self.total_dense >= self.delta or i == 39:
                    self.anchor, self.total_dense, self.last = residual, 0.0, i
            self.raw = z
        self.residual = residual
        return out

    def forward(self, x, t, pool, tokens, mask, w=None, sc=None, *, core_loops=None):
        # Same computation as the public generator outside the bracketed stack.
        assert sc is None and core_loops is None and w is not None
        m = self.model
        b = len(x)
        initial = x
        if m.self_cond:
            x = torch.cat([x, torch.zeros_like(x)], 1)
        mask = mask.clone()
        mask[:, 0] = True
        cond = m.time_mlp(sinusoidal(t).to(x.dtype)) + m.w_mlp(sinusoidal(w).to(x.dtype))
        cond = cond + m.pool_mlp(m.pool_norm(pool))
        tokens = m.text_norm(tokens)
        h = m.stem_conv(x)
        for block in m.stem_blocks:
            h = block(h, cond)
        skip = h
        z = m.down_32(h).flatten(2).transpose(1, 2)

        def compute(z):
            outer, inner = m.text_proj_outer(tokens), m.text_proj_inner(tokens)
            for block in m.outer_encoder:
                z = block(z, cond, m.rope_16, outer, mask)
            s = z.transpose(1, 2).reshape(b, m.outer_dim, 16, 16)
            z = m.down_16(s).flatten(2).transpose(1, 2)
            for loop in range(m.core_loops):
                c = cond + m.loop_emb.weight[loop]
                for block in m.bottleneck:
                    z = block(z, c, m.rope_8, inner, mask)
            h = m.up_16(z.transpose(1, 2).reshape(b, m.core_dim, 8, 8))
            z = m.fuse_16(torch.cat([h, s], 1)).flatten(2).transpose(1, 2)
            for loop in range(m.dec_loops):
                c = cond + m.dec_loop_emb.weight[loop]
                for block in m.outer_decoder:
                    z = block(z, c, m.rope_16, outer, mask)
            return z

        z = self.apply(z, cond, compute)
        h = m.up_32(z.transpose(1, 2).reshape(b, m.outer_dim, 16, 16))
        h = m.fuse_32(torch.cat([h, skip], 1))
        z = h.flatten(2).transpose(1, 2)
        pix = m.text_proj_pix(tokens)
        for block in m.pix_blocks:
            z = block(z, cond, m.rope_32, pix, mask)
        h = z.transpose(1, 2).reshape(b, -1, 32, 32)
        for block in m.out_blocks:
            h = block(h, cond)
        out = m.out_conv(F.silu(m.out_norm(h)))
        return (initial - out) / t.float().clamp(min=0.05).to(out.dtype)[:, None, None, None]
