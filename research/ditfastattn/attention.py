"""DiTFastAttn mechanisms on Solstice self-attention only (Yuan et al., §§3.2–3.4)."""

from collections import Counter

import torch
import torch.nn.functional as F


def qkv(m, x, rope):
    b, n, d = x.shape
    q, k, v = m.qkv(x).view(b, n, 3, m.heads, m.hd).permute(2, 0, 3, 1, 4).unbind(0)
    q, k = rope(m.q_norm(q), m.k_norm(k))
    return q, k, v


def attend(m, vectors, window=0):
    q, k, v = vectors
    b, h, n, d = q.shape
    if window:
        assert n % window == 0

        def split(x):
            return x.reshape(b, h, n // window, window, d).transpose(1, 2).reshape(-1, h, window, d)

        q, k, v = map(split, vectors)
    out = F.scaled_dot_product_attention(q, k, v)
    return m.proj(out.transpose(1, 2).reshape(b, n, h * d))


class Adapter:
    def __init__(self, model):
        self.modules = {}
        for group, blocks in [
            ("enc", model.outer_encoder),
            ("core", model.bottleneck),
            ("dec", model.outer_decoder),
            ("pixel", model.pix_blocks),
        ]:
            for i, block in enumerate(blocks):
                m = block.self_attn
                name = f"{group}.{i}"
                self.modules[name] = m
                m.forward = self.wrap(name, m)
        self.reset("dense")

    def reset(self, mode):
        self.mode = mode
        self.cache, self.tape, self.counts = {}, {}, Counter()

    def begin(self, step, branch):
        self.step, self.branch, self.seen = step, branch, Counter()

    def wrap(self, name, m):
        def forward(x, rope):
            site = (name, self.seen[name])
            self.seen[name] += 1
            self.counts["sites"] += 1
            key = (site, self.branch)
            if self.mode == "bypass":
                return self.cache[key]
            if self.mode == "asc" and self.branch == "u":
                return self.cache[site, self.step]
            if self.mode == "ast" and self.step % 2:
                return self.cache[key, self.step - 1]
            vectors = qkv(m, x, rope)
            if self.mode == "skip_sdpa":
                return m.proj(self.cache[key, "raw"])
            windowed = self.mode == "wa" and x.size(1) > 64
            if windowed:
                local = attend(m, vectors, 64)
                self.counts["local"] += 1
                if self.step % 2:
                    return local + self.cache[key, self.step - 1]
            self.counts["full"] += 1
            if self.mode == "fill":
                b, n, d = x.shape
                raw = F.scaled_dot_product_attention(*vectors).transpose(1, 2).reshape(b, n, d)
                out = m.proj(raw)
                self.cache[key], self.cache[key, "raw"] = out, raw
            else:
                out = attend(m, vectors)
            if self.mode == "asc" and self.step >= 2:
                self.cache[site, self.step] = out
            elif self.mode == "ast":
                self.cache[key, self.step] = out
            elif windowed:
                self.cache[key, self.step] = out - local
            if self.mode in ("dense", "ast", "asc", "wa"):
                self.tape[self.step, self.branch, site] = (x, rope, out)
            return out

        return forward
