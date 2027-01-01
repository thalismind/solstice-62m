"""Liu et al. 2605.16789v3: whole-velocity schedule and TASU, native descending t."""

import math
import numpy as np
import torch


def indicators(v, times):
    # v: steps x rows x channels x height x width
    v = v.reshape(len(v), len(v[0]), -1).astype(np.float64)
    dt = -np.diff(times)
    assert len(dt) == len(v) - 1 and min(dt) > 0
    a = np.diff(v, axis=0) / dt[:, None, None]
    norm = np.linalg.norm(v[:-1], axis=-1)
    k = (a * v[:-1]).sum(-1) / np.maximum(norm**2, 1e-8)
    d = np.linalg.norm(a - k[:, :, None] * v[:-1], axis=-1) * dt[:, None] / np.maximum(norm, 1e-8)
    return k, d


def schedule(kdt, d, tk=0.05, td=0.50, cap=12):
    n = len(d) + 1
    steps = []
    i = 0
    while i < n:
        steps.append(i)
        h = 1
        if 2 <= i < n - 2:
            for size in range(2, min(n - 2 - i, cap) + 1):
                if sum(abs(z) for z in kdt[i : i + size]) > tk or sum(d[i : i + size]) > td:
                    break
                h = size
        i += h
    return steps


def perp(u, v):
    dims = (1, 2, 3)
    return u - v * ((u * v).sum(dims, keepdim=True) / v.square().sum(dims, keepdim=True).clamp_min(1e-8))


def advance(v, p, scale, d):
    u = perp(p, v)
    norm = lambda x: torch.linalg.vector_norm(x, dim=(1, 2, 3), keepdim=True)
    return scale * v + (d * norm(v) / norm(u).clamp_min(1e-8)) * u


class Trace:
    def __init__(self, backend, steps, table, mode):
        assert backend.guided and not backend.self_cond
        self.backend = backend
        self.device, self.guided, self.self_cond = backend.device, True, False
        self.times = torch.linspace(1, 0, steps + 1).tolist()[:-1]
        self.real = set(table["anchors"] if mode in ("ta", "reuse") else range(steps))
        self.mode = mode
        self.scale = [math.exp(z) for z in table["kdt"]]
        self.d = table["d"]
        self.i = 0
        self.calls = []

    def call(self, x, t, cond, guidance, sc):
        i = self.i
        assert t == self.times[i] and sc is None and guidance == 4
        self.i += 1
        if i == 0:
            self.initial = x
        if i in self.real:
            new = self.backend.call(x, t, cond, guidance, sc)
            self.calls.append(i)
            if self.mode == "ta" and i + 1 < len(self.times) and i + 1 not in self.real:
                self.p = perp(new - self.v, self.v)  # previous used velocity, even if predicted
            self.v = new
        elif self.mode == "ta":
            self.v = advance(self.v, self.p, self.scale[i - 1], self.d[i - 1])
        return self.v
