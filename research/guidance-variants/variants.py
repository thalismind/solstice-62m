"""Other forms of guidance for the sampler in generate.py, which is unchanged.

Each is written from its paper's equations, in the terms of this model. x = (1 - t) x0 + t noise, the model returns the
velocity v = noise - x0, and its estimate of the finished sprite is x0 = x - t v. v_p is the run with the prompt, v_e the
run with an empty one, and D = x0_p - x0_e.

    guidance    v = v_e + w (v_p - v_e)                                     Ho and Salimans 2022
    APG         x0 = x0_p + (w - 1) (D without its part along x0_p)         Sadat and others 2024
    CFG-Zero*   v = s v_e + w (v_p - s v_e),  s = <v_p, v_e> / |v_e|^2      Fan and others 2025
    CFG++       the guided x0 is renoised with the noise of the empty run   Chung and others 2024
    PAG         v = ... + p (v_p - v_blind)                                 Ahn and others 2024
"""
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def dot(a, b):
    return (a.flatten(1) * b.flatten(1)).sum(1).view(-1, 1, 1, 1)


def projected(x0, x0_empty, w, limit=0, momentum=0, before=None):
    """APG. Colour and transparency are split separately, which the paper doesn't do: our alpha is almost black and white.
    limit caps the length of D for each sprite, momentum adds a share of the last step's D (negative in the paper).
    Returns the guided estimate and D for the next step."""
    d = x0 - x0_empty
    if momentum and before is not None:
        d = d + momentum * before
    kept = d
    if limit:
        d = d * (limit / dot(d, d).sqrt().clamp(min=1e-8)).clamp(max=1)
    parts = []
    for c in (slice(0, 3), slice(3, 4)):
        along = x0[:, c]
        parts.append(d[:, c] - dot(d[:, c], along) / dot(along, along).clamp(min=1e-8) * along)
    return x0 + (w - 1) * torch.cat(parts, 1), kept


def zero_star(v, v_empty, w):
    """CFG-Zero*: the empty run is first scaled to fit the prompt's. Its other half, no movement in the first steps, isn't
    here: this model already starts without guidance."""
    s = dot(v, v_empty) / dot(v_empty, v_empty).clamp(min=1e-8)
    return s * v_empty + w * (v - s * v_empty)


def plus_plus(lam, t, after):
    """CFG++ as an ordinary guidance weight for the step from t to after. The step ends at (1 - after) x0 + after noise_e,
    with x0 = x - t (v_e + lam (v_p - v_e)) and noise_e = x + (1 - t) v_e, which is an ordinary step with this weight."""
    return lam * t * (1 - after) / (t - after)


@contextmanager
def blind(backend, graphs):
    """PAG's weaker run: in the 8x8 blocks, every token attends only to itself, so self-attention returns its values."""
    def forward(layer):
        def values_only(x, rope):
            return layer.proj(layer.qkv(x)[..., 2 * x.shape[-1]:])
        return values_only
    layers = [b.self_attn for b in backend.model.bottleneck]
    before, backend.graphs = getattr(backend, "graphs", {}), graphs   # a CUDA graph keeps the attention it was recorded with
    for layer in layers:
        layer.forward = forward(layer)
    try:
        yield
    finally:
        backend.graphs = before
        for layer in layers:
            del layer.forward


class Guided:
    """A backend for generate.sample that does the guidance and the self-conditioning itself.

    kind: cfg, apg, zero or plus. weight: a number, or a function of the noise level t. window: where guidance is on.
    pag: strength of PAG, in pag_window. A Guidance or Turbo model takes its weight as an input, so there only the weight
    can change.
    """
    guided, self_cond = True, False

    def __init__(self, backend, empty, kind="cfg", weight=4.0, window=(0, 0.75), pag=0, pag_window=None, limit=0, momentum=0):
        if backend.guided and (kind != "cfg" or pag):
            raise ValueError("a Guidance or Turbo model has no empty run: only its weight can change")
        self.backend, self.empty, self.kind, self.window = backend, empty, kind, window
        self.weight = weight if callable(weight) else lambda t: weight
        self.pag, self.pag_window, self.limit, self.momentum = pag, pag_window or window, limit, momentum
        self.device, self.steps, self.sampler = backend.device, backend.steps, backend.sampler
        self.estimate, self.before, self.calls, self.runs, self.graphs = None, None, 0, 0, {}

    def call(self, x, t, condition, guidance, sc=None):
        def inside(window):
            return window[0] - 1e-5 <= t <= window[1] + 1e-5

        def run(c):
            self.runs += 1
            return self.backend.call(x, t, c, self.weight(t), self.estimate)
        if self.backend.guided:
            return run(condition)
        step = self.calls // 2 if self.sampler == "heun" else self.calls
        self.calls += 1
        v = prompt = run(condition)
        seen = None
        if inside(self.window) and self.weight(t) != 1:
            empty, w = run(self.empty), self.weight(t)
            if self.kind == "apg":
                x0, self.before = projected(x - t * prompt, x - t * empty, w, self.limit, self.momentum, self.before)
                v = (x - x0) / t
            elif self.kind == "zero":
                v = zero_star(prompt, empty, w)
            elif self.kind == "plus":
                start = 1 - step / self.steps
                v = empty + plus_plus(w, start, start - 1 / self.steps) * (prompt - empty)
                seen = empty + w * (prompt - empty)   # the paper's estimate, which the next step gets to see
            else:
                v = empty + w * (prompt - empty)
        seen = v if seen is None else seen
        if self.pag and inside(self.pag_window):
            with blind(self.backend, self.graphs):
                push = self.pag * (prompt - run(condition))
            v, seen = v + push, seen + push
        if self.backend.self_cond:
            self.estimate = (x - t * seen).clamp(-1, 1)
        return v
