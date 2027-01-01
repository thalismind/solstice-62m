"""Give a finished sprite new colours or a new material: hold one part of it while a prompt draws the rest.

`Hold` plugs into generate.sample(palette=...): the sampler passes it every estimate of the finished sprite, and carries
on from what it returns. `Split` and `Switch` are the two-prompt methods it was compared with; they stand in for the model.

Sprites are [batch, 4, 32, 32] in -1..1: red, green, blue, and transparency (opaque above 0).
"""
import torch
import torch.nn.functional as F


def brightness(x):
    """0..1, the plain mean of red, green and blue."""
    return (x[:, :3].mean(1, keepdim=True).clamp(-1, 1) + 1) / 2


def average(values, inside):
    return (values * inside).sum((1, 2, 3), keepdim=True) / inside.sum((1, 2, 3), keepdim=True).clamp(min=1)


def recolour(estimate, source, strength=0.7, match=True):
    """The source's outline, and most of its light and dark. The colour stays with the prompt."""
    inside = (source[:, 3:] > 0).float()
    target = brightness(source)
    if match:   # a dark sprite may turn yellow: scale the whole target to the brightness the prompt is heading for
        gain = average(brightness(estimate), inside) / average(target, inside).clamp(min=0.02)
        # at most 6 times brighter, as in the current nodes; the results in README.md were made with at most 3
        target = (target * gain.clamp(0.4, 6)).clamp(0, 1)
    change = (target * 2 - 1) - estimate[:, :3].mean(1, keepdim=True)
    return torch.cat([(estimate[:, :3] + strength * change) * inside, inside * 2 - 1], 1)


def retexture(estimate, source, dark=0.25):
    """The source's silhouette and the dark pixels along its edge. Everything inside stays with the prompt.
    dark=0 keeps none of the edge (76.9% in README.md), dark=2 all of it (78.0%)."""
    inside = (source[:, 3:] > 0).float()
    outside = F.pad(1 - inside, (1, 1, 1, 1), value=1.0)
    beside = torch.maximum(F.max_pool2d(outside, (3, 1), 1)[..., 1:-1], F.max_pool2d(outside, (1, 3), 1)[..., 1:-1, :])
    outline = inside * beside * (brightness(source) < dark)
    rgb = estimate[:, :3] * inside * (1 - outline) + source[:, :3] * outline
    return torch.cat([rgb, inside * 2 - 1], 1)


GUIDES = {"recolour": recolour, "retexture": retexture}


class Hold:
    """Apply a guide from pure noise (t = 1) down to t = t_end; the model finishes alone."""

    def __init__(self, guide, source, t_end=0.2):
        self.guide, self.source, self.t_end = guide, source, t_end

    def __call__(self, estimate, t):
        return estimate if t < self.t_end - 1e-6 else self.guide(estimate, self.source.to(estimate))

    def finish(self, x):
        return x


class TwoPrompts:
    """A backend for generate.sample that also knows the source's prompt. Give sample() `new` as its condition."""

    def __init__(self, base, old, new):
        self.base, self.old, self.new = base, old, new
        self.device, self.guided, self.self_cond = base.device, base.guided, base.self_cond

    def call(self, x, t, condition, guidance, sc=None):
        if condition[0] is not self.new[0]:   # the empty prompt of classifier-free guidance
            return self.base.call(x, t, condition, guidance, sc)
        return self.combine(t, lambda c: self.base.call(x, t, c, guidance, sc))


class Switch(TwoPrompts):
    """The source's prompt down to t = 0.75, then the new one."""

    def combine(self, t, run):
        return run(self.old if t > 0.75 + 1e-5 else self.new)


class Split(TwoPrompts):
    """Factorized Diffusion: each prompt fills its own part of the sprite, at two model runs a step. The parts are
    linear, so mixing the model's predictions is the same as mixing noise estimates."""

    def __init__(self, base, old, new, task):
        super().__init__(base, old, new)
        self.task = task

    def combine(self, t, run):
        old, new = run(self.old), run(self.new)
        rgb = new[:, :3]
        if self.task == "recolour":   # grey from the source's prompt, the colour left over from the new one
            rgb = rgb - rgb.mean(1, keepdim=True) + old[:, :3].mean(1, keepdim=True)
        return torch.cat([rgb, old[:, 3:]], 1)


def same_shape(source, x):
    """Two parts of the success check, per sprite: outline overlap (IoU) and how well light and dark line up."""
    a, b = source[:, 3] > 0, x[:, 3] > 0
    overlap = (a & b).sum((1, 2)) / (a | b).sum((1, 2)).clamp(min=1)
    shading = []
    for i, both in enumerate(a & b):
        pair = torch.stack([brightness(v[i:i + 1])[0, 0][both] for v in (source, x)])
        shading.append(torch.corrcoef(pair)[0, 1] if both.sum() > 1 else torch.tensor(0.0))
    return overlap, torch.stack([s.to(overlap) for s in shading])
