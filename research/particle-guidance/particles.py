"""Particle guidance for Solstice 62M: in the first steps, the sprites of a batch push each other apart.

The push acts on the model's estimate of the finished sprites, x0 = x - t v. Each sprite gets features f (its blurred
outline, say), and an RBF kernel says how alike two sprites are: k = exp(-|f_i - f_j|^2 / h), h = median distance^2 / log n
(arXiv 2310.13102, section 5). The estimate then moves in the direction that lowers the summed kernel.

Ours: working on x0, scaling the push so that its root mean square over the batch is `strength`, stopping after a few
steps, the outline and colour features, moving the core features in place, and keeping the push off the canvas edge.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

FEATURES = ("outline", "centred-outline", "colour", "pixels", "core", "core-inside", "eddy")


@dataclass
class Push:
    """feature: one of FEATURES. steps: how many of Turbo's 20 steps it acts in (other step counts use the same noise
    levels). margin: outer pixels where it may not add opacity; 0 turns that off."""
    feature: str = "outline"
    strength: float = 1.0
    steps: int = 6
    margin: int = 2

    def acts(self, t):
        return self.strength > 0 and t > 1 - (self.steps - 0.5) / 20


def kernel(f):
    """(kernel with a zero diagonal, bandwidth) for features [n, d]."""
    n, square = len(f), (f * f).sum(1)
    distance = (square[:, None] + square[None] - 2 * f @ f.T).clamp(min=0)
    others = ~torch.eye(n, dtype=torch.bool, device=f.device)
    h = distance.detach()[others].sqrt().median().clamp(min=1e-6) ** 2 / math.log(n)
    return torch.exp(-distance / h) * others, h


def energy(f):
    return kernel(f)[0].sum() / 2


def unit(g):
    return g / g.pow(2).mean().sqrt().clamp(min=1e-12)


def blur(a, sigma=1.5):
    r = torch.arange(-4, 5, dtype=a.dtype, device=a.device)
    g = torch.exp(-r ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return F.conv2d(F.conv2d(a, g.view(1, 1, 1, -1), padding=(0, 4)), g.view(1, 1, -1, 1), padding=(4, 0))


def outline(x0):
    return blur(x0[:, 3:].clamp(-1, 1)).flatten(1)


def centred_outline(x0):
    """The outline after moving its centre of mass to the middle, so that sliding the sprite about gains nothing."""
    a = (x0[:, 3:].clamp(-1, 1) + 1) / 2
    n = a.shape[-1]
    mass, at = a.sum((1, 2, 3)).clamp(min=1e-3), (torch.arange(n, device=a.device, dtype=a.dtype) * 2 + 1) / n - 1
    cx, cy = (a.sum((1, 2)) * at).sum(1) / mass, (a.sum((1, 3)) * at).sum(1) / mass
    one, zero = torch.ones_like(cx), torch.zeros_like(cx)
    move = torch.stack([torch.stack([one, zero, cx], 1), torch.stack([zero, one, cy], 1)], 1)
    return blur(F.grid_sample(a, F.affine_grid(move, a.shape, align_corners=False), align_corners=False)).flatten(1)


def colour(x0):
    """Mean and spread of the colours inside the outline."""
    w = torch.sigmoid(6 * x0[:, 3:]).detach()
    w = w / w.sum((2, 3), keepdim=True).clamp(min=1e-3)
    mean = (w * x0[:, :3]).sum((2, 3), keepdim=True)
    return torch.cat([mean.flatten(1), ((w * (x0[:, :3] - mean) ** 2).sum((2, 3)) + 1e-4).sqrt()], 1)


# feature -> (function of x0, the channels it may move)
ON_X0 = {"outline": (outline, slice(3, 4)), "centred-outline": (centred_outline, slice(3, 4)),
         "colour": (colour, slice(0, 3)), "pixels": (lambda x0: x0.clamp(-1, 1).flatten(1), slice(0, 4))}


def push_x0(name, x0):
    """The unit push on x0 for one of ON_X0."""
    f, channels = ON_X0[name]
    with torch.enable_grad():
        z = x0.detach().clone().requires_grad_(True)
        g, = torch.autograd.grad(energy(f(z)), z)
    out = torch.zeros_like(x0)
    out[:, channels] = -unit(g[:, channels])
    return out


def eddy(x, v, t):
    """EDDY (arXiv 2605.06553), equation 17 in closed form, summed over the other sprites. The kernel works on 8x8 block
    means of the noisy transparency, and v^(j) is sprite j's own drift. It needs start noise from `coupled`."""
    n, drift, score = len(x), -v, -(x + (1 - t) * v) / t

    def blocks(a):           # orthonormal: each block's sum over 4
        return F.avg_pool2d(a[:, 3:], 4).flatten(1) * 4
    p, pd, ps = blocks(x), blocks(drift), blocks(score)
    k, h = kernel(p)
    a, d = 2 / h, p.shape[1]
    along_drift = p @ pd.T - (p * pd).sum(1)[None]          # <p_i - p_j, drift_j>
    along_score = (p * ps).sum(1)[:, None] - ps @ p.T       # <p_i - p_j, score_i>
    whole = a * k * (along_score + d - a * torch.cdist(p, p).pow(2))
    apart = a * k * (a * along_drift - score.flatten(1) @ drift.flatten(1).T)
    psi = torch.einsum("ij,jchw->ichw", whole, drift)
    low = apart.sum(1, keepdim=True) * p - apart @ p - a * k @ pd
    psi[:, 3:] += F.interpolate(low.view(n, 1, 8, 8), scale_factor=4, mode="nearest") / 4
    return psi


def coupled(noise):
    """EDDY's start noise (equation 33): the batch mean is taken out, each sprite's own noise stays standard normal."""
    n = len(noise)
    return math.sqrt(n / (n - 1)) * (noise - noise.mean(0, keepdim=True))


def off_edge(push, margin):
    if not margin:
        return push
    edge = torch.ones_like(push[:1, :1])
    edge[..., margin:-margin, margin:-margin] = 0
    return torch.cat([push[:, :3], push[:, 3:] - edge * push[:, 3:].clamp(min=0)], 1)


class _Stop(Exception):
    pass


class Core:
    """The 8x8 core features on their way to the decoder: read them, or move them in place."""

    def __init__(self, model):
        self.move, self.read, self.seen = 0.0, False, None
        self.handle = model.up_16.register_forward_pre_hook(self._hook)

    def _hook(self, module, args):
        z = args[0]
        if self.read:
            self.seen = z
            raise _Stop          # the gradient doesn't need the decoder
        if self.move:
            f = z.float().flatten(1)
            k, _ = kernel(f)
            spread = (f - f.mean(0)).pow(2).mean().sqrt()
            f = f + self.move * spread * unit(k.sum(1, keepdim=True) * f - k @ f)
            return (f.view_as(z).to(z.dtype),)
        return None

    def gradient(self, call, x):
        """The direction in x that makes the core features less alike: one more pass through encoder and core, and back."""
        self.read = True
        with torch.enable_grad():
            x = x.detach().clone().requires_grad_(True)
            try:
                call(x)
            except _Stop:
                g, = torch.autograd.grad(energy(self.seen.float().flatten(1)), x)
        self.read, self.seen = False, None
        return -unit(g.float())


@torch.no_grad()
def sample(backend, condition, empty, noise, pushes=(), guidance=4.0, steps=None):
    """generate.sample for one prompt, with pushes (a list of Push). condition and empty have one row per sprite.
    Returns (sprites, model runs per sprite). The extra passes of "core" aren't in that count."""
    steps = steps or backend.steps
    ts, last, runs, x = torch.linspace(1, 0, steps + 1).tolist(), None, 0, noise
    if any(p.feature == "eddy" for p in pushes):
        x = coupled(x)
    core = Core(backend.model) if any(p.feature.startswith("core") for p in pushes) else None

    def velocity(x, t):
        nonlocal last, runs
        on, move = [p for p in pushes if p.acts(t)], torch.zeros_like(x)
        for p in on:
            if p.feature == "core":
                move += p.strength * off_edge(core.gradient(lambda z: backend.call(z, t, condition, guidance, last), x), p.margin)
            elif p.feature == "core-inside":
                core.move = p.strength
        v = backend.call(x, t, condition, guidance, last)
        runs += 1
        if core:
            core.move = 0.0
        if not backend.guided and guidance != 1.0 and t <= 0.75 + 1e-5:
            plain = backend.call(x, t, empty, guidance, last)
            runs += 1
            v = plain + guidance * (v - plain)
        for p in on:
            if p.feature in ON_X0:
                move += p.strength * off_edge(push_x0(p.feature, x - t * v), p.margin)
            elif p.feature == "eddy":
                move += p.strength * unit(eddy(x, v, t))
        if on:
            v = v - move / t
        if backend.self_cond:
            last = (x - t * v).clamp(-1, 1)
        return v
    try:
        for i, (t0, t1) in enumerate(zip(ts, ts[1:])):
            v = velocity(x, t0)
            if backend.sampler == "heun" and i < steps - 1:
                v = 0.5 * (v + velocity(x + (t1 - t0) * v, t1))
            x = x + (t1 - t0) * v
    finally:
        if core:
            core.handle.remove()
    return x, runs
