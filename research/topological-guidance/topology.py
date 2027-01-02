"""Hold the number of separate parts and holes of a sprite while it is drawn.

`Topology` plugs into generate.sample(palette=...): the sampler passes it every estimate of the finished sprite, and carries
on from what it returns. The counts come from persistent homology, as in Clough et al., "A Topological Loss Function for
Deep-Learning based Image Segmentation using Persistent Homology" (https://arxiv.org/abs/1910.01877). Correcting a pretrained
diffusion model with such a loss at every step follows MacroGuide (https://arxiv.org/abs/2602.14977). The code is our own.

Sprites are [batch, 4, 32, 32] in -1..1: red, green, blue, and transparency (opaque above 0).
"""
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

EIGHT = tuple((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)
FOUR = ((-1, 0), (0, -1), (0, 1), (1, 0))


@lru_cache
def _neighbours(h, w, steps, outside=False):
    """For every pixel of an h x w picture, the pixels next to it. With `outside`, pixels of the outermost rows and
    columns also touch the outside, which is pixel h * w."""
    out = []
    for y in range(h):
        for x in range(w):
            near = [(y + a) * w + x + b for a, b in steps if 0 <= y + a < h and 0 <= x + b < w]
            out.append(near + [h * w] * (outside and len(near) < len(steps)))
    return out


def _merge(values, near, outside):
    """Add pixels from the highest value down and join neighbours. Every region is born at its highest pixel; where two
    meet, the one with the lower peak ends (the elder rule). Returns [(birth pixel, death pixel)]; the last region to
    survive has death pixel -1. `outside`: the outside of the picture is there from the start, and isn't counted."""
    n = len(values)
    parent, top = list(range(n + 1)), list(range(n + 1))
    seen, bars = [False] * (n + 1), []
    rank = [0] * (n + 1)
    order = sorted(range(n), key=values.__getitem__, reverse=True)
    for r, p in enumerate(order, 1):
        rank[p] = r
    if outside:
        seen[n] = True          # rank 0: older than every pixel

    def root(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p
    for p in order:
        seen[p] = True
        for q in near[p]:
            if seen[q]:
                a, b = root(p), root(q)
                if a != b:
                    if rank[top[a]] > rank[top[b]]:
                        a, b = b, a
                    if top[b] != p:
                        bars.append((top[b], p))
                    parent[b] = a
    if not outside:
        bars.append((order[0], -1))
    return bars


def barcode(a):
    """The parts and the holes of a picture `a` [h, w] as its threshold is lowered from high to low.

    Two lists of (length, upper pixel, lower pixel), longest first. A part appears at its brightest pixel and ends at the
    pixel where it joins a brighter part. A hole appears at the pixel that closes the ring around it and ends at its own
    darkest pixel. Parts may touch at corners (8 neighbours), so the empty space may not (4 neighbours). The brightest part
    never ends; its lower pixel is -1 and its bar goes down to 0.
    """
    h, w = a.shape
    v = np.asarray(a, dtype=np.float64).ravel()
    values = v.tolist()
    parts = [(values[b] - (values[d] if d >= 0 else 0.0), b, d) for b, d in _merge(values, _neighbours(h, w, EIGHT), False)]
    holes = [(values[d] - values[b], d, b) for b, d in _merge((-v).tolist(), _neighbours(h, w, FOUR, True), True)]
    return sorted(parts, reverse=True), sorted(holes, reverse=True)


def regions(mask, steps=EIGHT):
    """Sizes of the connected regions of a boolean picture, and whether each touches the edge."""
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    left, out = mask.copy(), []
    for y, x in zip(*np.nonzero(mask)):
        if not left[y, x]:
            continue
        left[y, x] = False
        stack, size, edge = [(y, x)], 0, False
        while stack:
            i, j = stack.pop()
            size += 1
            edge |= i in (0, h - 1) or j in (0, w - 1)
            for a, b in steps:
                k, m = i + a, j + b
                if 0 <= k < h and 0 <= m < w and left[k, m]:
                    left[k, m] = False
                    stack.append((k, m))
        out.append((size, edge))
    return out


def count(mask, part=1, hole=1):
    """(parts, holes) of a boolean picture, leaving out parts under `part` pixels and holes under `hole` pixels."""
    mask = np.asarray(mask, dtype=bool)
    parts = sum(size >= part for size, _ in regions(mask))
    holes = sum(size >= hole and not edge for size, edge in regions(~mask, FOUR))
    return parts, holes


def _kernel(sigma):
    n = max(2, round(2.5 * sigma))
    r = torch.arange(-n, n + 1, dtype=torch.float32)
    k = torch.exp(-r ** 2 / (2 * sigma ** 2))
    return k / k.sum()


class Topology:
    """parts, holes: how many of each the sprite should have; None leaves that count alone.

    The count is taken on the sprite's transparency, or, with `colour` and `ground` (two RGB colours, 0 to 255), on the
    areas painted in `colour`; `ground` is the colour around them. The guide acts at noise levels t_end to t_start, and only
    on sprites whose count is wrong. Each time it takes up to `rounds` small steps down the loss of Clough et al. (equation
    3): the longest bars, as many as were asked for, grow towards length 1, and all others shrink towards 0.
    """

    map = staticmethod(map)     # a process pool's map makes big batches faster

    def __init__(self, parts=None, holes=None, strength=0.25, rounds=8, t_end=0.6, t_start=1.0, blur=0.0, margin=0.15,
                 colour=None, ground=None, radius=110):
        self.want, self.strength, self.rounds = (parts, holes), strength, rounds
        self.t_end, self.t_start, self.blur, self.margin, self.radius = t_end, t_start, blur, margin, radius
        self.colour, self.ground = colour, ground

    def mask(self, x):
        """[batch, 32, 32] in 0..1: opacity, or how close each opaque pixel is to the colour. Above 0.5 counts as in."""
        opaque = (x[:, 3].clamp(-1, 1) + 1) / 2
        if self.colour is None:
            return opaque
        c = torch.tensor(self.colour, device=x.device, dtype=x.dtype).view(1, 3, 1, 1) / 127.5 - 1
        distance = ((x[:, :3].clamp(-1, 1) - c) ** 2).sum(1).clamp(min=1e-6).sqrt() * 127.5
        return (1 - distance / (2 * self.radius)).clamp(0, 1) * (opaque * 2).clamp(0, 1)

    def smooth(self, m):
        if not self.blur:
            return m
        k = _kernel(self.blur).to(m)
        m = F.pad(m[:, None], (len(k) // 2,) * 4, mode="replicate")
        return F.conv2d(F.conv2d(m, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))[:, 0]

    def matches(self, bars, a):
        """Does each count hold at every threshold from 0.5 - margin to 0.5 + margin?"""
        for want, kind in zip(self.want, bars):
            if want is None:
                continue
            crosses = [(a[u], 0.0 if d < 0 else a[d]) for _, u, d in kind]
            solid = sum(top > 0.5 + self.margin and low < 0.5 - self.margin for top, low in crosses)
            if solid != want or sum(top > 0.5 >= low for top, low in crosses) != want:
                return False
        return True

    def pairs(self, m):
        """The critical pixels of a batch: [(sprite, upper pixel, lower pixel, wanted)], sprites that match the target left out."""
        out, pictures = [], self.smooth(m).detach().cpu().double().numpy()
        for i, (a, bars) in enumerate(zip(pictures, self.map(barcode, pictures))):
            if not self.matches(bars, a.ravel()):
                for want, kind in zip(self.want, bars):
                    if want is not None:
                        out += [(i, u, d, j < want) for j, (length, u, d) in enumerate(kind) if length > 1e-6]
        return out

    def loss(self, m):
        """Clough et al., equation 3, for each sprite: 1 - length^2 for the bars we want, length^2 for the others."""
        found = self.pairs(m)
        total = m.new_zeros(len(m))
        if not found:
            return total, found
        i, u, d, wanted = (torch.tensor(v, device=m.device) for v in zip(*found))
        a = self.smooth(m).flatten(1)
        length = a[i, u] - torch.where(d >= 0, a[i, d.clamp(min=0)], torch.zeros_like(a[i, u]))
        return total.index_add(0, i, torch.where(wanted, 1 - length ** 2, length ** 2)), found

    def active(self, t):
        return self.t_end - 1e-6 <= t <= self.t_start + 1e-6

    def __call__(self, estimate, t):
        if not self.active(t):
            return estimate
        start = self.mask(estimate)
        m = start.clone()
        for _ in range(self.rounds):
            with torch.inference_mode(False), torch.enable_grad():      # generate.sample runs in inference mode
                z = m.clone().requires_grad_(True)
                loss, found = self.loss(z)
                if not found:
                    break
                g, = torch.autograd.grad(loss.sum(), z)
            m = (m - self.strength * g / g.abs().amax((1, 2), keepdim=True).clamp(min=1e-9)).clamp(0, 1)
        change = m - start
        out = estimate.clone()
        if self.colour is None:
            out[:, 3] = out[:, 3] + 2 * change
        else:       # towards the colour, or back to the ground
            way = torch.tensor([a - b for a, b in zip(self.colour, self.ground)], device=m.device, dtype=m.dtype) / 127.5
            out[:, :3] = out[:, :3] + change[:, None] * way.view(1, 3, 1, 1)
        return out

    def finish(self, x):
        return x


class ThroughModel:
    """A backend for generate.sample that works out the same loss's gradient through the model, at the noisy sprite, instead
    of at the estimate. The model then decides which pixels have to change together. Costs one backward pass a step."""

    def __init__(self, base, guide, strength=1.0):
        self.base, self.guide, self.push, self.backward = base, guide, strength, 0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def call(self, x, t, condition, guidance, sc=None):
        if not self.guide.active(t):
            return self.base.call(x, t, condition, guidance, sc)
        with torch.inference_mode(False), torch.enable_grad():      # generate.sample runs in inference mode
            z = x.clone().requires_grad_(True)
            condition = tuple(c.clone() for c in condition)
            v = self.base.call(z, t, condition, guidance, None if sc is None else sc.clone())
            loss, found = self.guide.loss(self.guide.mask(z - t * v))
            self.backward += 1
            g = torch.autograd.grad(loss.sum(), z)[0] if found else torch.zeros_like(x)
        size = g.pow(2).mean((1, 2, 3), keepdim=True).sqrt().clamp(min=1e-12)
        return (v + self.push * g / size / t).detach()
