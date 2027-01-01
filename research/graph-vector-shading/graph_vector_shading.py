"""Target-only pixel graphs and unit contour segments for small Solstice sprites.

Straight RGBA [B,4,H,W] in -1..1 as in solstice_data.Pack.batch. CPU prototype:
connectivity is discrete and built per target, never from the prediction. No
sampling change. Run from the repository root with this folder on sys.path.
"""
from collections import defaultdict
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from palette import oklab


class Shading(NamedTuple):
    graph: torch.Tensor
    vector: torch.Tensor


def _features(image):
    # Pad with transparent pixels so border segments have an outside sample.
    rgba = F.pad((image.float() + 1) / 2, (1, 1, 1, 1)).movedim(0, -1).reshape(-1, 4)
    # Lift black by a sub-code value: palette.oklab's cube root has an infinite
    # derivative at zero. Preserve a slope at black, including on ink pixels.
    lab = oklab((rgba[:, :3].clamp(0, 1) + 1e-4) / 1.0001)
    return lab, rgba[:, 3]


def _stencil(lab, alpha, stride, ink_l, chroma_gap):
    """Flattened padded indices. One 4-connected component approximates one material.

    Join non-ink neighbours close in OKLab (a,b); a chain can join two similar
    materials or split a hue-shifting ramp. No minimum area or global palette.
    """
    opaque = alpha > 0.5
    fill = opaque & (lab[:, 0] >= ink_l)
    steps = (1, -1, stride, -stride)
    # Out-of-row wrap is impossible: the outermost row and column are padding.
    links = {}
    for step in steps:
        other = np.roll(fill, -step)
        delta = lab[:, 1:] - np.roll(lab[:, 1:], -step, axis=0)
        links[step] = fill & other & ((delta ** 2).sum(1) <= chroma_gap ** 2)

    # A side is a unit segment through the midpoint of inside/outside centres,
    # perpendicular to the inward unit normal (the signed index step n).
    silhouette = [(p, p - n) for p in np.flatnonzero(opaque) for n in steps if not opaque[p - n]]
    ink = []
    ramps, profiles = [], []
    seen = set()
    for start in np.flatnonzero(fill):
        if start in seen:
            continue
        edges = defaultdict(list)
        rays = []
        stack = [start]
        seen.add(start)
        while stack:
            p = stack.pop()
            for n in steps:
                q = p - n
                if links[-n][p]:
                    if q not in seen:
                        seen.add(q)
                        stack.append(q)
                    if p < q:
                        # Orient by target swatch, then compare each signed
                        # transition in place, even for a repeated pair.
                        a, b = tuple(lab[p]), tuple(lab[q])
                        if a != b:
                            edges[min(a, b), max(a, b)].append((p, q) if a < b else (q, p))
                    continue
                if opaque[q] and not fill[q]:
                    ink.append((p, q))
                # Follow the segment normal from the first fill pixel through
                # the same material. Never jump a hole, ink line or seam.
                ray = []
                r = p
                while links[n][r]:
                    r += n
                    ray.append((p, r))
                if ray:
                    rays.append(ray)
        if edges:
            ramps.append(list(edges.values()))
        if rays:
            profiles.append(rays)
    return ramps, profiles, silhouette, ink


def _mismatch(error, groups):
    """Mean squared signed-difference residual, equal components, then equal
    swatch pairs (or segments), then equal contacts (or depths) within each.
    """
    if not groups:
        return error.sum() * 0
    pairs, weights = [], []
    for component in groups:
        for samples in component:
            pairs.extend(samples)
            weights.extend([1 / (len(groups) * len(component) * len(samples))] * len(samples))
    i, j = torch.as_tensor(pairs, device=error.device).T
    d = error[i] - error[j]  # (pred_i - pred_j) - (target_i - target_j)
    return (d.square().sum(-1) * error.new_tensor(weights)).sum()


def shading_terms(clean, target, *, ink_l=0.2, chroma_gap=0.065):
    """Separate image-mean losses in clean units. Target alpha > 0 selects
    colour samples, independent of predicted alpha; RGB in target background
    has no effect. Alpha stays continuous for the silhouette jump. Thresholds
    are prototype settings, not inferred labels. Call outside autocast.
    """
    if clean.ndim != 4 or clean.shape[1] != 4 or clean.shape != target.shape or not clean.shape[0]:
        raise ValueError('expected matching nonempty [B,4,H,W] tensors')
    graph, vector = [], []
    for pred, ref in zip(clean, target.detach()):
        lab, alpha = _features(ref)
        ramps, profiles, silhouette, ink = _stencil(
            lab.cpu().numpy(), alpha.cpu().numpy(), ref.shape[-1] + 2, ink_l, chroma_gap)
        colour, coverage = _features(pred)
        error = colour - lab
        graph.append(_mismatch(error, ramps))
        # Keep silhouette jumps, ink contrast and normal shading profiles
        # separate: ink is a boundary, not a dark swatch in the material.
        contour = _mismatch((coverage - alpha)[:, None], [[silhouette]] if silhouette else [])
        line = _mismatch(error[:, :1], [[ink]] if ink else [])
        vector.append(contour + line + _mismatch(error[:, :1], profiles))
    return Shading(torch.stack(graph).mean(), torch.stack(vector).mean())


def add_shading(velocity_loss, zt, velocity, t, target, *, graph_weight=0., vector_weight=0.):
    """Add to the caller's unchanged weighted velocity loss before accumulation.

    Training: target = x0. Step distillation: pass only final-step samples to
    the auxiliary (t = step length, target = detached teacher endpoint). Do
    not treat intermediate step endpoints as clean images. t is [B] or scalar.
    No division by t**2; auxiliary weights are in clean-image units.
    """
    if graph_weight == vector_weight == 0:
        return velocity_loss
    time = torch.as_tensor(t, device=zt.device, dtype=torch.float32).reshape(-1, 1, 1, 1)
    terms = shading_terms(zt.float() - time * velocity.float(), target)
    if graph_weight:
        velocity_loss = velocity_loss + graph_weight * terms.graph
    if vector_weight:
        velocity_loss = velocity_loss + vector_weight * terms.vector
    return velocity_loss
