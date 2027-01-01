"""Stream pre-cleared SFW sprites, no weights or training. From repository root:

    python research/graph-vector-shading/evaluate_shading.py < manifest.jsonl > scores.jsonl

Each input line: {"source":"...", "native":32, "path":"sprite.png"}; use
"png_b64" instead of "path" for inline PNG. The declared side is native;
observed is the side read from the PNG.
A null case means the edit was impossible, not a zero. Nothing is resized.
"""
import base64
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from graph_vector_shading import shading_terms
from solstice_data import channel_weights


def _load(row):
    stream = io.BytesIO(base64.b64decode(row['png_b64'], validate=True)) if 'png_b64' in row else row['path']
    with Image.open(stream, formats=['PNG']) as image:
        if image.width != image.height or not 1 <= image.width <= 64:
            raise ValueError('expected a square PNG up to 64 px')
        pixels = torch.from_numpy(np.array(image.convert('RGBA')))
    # Same binary coverage and neutral background as Pack.batch.
    x = pixels.permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1
    opaque = x[:, 3:] > 0
    return torch.cat((x[:, :3] * opaque, opaque.float() * 2 - 1), 1)


def _edits(x, weights):
    """Deterministic, independent of the auxiliary segmentation. The swap
    may cross materials or ink; it is not a labelled shading error.
    """
    yield 'identity', x
    fg = x[0, 3] > 0
    hidden = x.clone()
    hidden[0, :3, ~fg] = 1
    yield 'hidden_rgb', hidden if (~fg).any() else None

    # Enumerate in-bounds right/down pairs once, including border pixels.
    ids = torch.arange(fg.numel()).reshape_as(fg)
    i = torch.cat((ids[:, :-1].flatten(), ids[:-1].flatten()))
    j = torch.cat((ids[:, 1:].flatten(), ids[1:].flatten()))
    visible = fg.flatten()
    pixels = x[0].flatten(1)
    contrast = (pixels[:3, i] - pixels[:3, j]).mean(0).abs()
    candidates = torch.where(visible[i] & visible[j] & (contrast > 0))[0]
    swap = wash = None
    if len(candidates):
        # Median nonzero brightness step. Exchange the two RGB values.
        k = candidates[contrast[candidates].argsort(stable=True)[len(candidates) // 2]]
        swap = x.contiguous().clone()
        swap[0].flatten(1)[:, [i[k], j[k]]] = pixels[:, [j[k], i[k]]]
        # Same weighted velocity MSE, spread over a uniform tint towards
        # white or black instead. This preserves brightness order, not colour.
        delta = max([(end - x[:, :3]) * fg for end in (-1, 1)], key=lambda d: (weights[:, :3] * d.square()).sum())
        scale = ((weights * (swap - x).square()).sum() / (weights[:, :3] * delta.square()).sum()).sqrt()
        if scale < 1:
            wash = x.clone()
            wash[:, :3] += scale * delta
    yield 'swap', swap
    yield 'matched_tint', wash

    # A one-cell contour displacement in alpha alone, then an unrelated
    # extra dot away from the target. The latter can escape both auxiliaries.
    boundary = torch.where(visible[i] != visible[j])[0]
    moved = None
    if len(boundary):
        k = boundary[len(boundary) // 2]
        moved = x.contiguous().clone()
        moved[0].flatten(1)[3, [i[k], j[k]]] = pixels[3, [j[k], i[k]]]
    yield 'contour', moved
    free = ~visible.clone()
    free[i[visible[j]]] = False
    free[j[visible[i]]] = False
    dot = None
    if free.any():
        dot = x.contiguous().clone()
        dot[0, 3].flatten()[torch.where(free)[0][0]] = 1
    yield 'fleck', dot


def _scores(x, y, weights):
    # Fixed t=1, z_t=0: v*=-x, v=-y. Exact endpoints without cancellation.
    v = (-y).requires_grad_()
    base = (weights * (v + x).square()).mean()
    g, s = shading_terms(-v, x)
    # Unit total coefficient per variant, not tuned training weights.
    terms = {'baseline': base, 'graph': base + g, 'vector': base + s, 'joint': base + (g + s) / 2}
    result = {}
    for key, loss in {**terms, 'graph_only': g, 'vector_only': s}.items():
        grad, = torch.autograd.grad(loss, v, retain_graph=True)
        value, norm = float(loss.detach()), float(grad.norm())
        if math.isfinite(value) and math.isfinite(norm):
            result[key] = {'loss': value, 'grad_norm': norm}
        else:
            result[key] = {'error': 'nonfinite loss or velocity gradient'}
    return result


def evaluate(lines):
    for number, line in enumerate(lines, 1):
        row = json.loads(line)
        result = {'row': number, 'source': row['source'], 'native': row['native']}
        try:
            x = _load(row)
        except (OSError, ValueError) as exc:
            result['error'] = str(exc)
        else:
            result["observed"] = x.shape[-1]
            weights = channel_weights(x)
            result['cases'] = {name: None if y is None else _scores(x, y, weights) for name, y in _edits(x, weights)}
        yield result


if __name__ == '__main__':
    torch.set_num_threads(1)
    for result in evaluate(sys.stdin):
        print(json.dumps(result, allow_nan=False), flush=True)
