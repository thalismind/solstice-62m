"""Compare independent and shared velocity gradients for a replicated RGBA panel on CPU."""

import argparse
import csv
import sys
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from graph_vector_shading import _features, _mismatch, _stencil, shading_terms
from solstice_data import channel_weights


# Channel, row, column, change in the clean estimate.
EDITS = {
    'contact': (2, 14, 15, 0.125), 'fill': (2, 11, 13, 0.125),
    'edge': (2, 10, 13, 0.125), 'corner': (2, 10, 9, 0.125), 'alpha': (3, 10, 13, -0.125),
}
PAIRED = (*EDITS, 'mixed')


def repeat(x):
    return F.interpolate(x, scale_factor=2, mode='nearest')


def fixtures():
    panel = torch.zeros(1, 4, 32, 32, dtype=torch.float32)
    panel[:, 3] = -1
    panel[:, 3, 10:20, 9:23] = 1
    panel[:, :3, 10:20, 9:23] = -0.875
    panel[:, :3, 11:19, 10:16] = -0.25
    panel[:, :3, 11:19, 16:22] = 0.25
    for case in PAIRED:
        edit = panel.clone()
        for c, y, x, change in (EDITS.values() if case == 'mixed' else [EDITS[case]]):
            edit[:, c, y, x] += change
        yield case, panel, edit
        yield case, repeat(panel), repeat(edit)

    ordinary = repeat(panel)
    glint = ordinary.clone()
    glint[:, :3, 28, 30] = 0.5
    yield 'glint', glint, ordinary
    opposite = ordinary.clone()
    opposite[:, 2, 20, 26] += 0.125
    opposite[:, 2, 20, 27] -= 0.125
    yield 'opposite', ordinary, opposite


def losses(target, residual):
    n = target.shape[-1]
    clean = target - residual
    squared = residual.square()
    weights = channel_weights(target)
    baseline = (weights * squared).mean()
    # Opaque four-neighbour outline as in distill.outline_px. The panel has a full halo.
    fg = target[:, 3:4] > 0
    outline = fg & ~(
        fg.roll(1, -2) & fg.roll(-1, -2) & fg.roll(1, -1) & fg.roll(-1, -1)
    )
    extra = (outline * squared[:, :3]).sum() / squared.numel()
    graph, vector = shading_terms(clean, target)
    joint = (graph + vector) / 2
    scaled = joint * (32 / n) ** 2

    # Inspect the vector components without changing the public loss or its ray weights.
    lab, alpha = _features(target[0])
    colour, coverage = _features(clean[0])
    ramps, patches, sides, ink = _stencil(lab.numpy(), alpha.numpy(), n + 2, 0.2, 0.065)
    assert len(ramps) == len(patches) == 1
    rays = patches[0]
    lightness = colour[:, :1] - lab[:, :1]
    silhouette = _mismatch((coverage - alpha)[:, None], [[sides]])
    contrast = _mismatch(lightness, [[ink]])
    profile = _mismatch(lightness, patches)

    def axis(stride):
        selected = [ray for ray in rays if abs(ray[0][1] - ray[0][0]) == stride]
        return _mismatch(lightness, [selected]) * (len(selected) / len(rays))

    counts = dict(occupied=int(fg.sum()), ring=int((weights[:, 3] > 1).sum()), outline=int(outline.sum()),
                  pairs=len(ramps[0]), contacts=sum(map(len, ramps[0])), sides=len(sides), ink=len(ink),
                  rays=len(rays), samples=sum(map(len, rays)))
    terms = {'P': squared.mean(), 'B': baseline, 'O': extra, 'B+O': baseline + extra,
             'G': graph, 'S': silhouette, 'I': contrast, 'Hx': axis(1), 'Hy': axis(n + 2),
             'H': profile, 'V': vector, 'J': joint, 'cJ': scaled, 'B+J': baseline + joint, 'B+cJ': baseline + scaled}
    return counts, terms


class Field(NamedTuple):
    loss: float
    output: torch.Tensor
    shared: torch.Tensor
    sum_error: float


def gradients(target, edit):
    # Even for non-repeated edits, differentiate at this point along the shared directions.
    source = target.new_zeros((1, 4, 32, 32), requires_grad=True)
    fine = target.shape[-1] == 64
    residual = target - edit + (repeat(source) if fine else source)
    counts, terms = losses(target, residual)
    fields = {}
    for name, loss in terms.items():
        g, back = torch.autograd.grad(loss, (residual, source), retain_graph=True)
        g = g.double()
        h = sum(g[..., y::2, x::2] for y in range(2) for x in range(2)) if fine else g
        torch.testing.assert_close(h, back.double(), rtol=2e-6, atol=1e-11)
        fields[name] = Field(loss.item(), g, h, (h - back).norm().item())
    return counts, fields


def ratio(a, b):
    return float(a / b) if b else None


def results():
    geometry, measurements, pairs = [], [], []
    coarse = {}
    for case, target, edit in fixtures():
        size = target.shape[-1]
        counts, fields = gradients(target, edit)
        geometry.append(dict(case=case, size=size, **counts))
        if size == 32:
            coarse[case] = fields
        for term, (loss, g, h, err) in fields.items():
            measurements.append(dict(
                case=case, size=size, term=term, loss=loss, out_l2=float(g.norm()), shared_l2=float(h.norm()),
                out_rms=float(g.norm()) / g.numel()**0.5, out_max=float(g.abs().max()),
                out_nonzero=int(g.count_nonzero()), shared_nonzero=int(h.count_nonzero()), sum_vs_autograd_l2=err,
                out_vs_B=ratio(g.norm(), fields['B'].output.norm()), shared_vs_B=ratio(h.norm(), fields['B'].shared.norm()),
            ))
            if size == 64 and case in coarse:
                ref = coarse[case][term]
                a = ref.output
                pairs.append(dict(
                    case=case, term=term, loss_ratio=ratio(loss, ref.loss), out_ratio=ratio(g.norm(), a.norm()),
                    shared_ratio=ratio(h.norm(), a.norm()), shared_cos=ratio((h * a).sum(), h.norm() * a.norm()),
                    shared_err_l2=float((h - a).norm()), shared_rel_err=ratio((h - a).norm(), a.norm()),
                    shared_support_xor=int(((h != 0) != (a != 0)).sum()),
                    out_vs_uniform_l2=float((g - repeat(a) / 4).norm()),
                ))
    return {'geometry': geometry, 'measurements': measurements, 'pairs': pairs}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='New directory for the three CSV tables')
    folder = parser.parse_args().destination
    folder.mkdir()
    torch.set_num_threads(1)
    for label, rows in results().items():
        with (folder / f'replication-{label}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        print(label, len(rows))
