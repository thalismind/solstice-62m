"""Source-pixel widths and profile depths on small synthetic RGBA fields (CPU)."""

import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from graph_vector_shading import _features, _mismatch, _stencil
from solstice_data import channel_weights


def repeat(x, s):
    return F.interpolate(x, scale_factor=s, mode='nearest')


def blank(n):
    x = torch.zeros(1, 4, n, n, dtype=torch.float32)
    x[:, 3] = -1
    return x


def cases():
    x = blank(12)
    y, z = torch.meshgrid(torch.arange(12), torch.arange(12), indexing='ij')
    fg = (y < 8) & (z < 9)
    fg[3, 3] = False
    fg[5:7, 7:] = False
    fg[10, 2:7] = fg[10, 10] = True
    x[0, 3, fg] = 1
    x[0, :3, fg] = torch.where(z[fg] < 5, -0.25, 0.25)
    x[0, :3, 0, :5] = -0.875
    r = torch.empty_like(x)
    for c in range(3):
        r[0, c] = (((y + 3 * z + c) % 5) - 1.5) / 32
    r[0, 3] = x[0, 3] * (1 + z % 2) / 16
    for s in (1, 2, 3):
        yield 'panel', s, repeat(x, s), repeat(r, s)

    # No parent for these edits. The pitch is stipulated, not inferred.
    for name, length in [('dot4', 9), ('dot5', 9), ('stripe', 9), ('pair', 2)]:
        x = blank(24)
        r = torch.zeros_like(x)
        bar = slice(6, 6 + length)
        x[0, 3, bar, 11] = 1
        x[0, :3, bar, 11] = -0.25
        if name.startswith('dot'):
            row = 6 + int(name[-1])
            x[0, :3, row, 11] = 0.25
            r[0, :3, row, 11] = 0.5
        else:
            r[0, :3, bar, 11] = ((torch.arange(length) % 2) * 2 - 1) / 8
        yield name, 2, x, r

    for name in ('opposite', 'cut'):
        x = blank(24)
        r = torch.zeros_like(x)
        x[0, 3, 3:19, :10] = 1
        x[0, :3, 3:19, :10] = 0.25
        if name == 'opposite':
            r[0, 2, 10:12, 0] = torch.tensor([0.125, -0.125])
        else:
            x[0, :, 10, 0] = x[0, :, 0, 0]
            r[0, 3, 10, 0] = -0.25
            r[0, 2, 10, 2] = 0.125
        yield name, 2, x, r


def masks(x, s):
    fg = x[:, 3:4] > 0
    k = 2 * s + 1
    windows = F.pad(fg, (s,) * 4).unfold(2, k, 1).unfold(3, k, 1)
    different = windows != fg[..., None, None]
    ring = different.any((-2, -1)).float()
    rgb = torch.where(fg, 1.0, 0.15) + 0.5 * ring
    weights = torch.cat([rgb, rgb, rgb, 1 + ring], 1)
    d = torch.arange(-s, s + 1).abs()
    cross = d[:, None] * d == 0
    diamond = d[:, None] + d <= s
    return weights, fg & different[..., cross].any(-1), fg & different[..., diamond].any(-1)


def profiles(error, patches, s):
    """Work on whole sequences, with separate means for depths, rays and patches."""
    zero = error.sum() * 0

    def mean(values):
        return torch.stack(values).mean() if values else zero

    def score(line):
        return (line[1:] - line[0]).square().mean()

    first, phases, full, local, short = [], [], [], [], []
    for patch in patches:
        first_rays, phase_rays, long_rays, all_votes, short_votes = [], [], [], [], []
        for ray in patch:
            line = error[[ray[0][0]] + [j for _, j in ray]]
            n = len(line)
            if n <= s:
                short_votes.append(score(line))
                all_votes.append(short_votes[-1])
                continue
            offsets = [score(line[i::s]) for i in range(s) if i + s < n]
            first_rays.append(offsets[0])
            phase_rays.append(mean(offsets))
            long_score = (line[1:] - line[0]).square().sum() / (n - s)
            long_rays.append(long_score)
            all_votes.append(long_score)
        if long_rays:
            first.append(mean(first_rays))
            phases.append(mean(phase_rays))
            full.append(mean(long_rays))
        local.append(mean(all_votes))
        # Original fine weights for short rays, without diluting the long ones.
        short.append(sum(short_votes, zero) / len(patch))
    return dict(first=mean(first), phases=mean(phases), full=mean(full) + mean(short), local=mean(local))


def losses(x, r, s):
    lab, alpha = _features(x[0])
    pred, coverage = _features((x - r)[0])
    ramps, rays, sides, ink = _stencil(lab.numpy(), alpha.numpy(), x.shape[-1] + 2, 0.2, 0.065)
    e = pred - lab
    fixed = (
        _mismatch(e, ramps)
        + _mismatch((coverage - alpha)[:, None], [[sides]])
        + _mismatch(e[:, :1], [[ink]] if ink else [])
    ) / 2
    weights, cross, diamond = masks(x, s)
    sq = r.square()

    def outline(mask):
        return (mask * sq[:, :3]).sum() / sq.numel()

    terms = dict(
        B=(channel_weights(x) * sq).mean(),
        Bw=(weights * sq).mean(),
        O=outline(masks(x, 1)[1]),
        Ow=outline(cross),
        Od=outline(diamond),
        H=_mismatch(e[:, :1], rays),
    )
    terms['T'] = terms['B'] + terms['O'] + fixed + terms['H'] / 2
    for name, h in profiles(e[:, 0], rays, s).items():
        terms['H' + name] = h
        if name != 'local':
            terms['T' + name] = terms['Bw'] + terms['Ow'] + fixed + h / 2
    return terms


def fields():
    for case, s, x, r in cases():
        # Differentiate both the independent residual and a shared increment at zero.
        u = torch.zeros_like(r[..., ::s, ::s], requires_grad=True)
        v = r + repeat(u, s)
        for term, loss in losses(x, v, s).items():
            g, back = torch.autograd.grad(loss, (v, u), retain_graph=True)
            g = g.double()
            h = g.unfold(2, s, s).unfold(3, s, s).sum((-2, -1))
            torch.testing.assert_close(h, back.double(), atol=1e-9, rtol=1e-5)
            yield case, s, term, loss.item(), r.double(), g, h


def rows(records):
    source = {}
    for case, s, term, loss, r, g, h in records:
        if s == 1:
            source[term] = g
        error = None
        if case == 'panel' and s > 1:
            ref = source[term[0]]  # Compare each variant with the unmodified term at source size.
            error = float((h - ref).norm() / ref.norm())
        yield dict(
            case=case,
            pitch=s,
            term=term,
            loss=loss,
            output=float(g.norm()),
            shared=float(h.norm()),
            detail=float((g - repeat(h, s) / s**2).norm()),
            projection=float((g * r).sum() / r.norm()),
            field_error=error,
        )


if __name__ == '__main__':
    torch.set_num_threads(1)
    table = list(rows(fields()))
    writer = csv.DictWriter(sys.stdout, fieldnames=table[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(table)
