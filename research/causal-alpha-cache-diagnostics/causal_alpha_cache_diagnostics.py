"""Audit lagged alpha boundaries on dense Euler traces. Default: replay counts offline."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PROMPTS = json.loads((HERE / 'prompts.json').read_text())
SEEDS = (42, 43)
SIDES = (32, 16, 8)
TIMES = torch.linspace(1, 0, 41).tolist()[:-1]


def boundary(previous_alpha, side):
    if side not in (8, 16, 32) or previous_alpha.shape[-2:] != (32, 32) or previous_alpha.ndim != 3:
        raise ValueError('expected batch of 32px alpha maps')
    op = (previous_alpha > 0).float()[:, None]
    mixed = F.max_pool2d(op, 3, 1, 1) + F.max_pool2d(-op, 3, 1, 1)
    return F.max_pool2d(mixed, 32 // side)[:, 0].bool()


def counts(previous_alpha, next_alpha):
    if previous_alpha.shape != next_alpha.shape:
        raise ValueError('unpaired estimates')
    flips = (previous_alpha > 0) ^ (next_alpha > 0)
    out = {'changed': flips.sum((1, 2))}
    for side in SIDES:
        protected = boundary(previous_alpha, side)
        pixels = protected.repeat_interleave(32 // side, 1).repeat_interleave(32 // side, 2)
        out[f'tokens{side}'] = protected.sum((1, 2))
        out[f'hits{side}'] = (flips & pixels).sum((1, 2))
    return out


def summarize(rows, side):
    flips = sum(r['changed'] for r in rows)
    hits = sum(r[f'hits{side}'] for r in rows)
    fractions = [r[f'tokens{side}'] / side**2 for r in rows]
    null = sum(f * r['changed'] for f, r in zip(fractions, rows))
    return dict(
        n=len(rows),
        zero=sum(r['changed'] == 0 for r in rows),
        changed=flips,
        covered=hits,
        expected=null,
        protected_fraction=sum(fractions) / len(rows),
        recall=hits / flips if flips else None,
        uniform_recall=null / flips if flips else None,
        saturated=fractions.count(1),
    )


def replay(path=HERE / 'transitions.csv'):
    with path.open() as f:
        rows = [{k: v if k == 'design' else int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    expected = {(seed, design, step) for seed in SEEDS for design in PROMPTS for step in range(1, 40)}
    if len(rows) != len(expected) or {(r['seed'], r['design'], r['source_step']) for r in rows} != expected:
        raise ValueError('missing, extra or duplicate transition')
    report = {}
    for side in SIDES:
        for r in rows:
            area = r[f'tokens{side}'] * (32 // side) ** 2
            hits = r[f'hits{side}']
            if not (0 <= hits <= area and 0 <= r['changed'] - hits <= 1024 - area):
                raise ValueError('impossible counts')
        group = report[str(side)] = {'all': summarize(rows, side)}
        for field in ('seed', 'design', 'source_step'):
            groups = defaultdict(list)
            for row in rows:
                groups[str(row[field])].append(row)
            group[field] = {key: summarize(g, side) for key, g in groups.items()}
    return report


def chart(report, path):
    image = Image.new('RGB', (900, 480), '#f7f8fa')
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=19)
    ink = '#1b3048'
    steps = report['16']['source_step']
    for top, label, colour, limit in [
        (20, 'All opacity changes', '#007568', 800),
        (234, 'Outside the previous boundary mask (16 x 16)', '#ba472c', 20),
    ]:
        draw.text((28, top), label, ink, font=font)
        base = top + 188
        for tick in (0, limit // 2, limit):
            y = base - round(144 * tick / limit)
            draw.text((65, y), str(tick), ink, anchor='rm', font=font)
            draw.line((76, y, 858, y), fill='#cad4da')
        for i in range(1, 40):
            r = steps[str(i)]
            value = r['changed'] if top == 20 else r['changed'] - r['covered']
            x = 86 + (i - 1) * 20
            if value:
                draw.rectangle((x - 7, base - max(1, round(144 * value / limit)), x + 7, base - 1), fill=colour)
            if top == 234 and (i in (1, 39) or i % 5 == 0):
                draw.text((x, base + 6), str(i), ink, anchor='mt', font=font)
    draw.text((466, 451), 'Source step', ink, anchor='mt', font=font)
    image.save(path)


class Recorder:
    def __init__(self, model):
        self.model = model
        self.device, self.guided, self.self_cond = model.device, model.guided, model.self_cond
        self.endpoints, self.rows = [], 0

    def call(self, x, t, condition, guidance, sc):
        if len(self.endpoints) >= 40 or t != TIMES[len(self.endpoints)] or guidance != 4.0 or sc is not None:
            raise ValueError('unexpected evaluation')
        if not self.endpoints:
            self.initial = x.clone()
        self.rows += len(x)
        v = self.model.call(x, t, condition, guidance, sc)
        self.endpoints.append(x - t * v)
        return v


@torch.inference_mode()
def capture(out):
    sys.path.insert(0, str(HERE.parents[1]))
    import generate as G
    from solstice_hub import DEFAULT_CHECKPOINT

    out.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda')
    path = Path(DEFAULT_CHECKPOINT).with_name('guidance-40-step.safetensors')
    model = G.make_backend(path, device, engine='torch')
    if (model.guided, model.self_cond, model.sampler, model.steps, model.engine) != (True, False, 'euler', 40, None):
        raise ValueError('expected Guidance 40, eager Euler')
    encoder = G.TextEncoder('prism-60m', device, 'fp32')
    cond, uncond = encoder.encode_many(list(PROMPTS.values()))
    noise, rows = {}, []
    for seed in SEEDS:
        for start in (0, 16):
            recorder = Recorder(model)
            condition = tuple(c[start : start + 16] for c in cond)
            final = G.sample(recorder, condition, uncond, 40, 4.0, seed, batch=16, seeds=[seed] * 16)
            e = torch.stack(recorder.endpoints)
            if recorder.rows != 640 or not torch.isfinite(e).all() or not torch.equal(e[-1], final):
                raise ValueError('trace or call mismatch')
            if not (recorder.initial == noise.setdefault(seed, recorder.initial[0])).all():
                raise ValueError('starting noise not shared within seed')
            alpha = e[:, :, 3].cpu()
            table = counts(alpha[:-1].flatten(0, 1), alpha[1:].flatten(0, 1))
            for j in range(39 * 16):
                row = {k: v[j].item() for k, v in table.items()}
                rows.append(dict(seed=seed, design=list(PROMPTS)[start + j % 16], source_step=j // 16 + 1, **row))
    if torch.equal(noise[42], noise[43]):
        raise ValueError('same noise across seeds')
    path = out / 'transitions.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    report = replay(path)
    (out / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, help='run Guidance 40 on CUDA and write a new directory')
    parser.add_argument('--plot', type=Path, help='save the 16x16 comparison as PNG')
    args = parser.parse_args()
    report = capture(args.capture) if args.capture else replay()
    if args.plot:
        chart(report, args.plot)
    for grid, result in report.items():
        print(grid, result['all'])
