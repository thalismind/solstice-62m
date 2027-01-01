"""Replay the measured search on CPU. Only --redraw loads the public weights."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DESIGNS = json.loads((HERE / 'prompts.json').read_text())
ARMS = ('independent', 'local', 'random_pivot')
RHO = .6
SCALES = {'structure': (-1.8775766446536089, .2702112366490244),
          'alignment': (.23991008345037698, .020024090294506317)}
COST = dict(student=5120, audit=1536, images=256)
KEYS = ('score', 'self_loss', 'contrast', 'alignment', 'structure', 'occupancy', 'empty', 'holes',
        'softness', 'colours', 'lightness', 'chroma')


def bases(rep):
    return [(32 * rep + i + 1) << 16 for i in range(32)]


def parents(arm, seeds, scores):
    # A sibling never gets to see its twin's score.
    prefix = len(scores) // 2 * 2
    if arm == 'independent' or prefix < 4:
        return None
    if arm == 'local':
        return np.argmax(scores[:prefix], axis=0).tolist()
    if arm != 'random_pivot':
        raise ValueError(arm)
    pivots = []
    for seed in seeds:
        rng = random.Random(f'pivot:{seed}')
        first = rng.randrange(4)
        pivots.append(first if prefix == 4 else rng.randrange(6))
    return pivots


def proxy(row):
    def z(k):
        mean, std = SCALES[k]
        return (row[k] - mean) / std
    return z('alignment') - z('structure')


def random_pick(rep, i):
    return random.Random(f'pick:{rep}:{i}').randrange(8)


def read_arm(lines, rep, arm):
    header = next(lines)
    if (header['repeat'], header['arm'], header['cost']) != (rep, arm, COST):
        raise ValueError('unexpected block or work count')
    rows, scores = [], []
    seeds = bases(rep)
    for slot in range(8):
        pivot = parents(arm, seeds, scores)
        batch = [next(lines) for _ in DESIGNS]
        for i, row in enumerate(batch):
            if (row['seed'] != seeds[i] + slot or row['slot'] != slot or row['design'] != DESIGNS[i]['design']
                    or row['parent'] != (None if pivot is None else pivot[i]) or row['score'] != proxy(row)):
                raise ValueError(f'inconsistent record: {arm}, {rep}, {slot}, {i}')
        rows.append(batch)
        scores.append([row['score'] for row in batch])
    if np.argmax(scores, axis=0).tolist() != header['winners']:
        raise ValueError('wrong winner')
    return rows, header['winners']


def replay(path=HERE / 'candidates.jsonl'):
    stats = defaultdict(list)
    with path.open() as f:
        lines = map(json.loads, f)
        for rep in range(2):
            for arm in ARMS:
                rows, winners = read_arm(lines, rep, arm)
                if arm == 'independent':
                    roots = rows[:4]
                elif rows[:4] != roots:
                    raise ValueError('unpaired roots')
                for i, win in enumerate(winners):
                    stats[arm].append(rows[win][i])
                    if arm == 'independent':
                        stats['random_pick'].append(rows[random_pick(rep, i)][i])
                        stats['random_expectation'].append({k: float(np.mean([b[i][k] for b in rows])) for k in KEYS})
        if next(lines, None) is not None:
            raise ValueError('extra candidates')
    return summarize(stats)


def summarize(stats):
    means, by_family = {}, {}
    families = sorted({d['family'] for d in DESIGNS})
    for name, records in stats.items():
        def avg(indices):
            return {k: float(np.mean([records[i][k] for i in indices])) for k in KEYS}
        means[name] = avg(range(64))
        by_family[name] = {f: avg([i for i, d in enumerate(DESIGNS * 2) if d['family'] == f]) for f in families}
        if name != 'random_expectation':
            means[name]['exact_duplicates'] = sum(a['rgba_sha256'] == b['rgba_sha256']
                                                   for a, b in zip(records[:32], records[32:]))
    paired = {}
    indices = np.random.default_rng(7).integers(0, len(families), size=(10000, len(families)))
    for other in ('independent', 'random_pivot', 'random_pick', 'random_expectation'):
        paired[other] = {}
        for k in ('score', 'self_loss', 'contrast'):
            diff = np.array([a[k] - b[k] for a, b in zip(stats['local'], stats[other])])
            family = np.array([by_family['local'][f][k] - by_family[other][f][k] for f in families])
            paired[other][k] = dict(delta=float(diff.mean()), positive=int((diff > 0).sum()),
                                    negative=int((diff < 0).sum()),
                                    family_bootstrap95=np.quantile(family[indices].mean(1), [.025, .975]).tolist())
    return dict(summary=means, local_minus=paired, by_family=by_family)


def chart(report, path):
    f = report['by_family']
    image = Image.new('RGB', (760, 400), '#f7f8fa')
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=21)
    ink = '#1b3048'
    draw.text((26, 17), 'Mean score difference: local minus independent best of eight', ink, font=font)
    draw.line((423, 58, 423, 380), fill=ink, width=2)
    for i, family in enumerate(f['local']):
        delta = f['local'][family]['score'] - f['independent'][family]['score']
        y = 78 + i * 40
        x = round(423 + delta * 825)
        draw.text((26, y), family, ink, font=font, anchor='lm')
        draw.rectangle((min(423, x), y-11, max(423, x), y+11), '#007568' if delta > 0 else '#ba472c')
        draw.text((728, y), f'{delta:+.3f}', ink, font=font, anchor='rm')
    image.save(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--redraw', type=Path, help='repeat generation and scoring with CUDA in a new directory')
    parser.add_argument('--plot', type=Path, help='save family comparison as PNG')
    args = parser.parse_args()
    if args.redraw:
        from draw_noise_search import redraw
        report = redraw(args.redraw)
    else:
        report = replay()
    if args.plot:
        chart(report, args.plot)
    print(json.dumps(report, indent=2, allow_nan=False))
