"""Recompute the fresh endpoint comparison and recount the locked, decoded AI decisions."""
import argparse
from collections import Counter
import math
from pathlib import Path
import random
from statistics import fmean

import numpy as np

from compare import DATA, csv_rows, interval, summarize

FRESH = DATA / 'fresh'
PANELS = {19: 'Y', 15: 'X'}  # Not the development review.
IDS = range(1, 65)
AXES = ('prompt_binding', 'silhouette', 'alpha_edges', 'palette', 'diversity', 'overall')
EXTRA = ('bns_fitted', 'euler')
ALIASES = {'fixed_dss_coefficients': 'euler', 'fixed_dss_times': 'dss_times'}


def declared():
    # Same directions and order as the frozen development comparison.
    pairs = [(r['A'], r['B']) for r in csv_rows(DATA / 'paired.csv')
             if r['budget'] == '19' and r['split'] == 'validation']
    if len(set(pairs)) != len(pairs) or len(pairs) != 66 or EXTRA in pairs or EXTRA[::-1] in pairs:
        raise ValueError('unexpected contrast list')
    return pairs


def check_table(name, rows):
    for line, (saved, computed) in enumerate(zip(csv_rows(FRESH / name), rows, strict=True), 2):
        if saved.keys() != computed.keys():
            raise ValueError(f'{name}:{line} columns')
        for key, value in computed.items():
            if isinstance(value, float):
                if math.isclose(float(saved[key]), value, rel_tol=0, abs_tol=1e-12):
                    continue
            if saved[key] != str(value):
                raise ValueError(f'{name}:{line} {key}')


def endpoints(directory=FRESH):
    groups = (DATA / 'groups.txt').read_text().splitlines()
    seeds = list(map(int, (FRESH / 'seeds.txt').read_text().splitlines()))
    arms = list(next(csv_rows(DATA / 'mse.csv')))[5:]
    grids = {budget: {} for budget in PANELS}
    for row in csv_rows(directory / 'mse.csv'):
        grid = grids[int(row.pop('budget'))]
        p, s = int(row.pop('prompt')), int(row.pop('seed'))
        if int(row.pop('group')) != (p-1)//8+1 or (p, s) in grid or list(row) != arms:
            raise ValueError('wrong group, duplicate measurement or incorrect labels')
        values = {a: float(x) for a, x in row.items()}
        if not all(math.isfinite(x) and x >= 0 for x in values.values()):
            raise ValueError('invalid MSE')
        if any(values[a] != values[b] for a, b in ALIASES.items()):
            raise ValueError('Euler identity failed')
        grid[p, s] = values

    rng = random.Random(101)
    indices = np.array([[8*g + rng.randrange(8) for g in range(8) for _ in range(8)] for _ in range(10000)])
    means, paired = [], []
    for budget, grid in grids.items():
        if set(grid) != {(p, s) for p in IDS for s in seeds}:
            raise ValueError('incomplete prompt × seed grid')
        for arm in arms:
            mse = fmean(r[arm] for r in grid.values())
            means.append(dict(budget=budget, arm=arm, mse=mse))
            print(budget, arm, f'{mse:.6f}')
        for a, b in declared():
            stats = summarize(grid, a, b, seeds, groups)
            for i, seed in enumerate(seeds, 1):
                stats[f'seed_{seed}'] = stats.pop(f'seed_{i}_mean')
            for group in groups:
                stats[group] = stats.pop(group + '_mean')
            prompt = np.array([fmean(grid[p, s][a] - grid[p, s][b] for s in seeds) for p in IDS])
            lo, hi = np.percentile(prompt[indices].mean(axis=1), [2.5, 97.5])
            lower = stats['prompts_lower']
            wl, wh = interval(lower, len(IDS))
            paired.append(dict(budget=budget, A=a, B=b, bootstrap_lo=float(lo), bootstrap_hi=float(hi),
                               lower_wilson_pct_lo=wl, lower_wilson_pct_hi=wh, **stats))
            print(budget, a, '-', b, f"{stats['mean_delta']:+.6f} [{lo:+.6f}, {hi:+.6f}]",
                  f"{lower}/{stats['prompts_equal']}/{stats['prompts_higher']}  {wl:.1f}–{wh:.1f}%")
    if directory == FRESH:
        check_table('means.csv', means)
        check_table('paired.csv', paired)
    return means, paired


def visual():
    pairs = declared()
    decisions = iter(csv_rows(FRESH / 'by_prompt.csv'))
    regular, supplemental = [], []
    for budget, panel in PANELS.items():
        for a, b in pairs + [EXTRA]:
            meta = dict(budget=budget, panel=panel, A=a, B=b)
            counts = {axis: Counter() for axis in AXES}
            for p in IDS:
                row = next(decisions)
                expected = dict(**meta, prompt_id=f'{p:02}', predeclared_pair=int((a, b) != EXTRA))
                if any(row[k] != str(v) for k, v in expected.items()):
                    raise ValueError(f'wrong panel, contrast or prompt: {expected}')
                for axis in AXES:
                    vote = row[axis]
                    if vote not in ('W', 'T', 'L', 'U') or (ALIASES.get(b, b) == ALIASES.get(a, a) and vote in ('W', 'L')):
                        raise ValueError('invalid outcome')
                    counts[axis][vote] += 1
            table = supplemental if (a, b) == EXTRA else regular
            for axis, c in counts.items():
                table.append(dict(**meta, axis=axis, wins=c['W'], ties=c['T'], losses=c['L'], unjudged=c['U']))
                print(budget, a, 'vs', b, axis, '/'.join(str(c[x]) for x in 'WTLU'),
                      'supplemental' if table is supplemental else '')
    if next(decisions, None) is not None:
        raise ValueError('extra decisions')
    check_table('visual.csv', regular)
    check_table('supplemental.csv', supplemental)
    return regular, supplemental


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', help='score a fresh model replay instead (no visual review)')
    args = parser.parse_args()
    if args.directory:
        endpoints(args.directory)
    else:
        endpoints()
        visual()
