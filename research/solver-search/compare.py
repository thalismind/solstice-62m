"""Rebuild the development comparison from saved per-sprite errors. Standard library only."""
import argparse
import csv
import math
from pathlib import Path
from statistics import fmean, median

DATA = Path(__file__).resolve().parent / 'data'
SEEDS = {'calibration': range(1, 5), 'validation': range(21, 25)}


def csv_rows(path):
    with path.open(newline='') as f:
        yield from csv.DictReader(f)


def interval(lower, n):
    """Descriptive 95% Wilson bounds for the share of prompts with a lower mean error."""
    z = 1.959963984540054
    center = lower + z * z / 2
    margin = z * math.sqrt(lower * (1 - lower / n) + z * z / 4)
    return tuple(100 * (center + sign * margin) / (n + z * z) for sign in (-1, 1))


def summarize(grid, a, b, seeds, groups):
    delta = {(p, s): row[a] - row[b] for (p, s), row in grid.items()}
    prompt_ids = range(1, len(grid) // len(seeds) + 1)
    size = len(prompt_ids) // len(groups)
    prompts = [fmean(delta[p, s] for s in seeds) for p in prompt_ids]
    result = dict(mean_delta=fmean(delta.values()), median_pair_delta=median(delta.values()))
    for key, values in [('pairs', delta.values()), ('prompts', prompts)]:
        result[key + '_lower'] = sum(x < 0 for x in values)
        result[key + '_equal'] = sum(x == 0 for x in values)
        result[key + '_higher'] = sum(x > 0 for x in values)
    for i, seed in enumerate(seeds, 1):
        result[f'seed_{i}_mean'] = fmean(delta[p, seed] for p in prompt_ids)
    for i, group in enumerate(groups):
        result[group + '_mean'] = fmean(prompts[size*i:size*(i+1)])
    return result


def compare(directory=DATA):
    groups = (DATA / 'groups.txt').read_text().splitlines()
    grids = {(budget, split): {} for budget in (19, 15) for split in SEEDS}
    for row in csv_rows(directory / 'mse.csv'):
        grid = grids[int(row.pop('budget')), row.pop('split')]
        p, s = int(row.pop('prompt')), int(row.pop('seed'))
        if int(row.pop('group')) != (p - 1) // 4 + 1 or (p, s) in grid:
            raise ValueError('invalid group or duplicate pair')
        grid[p, s] = {k: float(v) for k, v in row.items()}
    means = {}
    for key, grid in grids.items():
        budget, split = key
        if set(grid) != {(p, s) for p in range(1, 33) for s in SEEDS[split]}:
            raise ValueError(f'incomplete grid: {key}')
        labels = next(iter(grid.values()))
        means[key] = {a: fmean(row[a] for row in grid.values()) for a in labels}
        print(budget, split, 'mean raw RGBA MSE')
        for arm, value in means[key].items():
            print(f'{arm:24} {value:.6f}')

    # Check every saved field, including all group and seed means. The labels include aliases.
    contrasts = {}
    for row in csv_rows(directory / 'paired.csv'):
        budget, split = int(row.pop('budget')), row.pop('split')
        a, b = row.pop('A'), row.pop('B')
        key = budget, split, a, b
        stats = summarize(grids[budget, split], a, b, SEEDS[split], groups)
        if (key in contrasts or stats.keys() != row.keys() or
                any(not math.isclose(v, float(row[k]), rel_tol=0, abs_tol=1e-12) for k, v in stats.items())):
            raise ValueError(f'contrast mismatch: {key}')
        contrasts[key] = stats
    print('Validation: A - B, mean delta, prompts lower/equal/higher, Wilson interval for lower')
    for (budget, split, a, b), stats in contrasts.items():
        if split == 'validation':
            lower, equal, higher = (stats['prompts_' + k] for k in ('lower', 'equal', 'higher'))
            lo, hi = interval(lower, lower + equal + higher)
            print(f"{budget} {a:24} - {b:24} {stats['mean_delta']:+.6f}  "
                  f'{lower}/{equal}/{higher}  {lo:.1f}–{hi:.1f}%')
    return means, contrasts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=DATA, help='replay directory (default: saved data)')
    compare(parser.parse_args().directory)
