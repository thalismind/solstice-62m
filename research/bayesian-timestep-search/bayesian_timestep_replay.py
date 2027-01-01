"""Recompute all four paths and both losses from saved paired rows, without weights."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'pixel-verified-solver-search')]
import bayesian_timestep_search as bayes
import pixel_verified_solver_search as pixel


def checked(grid):
    # The public research sampler owns this API, not generate.py.
    key = bayes.checked(grid)
    f = pixel.fitter
    if (tuple(f.validate_timesteps(key, 8, 'euler', True, 4.)) != key or
            f.evaluation_count(key, 'euler', True, 4.) != 8):
        raise ValueError('grid cannot be replayed at equal cost')
    return key


def replay():
    controls, coordinate, scores, archive = pixel.replay()
    if len(controls) != 5 or len(archive) != 61:
        raise ValueError('wrong coordinate archive')
    for grid in archive:
        checked(grid)
    # Coordinate candidates are in first-use order, 28 distinct additions per fit.
    keys = list(archive)
    histories = {}
    for i, obj in enumerate(('mse', 'pixel')):
        path = controls + keys[5+28*i:33+28*i]
        if min(path, key=lambda k: scores[k][obj]) != coordinate[obj]:
            raise ValueError('coordinate trace drift')
        histories['coordinate-'+obj] = path

    pooled = np.ascontiguousarray(np.concatenate([archive[k] for k in controls])[:, 1:].T)
    centre, scale = pooled.mean(axis=1), pooled.std(axis=1)
    new = []
    for line in (HERE / 'scores.jsonl').read_text().splitlines():
        rec = json.loads(line)
        key = checked(rec['times'])
        rows = np.asarray(rec['rows'], dtype=float)
        if key in scores or rows.shape != (64, 3) or not np.isfinite(rows).all():
            raise ValueError('invalid or duplicate measurement')
        mse, structure, alignment = np.ascontiguousarray(rows.T).mean(axis=1)
        a, b = (np.array([structure, alignment]) - centre) / scale
        scores[key] = dict(mse=mse, pixel=a-b, structure=structure, alignment=alignment)
        new.append(key)

    used = dict.fromkeys(archive)
    for obj in ('mse', 'pixel'):
        def score(key):
            used[checked(key)] = None
            return scores[key][obj]

        best, history = bayes.search(controls, score)
        path = [tuple(e['times']) for e in history if 'loss' in e]
        if len(path) != 33 or min(path, key=lambda k: scores[k][obj]) != best:
            raise ValueError('expected 33 valid distinct trials in this run')
        histories['bayes-'+obj] = path
    if list(used) != keys + new:
        raise ValueError('unexpected order or unused measurement')
    return scores, histories


def report(scores, histories):
    def row(label, slot, key):
        metrics = ('mse', 'pixel', 'structure', 'alignment')
        print(f'{label:17} {slot:4}', ' '.join(f'{scores[key][m]:11.6f}' for m in metrics))

    print('fit               slot        MSE       pixel   structure      cosine')
    row('uniform', 1, histories['coordinate-mse'][0])
    for label, path in histories.items():
        obj = label.split('-')[1]
        losses = [scores[k][obj] for k in path]
        index = losses.index(min(losses))
        row(label, index + 1, path[index])
        print('  times:', list(path[index]))
        print('  best after 5, 19, 33 proposals:', *(f'{min(losses[:n]):.8f}' for n in (5, 19, 33)))


if __name__ == '__main__':
    report(*replay())
