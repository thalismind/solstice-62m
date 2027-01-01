"""Match one ranked arm with saved sparse-MLP controls. No model execution."""
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np

PAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PAGE.parents[1]))
control = import_module('research.sparse-mlp-refresh.refresh_report')
SEEDS = range(211, 215)
ARMS = ('ranked', 'protect', 'plain')


def read(path):
    return json.loads(path.read_text())


def check_rank(trace):
    """Replay the priority rule in NumPy, including row-major ties and age resets."""
    assert trace.shape == (19, 12, 16, 680) and np.isfinite(trace).all()
    tile = np.arange(256).reshape(8, 2, 8, 2).transpose(0, 2, 1, 3).reshape(64, 4)
    rows = np.arange(16)[:, None]
    for step in trace:
        age = np.zeros((16, 256), np.float32)
        for site in step:
            mass, entropy, chosen = np.split(site, [256, 512], axis=1)
            assert np.allclose(mass.sum(1), 256) and mass.min() >= 0 and entropy.min() >= 0
            score = mass + entropy + age / 8
            best = tile[np.arange(64), score[:, tile].argmax(2)]
            score[rows, best] *= 2
            ids = np.argsort(-score, axis=1, kind='stable')[:, :168]
            assert np.array_equal(ids, chosen)
            age += 1
            age[rows, ids] = 0


def thin(mask):
    p = np.pad(mask, 1)
    horizontal = p[1:-1, :-2] & p[1:-1, 2:]
    vertical = p[:-2, 1:-1] & p[2:, 1:-1]
    return mask & ~(horizontal | vertical)


def summarize(cases, run, baseline):
    assert [r['seed'] for r in run['rows']] == list(SEEDS)
    assert run['captures'] == baseline['captures']
    assert run['steps'] == baseline['steps'] == list(range(2, 39, 2))
    assert run['k'] == baseline['k'] == 168 and run['times'] == baseline['times']
    assert run['prompts'] == read(control.PAGE / 'prompts.json')
    assert len(cases) == 64
    assert [(r['seed'], r['prompt']) for r in cases] == [(s, p) for s in SEEDS for p in run['prompts']]
    times = {a: [] for a in ('full', *ARMS)}
    for row in run['rows']:
        times['ranked'].append(row['seconds'])
        for item in baseline['rows']:
            if item['seed'] != row['seed']:
                continue
            times[item['arm']].append(item['seconds'])
            if item['arm'] != 'full':
                assert item['skipped'] == 321024
                assert [r == 'sparse' for r in item['roles']] == [r == 'sparse' for r in row['roles']]
        assert row['roles'] == ['sparse' if i in run['steps'] else 'dense' for i in range(40)]
    assert all(len(v) == 4 for v in times.values())
    summary = dict(median_seconds={k: float(np.median(v)) for k, v in times.items()},
                   thin=sum(c['thin'] for c in cases))
    for arm in ARMS:
        summary[arm] = {k: float(np.mean([v[arm][k] for v in cases])) for k in ('xor', 'f1', 'mae', 'mse')}
        summary[arm]['lost'] = sum(v[arm]['lost'] for v in cases)
        summary[arm]['by_seed_xor'] = [float(np.mean([v[arm]['xor'] for v in cases if v['seed'] == s])) for s in SEEDS]
    return summary


def report(raw, baseline, out):
    run, old = read(raw/'manifest.json'), read(baseline/'manifest.json')
    control.check_schedule(old, read(baseline/'profile.json'))
    out.mkdir(parents=True)
    cases, starts = [], set()
    for seed in SEEDS:
        data = {arm: control.load((raw if arm == 'ranked' else baseline) / f'{seed}-{arm}.npz')
                for arm in ('full', *ARMS)}
        x = data['full']['initial']
        assert x.shape == (16, 4, 32, 32) and np.all(x == x[0])
        starts.add(x[0].tobytes())
        assert all(np.array_equal(d['initial'], x) and d['x'].shape == x.shape and np.isfinite(d['x']).all()
                   for d in data.values())
        check_rank(data['ranked']['trace'])
        for row, prompt in enumerate(run['prompts']):
            ref = data['full']['x'][row]
            target = thin(ref[3] > 0)
            case = dict(seed=seed, prompt=prompt, thin=int(target.sum()))
            for arm in ARMS:
                y = data[arm]['x'][row]
                case[arm] = dict(lost=int((target & (y[3] <= 0)).sum()), **control.metrics(y, ref))
            cases.append(case)
        control.sheet([(f'{seed} {a}', d['x']) for a, d in data.items()], out/f'{seed}.png')
    assert len(starts) == 4
    summary = summarize(cases, run, old)
    for name, data in [('cases', cases), ('summary', summary), ('manifest', run)]:
        (out/f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    report(*map(Path, sys.argv[1:]))
