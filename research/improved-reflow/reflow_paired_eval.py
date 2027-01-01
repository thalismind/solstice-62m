"""Offline audit, blind sheets and locked vote decoding for paired Reflow exports. No model calls."""
import argparse
import json
import math
import random
import re
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

LIBS = ('source_a', 'source_b')
SEEDS = (900, 901)
BUDGETS = (4, 8)
ARMS = ('paper', 'pixel')
LONG = (1500, 3000)
SPLITS = ('holdout_design', 'train')
CONTROLS = ('teacher', 'initial_4', 'initial_8')
ARRAYS = (*CONTROLS, 'ema_4', 'ema_8')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def inputs(root):
    rows = load(root / 'manifest.json')
    splits = load(root / 'splits.json')
    data = root / 'data'
    check([r['file'] for r in rows] == sorted(splits) == sorted(p.name for p in data.glob('*.png')), 'input order')
    check(len({r['prompt'] for r in rows}) == len(rows), 'duplicate prompt')
    check(len({r['sha256'] for r in rows}) == len(rows), 'duplicate PNG')
    for r in rows:
        png = data / r['file']
        check(r['split'] in SPLITS and splits[png.name] == r['split'] and r['source'] in LIBS, 'split or source')
        check(digest(png) == r['sha256'] and png.with_suffix('.txt').read_text().strip() == r['prompt'], png.name)
    for split in SPLITS:
        sizes = Counter(r['source'] for r in rows if r['split'] == split)
        a, b = (sizes[source] for source in LIBS)
        check(a == b > 0 and a % 2 == 0, 'source balance')
    return rows


def exposure(rows):
    """Project the CPU prompt stream, not measured IDs or teacher trajectories."""
    import torch
    from train_model import draw_captions
    train = [r for r in rows if r['split'] == 'train']
    seen = np.random.default_rng(0).choice(len(train), len(train), replace=False)[:len(rows) - len(train)]
    ids = torch.arange(len(train))
    tabs = dict.fromkeys(('prompt', 'prompt_m', 'row', 'row_m'), ids)
    g = torch.Generator().manual_seed(101)
    counts = np.zeros(len(train), dtype=int)
    result = {'torch': str(torch.__version__), 'seen_files': [train[i]['file'] for i in seen]}
    for step in range(1, max(LONG) + 1):
        pick = torch.randint(len(train), (8,), generator=g)
        sid, _, _ = draw_captions(tabs, pick, g, 0., 0., 0., torch.zeros_like(pick, dtype=torch.bool))
        np.add.at(counts, sid.numpy(), 1)
        if step in (500, *LONG):
            result[step] = {lib: [int(c) for c, r in zip(counts, train) if r['source'] == lib] for lib in LIBS}
    return result


def config(run, arm, end):
    cfg = load(run / 'config.json')
    cli, rec = cfg['cli'], cfg['distill']
    check(cli['steps'] == rec['train_steps'] == end, 'training length')
    for section in (cli, rec):
        for term in ('graph_weight', 'vector_weight'):
            check(section.pop(term, 0) == (.001 if arm == 'pixel' else 0), f'{arm}: {term}')
    required = dict(seed=101, batch=8, accum=1, eval_batch=8, eval_every=250, log_every=1, warmup=200, cooldown=0.,
                    ema=.999, target_solver='euler', student_steps=4, improved_reflow=True, reflow_prism=True,
                    reflow_time='u', reflow_loss='huber', reflow_samples=[4, 8], reflow_audit=True, precision='bf16',
                    flip='off', p_short=0., p_row=0., p_reorder=0., p_empty=0., init='', source_weights='', upweight_ids='')
    for key, value in required.items():
        check(cli[key] == value, f'{arm}: {key}')
    check(rec['reflow_steps'] == 20 and rec['w_range'] == [1., 7.], 'teacher')
    for key in ('out', 'data', 'splits', 'teacher'):
        check(cli.pop(key), f'missing {key}')
    # Compare optional export settings between arms separately from the config hash.
    export = dict(every=cli.pop('reflow_sample_every', 0), keep=cli.pop('reflow_keep_state', False),
                  extended=bool(cli.pop('reflow_extend_from', '')))
    del cli['steps'], rec['train_steps']
    return sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(), export


def metrics(run, arm, end):
    pairs, values = [], {}
    step = 0
    for line in (run / 'metrics.jsonl').read_text().splitlines():
        row = json.loads(line)
        check(row['step'] == step <= end, f'{arm}: sequence at {step}')
        if step % 250 == 0 and step not in values:
            check(row['kind'] == 'eval', f'{arm}: missing eval {step}')
            ev = {s: row['distill/' + s] for s in SPLITS}
            check(all(math.isfinite(x) and x >= 0 for x in ev.values()), 'invalid eval')
            values[step] = ev
            continue
        check(step < end and row['kind'] == 'train', f'{arm}: unexpected row {step}')
        check(row['lr'] == round(min(1., (step + 1) / 200), 5), 'learning rate')
        check(all(math.isfinite(row[k]) for k in ('grad_norm', 'loss')), 'nonfinite train')
        if arm == 'pixel':
            parts = [row[k + '_loss'] for k in ('velocity', 'graph', 'vector')]
            check(math.isclose(sum(parts), row['loss'], rel_tol=1e-6), 'pixel decomposition')
        if step == 0:
            initial = row.get('velocity_loss', row['loss'])
        check(re.fullmatch('[0-9a-f]{64}', row['pair_sha256']), 'pair digest')
        pairs.append(bytes.fromhex(row['pair_sha256']))
        step += 1
    check(step == end and end in values and len(set(pairs)) == end, 'incomplete or duplicate batches')
    pick = load(run / 'pick.json')
    check(pick['end_step'] == end and pick['per_checkpoint'] == [dict(step=k, **v) for k, v in values.items()],
          'checkpoint record')
    return pairs, initial, values


def samples(folder, seed, size):
    path = folder / f'samples_{seed}.npz'
    with np.load(path, allow_pickle=False) as archive:
        check(sorted(archive.files) == sorted(ARRAYS), f'{path}: fields')
        arrays = dict(archive)
    for k, x in arrays.items():
        check(x.shape == (size, 4, 32, 32) and x.dtype == np.float32 and np.isfinite(x).all(), f'{path}: {k}')
    return arrays


def audit(root, runs, exports, reference=None):
    rows = inputs(root)
    held = [r for r in rows if r['split'] == 'holdout_design']
    steps = LONG if reference is not None else (500,)
    check(tuple(exports) == steps, 'missing checkpoint')
    end = steps[-1]
    cfg = [config(run, arm, end) for arm, run in zip(ARMS, runs)]
    check(cfg[0] == cfg[1], 'mismatched configuration')
    p, v, a = metrics(runs[0], 'paper', end)
    q, w, b = metrics(runs[1], 'pixel', end)
    check(p == q and v == w and a[0] == b[0], 'pair sequence or initialization mismatch')
    controls, payloads, grids = {}, {}, {}
    for step, dirs in exports.items():
        payloads[step] = {}
        for seed in SEEDS:
            check(len(dirs) == 2 and dirs[0].resolve() != dirs[1].resolve(), 'expected two sample directories')
            for d, run in zip(dirs, runs):
                if re.fullmatch(r'step_\d+', d.name):
                    check(d.name == f'step_{step}', 'wrong sample step')
                check(not any(other.resolve() in d.resolve().parents for other in runs if other != run), 'swapped arms')
            pair = [samples(d, seed, len(held)) for d in dirs]
            grids[step, seed] = pair
            for arm, arrays in zip(ARMS, pair):
                for key, x in arrays.items():
                    h = sha256(x.tobytes()).hexdigest()
                    if key in CONTROLS:
                        name = f'{seed}_{key}'
                        check(controls.setdefault(name, h) == h, f'{name}: replay mismatch')
                    else:
                        payloads[step][f'{arm}_{seed}_{key}'] = h
    pins = {name: digest(root / name) for name in ('manifest.json', 'splits.json')}
    pins.update(config=cfg[0][0], controls=controls, prefix=sha256(b''.join(p[:500])).hexdigest())
    if reference is not None:
        check(pins == reference['pins'], 'changed input, config, first 500 pairs or controls vs saved reference')
        for name in payloads[steps[0]]:
            hashes = [reference['sample_hashes']['500'][name], *(payloads[k][name] for k in steps)]
            check(len(set(hashes)) == len(hashes), f'{name}: repeated EMA output; verify checkpoint provenance')
    history = {k: dict(paper=a[k], pixel=b[k], pixel_minus_paper={s: b[k][s] - a[k][s] for s in SPLITS}) for k in a}
    report = dict(pins=pins, export=cfg[0][1], pairs={k: sha256(b''.join(p[:k])).hexdigest() for k in steps},
                  velocity_mse=history, sample_hashes={str(k): v for k, v in payloads.items()})
    return report, held, grids


def cases(step):
    prefix = '' if step == 500 else f'{step}_'
    return {(lib, seed, n): f'{prefix}{lib}_{seed}_{n}' for lib in LIBS for seed in SEEDS for n in BUDGETS}


def validate_key(order, step, size):
    check(set(order) == set(cases(step).values()), 'wrong cases')
    for sides in order.values():
        check(size > 0 and sorted(sides) == list('A' * (size // 2) + 'B' * (size // 2)) and len(sides) == size,
              'unbalanced key')


def tally(step, size, order, text):
    validate_key(order, step, size)
    calls = {}
    for line in text.splitlines():
        case, votes, *_ = line.split(maxsplit=2)  # never interpret free-text notes
        check(case in order and case not in calls and len(votes) == size and not set(votes) - set('ABT'), 'votes')
        calls[case] = ['tie' if v == 'T' else 'pixel' if v == s else 'paper' for v, s in zip(votes, order[case])]
    check(calls.keys() == order.keys(), 'missing votes')
    counts = {'all': Counter(pixel=0, paper=0, tie=0)}
    for (lib, seed, n), name in cases(step).items():
        for group in ('all', str(n), f'{lib}_{n}'):
            counts.setdefault(group, Counter(pixel=0, paper=0, tie=0)).update(calls[name])
    return counts


def sheets(out, step, held, grids, order=None):
    import torch
    import distill as ds
    check(step in LONG, 'no pilot sheets')
    size = len(held) // 2
    names = cases(step)
    if order is None:
        rng = random.SystemRandom()
        order = {name: ''.join(rng.sample('AB' * (size // 2), size)) for name in names.values()}
    validate_key(order, step, size)
    out.mkdir(mode=0o700)
    blind = out / 'blind'
    blind.mkdir()
    (out / 'order.json').write_text(json.dumps(order, indent=2))
    (blind / 'ballot.txt').write_text(''.join(f"{name} {'?' * size}\n" for name in names.values()))
    for seed in SEEDS:
        arms = [{k: ds.D.decode(torch.from_numpy(x)) for k, x in arrays.items()} for arrays in grids[step, seed]]
        for lib in LIBS:
            ids = [i for i, row in enumerate(held) if row['source'] == lib]
            (blind / f'{lib}.txt').write_text(''.join(f"{j}. {held[i]['prompt']}\n" for j, i in enumerate(ids, 1)))
            cols = {'T20': arms[0]['teacher'][ids]}
            for n in BUDGETS:
                cols[f'I{n}'] = arms[0][f'initial_{n}'][ids]
                sides = order[names[lib, seed, n]]
                for side in 'AB':
                    cols[f'{side}{n}'] = [arms[int(side == s)][f'ema_{n}'][i] for i, s in zip(ids, sides)]
            for scale in (1, 5):
                blocks = [ds.TM.grid(x, 1, scale=scale) for x in cols.values()]
                ds.compose(blocks, list(cols)).save(blind / f'{step}_{lib}_{seed}_{scale}x.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('exposure', 'tally', 'pilot', 'long'):
        cmd = commands.add_parser(name)
        cmd.add_argument('inputs', type=Path, help='directory with manifest.json, splits.json and data/')
        if name == 'tally':
            cmd.add_argument('step', type=int, choices=(500, *LONG))
            cmd.add_argument('order', type=Path)
            cmd.add_argument('votes', type=Path)
        if name in ('pilot', 'long'):
            cmd.add_argument('paper', type=Path)
            cmd.add_argument('pixel', type=Path)
        if name == 'long':
            cmd.add_argument('reference', type=Path, help='pilot audit JSON')
            for step in LONG:
                cmd.add_argument(f'--samples-{step}', nargs=2, type=Path, metavar=('PAPER', 'PIXEL'))
            cmd.add_argument('--sheets', type=Path, help='new directory; omit for checks only')
            cmd.add_argument('--replay-keys', type=Path, help='reproduce previous sheets from saved order keys')
    args = parser.parse_args()
    if args.command == 'exposure':
        result = exposure(inputs(args.inputs))
    elif args.command == 'tally':
        size = sum(r['split'] == 'holdout_design' for r in inputs(args.inputs)) // 2
        result = tally(args.step, size, load(args.order), args.votes.read_text())
        result = dict(step=args.step, votes_sha256=digest(args.votes), order_sha256=digest(args.order), counts=result)
    else:
        runs = [args.paper, args.pixel]
        if args.command == 'pilot':
            result, _, _ = audit(args.inputs, runs, {500: runs})
        else:
            exports = {step: getattr(args, f'samples_{step}') or [d / f'step_{step}' for d in runs] for step in LONG}
            result, held, grids = audit(args.inputs, runs, exports, load(args.reference))
            if args.sheets:
                args.sheets.mkdir(mode=0o700)
                for step in LONG:
                    key = load(args.replay_keys / str(step) / 'order.json') if args.replay_keys else None
                    sheets(args.sheets / str(step), step, held, grids, key)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
