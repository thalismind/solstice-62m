"""Replay the published Regular fits on development or fresh inputs. Run in the prepared copy."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import torch

from compare import DATA, SEEDS, summarize
import generate as G
import solstice_hub


TEACHER = 'pytorch/d62-1224/teacher.safetensors'
# Budget -> intervals for Euler-family, Heun and FireFlow, in execution order.
BUDGETS = {19: (11, 6, 10), 15: (9, 5, 8)}
ENCODER = 'prism-60m'
REVISION = '6a290b0490f7b3dfd824d860019b177c57fa646a'
BNS = ('bns_uniform', 'bns_fitted')
DSS = ('dss_times', 'dss_coefficients', 'dss_joint')
BASES = ('heun', 'unipc', 'fitted', 'dss_times')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def development():
    prompts = {split: G.read_prompts(DATA / f'{split}.txt') for split in SEEDS}
    groups = G.read_prompts(DATA / 'groups.txt')
    require(len(groups) == len(set(groups)) == 8, 'expected eight groups')
    require(all(len(rows) == 32 for rows in prompts.values()) and
            len({p.casefold() for rows in prompts.values() for p in rows}) == 64, 'expected distinct prompts')
    require(G.read_prompts(DATA / 'validation-seeds.txt') == list(map(str, SEEDS['validation'])), 'validation seeds')
    return prompts, groups


def uniform(n):
    return torch.linspace(1, 0, n + 1, dtype=torch.float32).tolist()


def controls(budget, backend, teacher):
    root = DATA / str(budget)
    n, heun, fire = BUDGETS[budget]
    arms = {name: (name, uniform(steps), None) for name, steps in
            [('euler', n), ('heun', heun), ('fireflow', fire), ('unip', n), ('unipc', n)]}
    grid = root / 'grid.json'
    record = json.loads(grid.read_bytes())
    fitted = G.load_timesteps(grid, teacher, n, 'euler', 4., False)
    arms['shifted'] = ('euler', record['shifted_timesteps'], None)
    arms['fitted'] = ('euler', fitted, None)
    for arm in BNS + DSS:
        path = root / f'{arm}.json'
        fit = json.loads(path.read_bytes())
        for split, prefix in [('calibration', 'dev'), ('validation', 'validation')]:
            require(fit[prefix + '_sha256'] == G.file_sha256(DATA / f'{split}.txt') and
                    fit['seeds' if split == 'calibration' else 'validation_seeds'] == list(SEEDS[split]), split)
        require(fit['grid_sha256'] == (G.file_sha256(grid) if arm == 'bns_fitted' else None), 'grid digest')
        require(fit.get('mode') == (arm[4:] if arm in DSS else None), 'solver mode')
        knots, rows = G.load_schedule(None, path, teacher, n, 'euler', 4., backend, {}, ENCODER, None, None, 'torch')
        if arm in BNS:
            require(knots == (fitted if arm == 'bns_fitted' else uniform(n)), 'BNS grid mismatch')
        arms[arm] = ('euler', knots, rows)
        if arm in DSS:
            arms['fixed_' + arm] = ('euler', knots, None)
    for sampler, knots, _ in arms.values():
        G.validate_timesteps(knots, len(knots) - 1, sampler, False, 4.)
        require(G.evaluation_count(knots, sampler, False, 4.) == budget, 'unmatched budget')
    return arms


def contrasts(arms):
    pairs = [(a, b) for a in arms for b in BASES if a != b]
    pairs.extend([('unipc', 'unip'), ('shifted', 'euler'), ('fitted', 'euler'), ('bns_uniform', 'euler'),
                  ('dss_joint', 'dss_coefficients'), ('dss_joint', 'bns_uniform'), ('dss_joint', 'bns_fitted')])
    pairs.extend((a, 'fixed_' + a) for a in DSS)
    return pairs


class Trace:
    """Observe backend calls without installing any model hooks or changing the solver."""
    def __init__(self, backend, condition):
        self.backend = backend
        self.conditional = condition[0].data_ptr()
        self.calls = []
        self.previous = None

    def __getattr__(self, key):
        return getattr(self.backend, key)

    def call(self, x, t, condition, guidance, sc):
        cond = condition[0].data_ptr() == self.conditional
        require(guidance == 4 and t > 0 and (cond or sc is self.previous), 'branch or self-conditioning')
        self.calls.append((t, cond))
        self.previous = sc
        return self.backend.call(x, t, condition, guidance, sc)


def solve(backend, conditions, seed, spec, budget):
    sampler, times, rows = spec
    trace = Trace(backend, conditions[0])
    raw = G.sample(trace, *conditions, steps=len(times) - 1, guidance=4., seed=seed, seeds=[seed] * 8, batch=8,
                   sampler=sampler, timesteps=times, solver_rows=rows)
    points = times[:-1]
    if sampler == 'heun':
        points = [1.] + [t for t in times[1:-1] for _ in range(2)]
    if sampler == 'fireflow':
        points = [1.] + [t + (end - t) / 2 for t, end in zip(times, times[1:])]
    expected = [(t, cond) for t in points for cond in ([True, False] if t <= .75 + 1e-5 else [True])]
    require(trace.calls == expected and len(expected) == budget and len(points) == {19: 11, 15: 9, 103: 59}[budget],
            'branch trace')
    require(raw.shape == (8, 4, 32, 32) and torch.isfinite(raw).all(), 'bad endpoint')
    return raw


def replay(out, split, budget, arms, backend, encoder, prompts, seeds, targets):
    grid = {}
    target = ('heun', uniform(30), None)
    for start in range(0, len(prompts), 8):
        conditions = encoder.encode_many(prompts[start:start + 8])
        for seed in seeds:
            ref = solve(backend, conditions, seed, target, 103)
            if split == 'fresh':
                digest = hashlib.sha256(ref.contiguous().view(torch.uint8).cpu().numpy().tobytes()).digest()
                require(targets.setdefault((start, seed), digest) == digest, 'Heun target changed between budgets')
            equality = {}
            for arm, spec in arms.items():
                raw = solve(backend, conditions, seed, spec, budget)
                if arm in ('euler', 'dss_times'):
                    equality[arm] = raw
                if arm in ('fixed_dss_times', 'fixed_dss_coefficients'):
                    alias = 'dss_times' if arm.endswith('_times') else 'euler'
                    require(torch.equal(raw, equality[alias]), 'Euler control mismatch')
                mse = (raw - ref).square().flatten(1).mean(1)
                for i, value in enumerate(mse.tolist(), start + 1):
                    grid.setdefault((i, seed), {})[arm] = value
                if split != 'calibration':
                    directory = out / split / str(budget) / arm / str(seed)
                    directory.mkdir(parents=True, exist_ok=True)
                    for i, image in enumerate(G.to_images(raw), start + 1):
                        image.save(directory / f'{i}.png')
    return grid


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(out, teacher, device, *, fresh=False):
    prompts, groups = development()
    seeds = SEEDS
    if fresh:
        rows = G.read_prompts(DATA / 'fresh/prompts.txt')
        draws = list(map(int, G.read_prompts(DATA / 'fresh/seeds.txt')))
        require(len(rows) == len(set(rows)) == 64 and len(draws) == len(set(draws)) == 4, 'fresh inputs')
        prompts, seeds = {'fresh': rows}, {'fresh': draws}
    targets = {}
    backend = G.make_backend(teacher, device)
    require(isinstance(backend, G.TorchBackend) and backend.device == device and not backend.guided
            and backend.self_cond and backend.sampler == 'heun' and backend.steps == 30 and backend.core_loops == 3
            and not backend.cuda_graph and not backend.compiled and backend.engine is None
            and not backend.model.training and not any(p.requires_grad for p in backend.model.parameters()),
            'require frozen eager full-depth self-conditioned Regular Heun 30')
    encoder = G.TextEncoder(ENCODER, device)
    scores, pairs = [], []
    for budget in BUDGETS:
        arms = controls(budget, backend, teacher)
        for split, draws in seeds.items():
            grid = replay(out, split, budget, arms, backend, encoder, prompts[split], draws, targets)
            for (p, seed), values in grid.items():
                if fresh:
                    scores.append(dict(budget=budget, prompt=p, group=(p-1)//8+1, seed=seed, **values))
                else:
                    scores.append(dict(budget=budget, split=split, prompt=p, group=(p-1)//4+1, seed=seed, **values))
            if fresh:
                continue  # fresh.py computes the stratified intervals from mse.csv.
            for a, b in contrasts(arms):
                stats = summarize(grid, a, b, SEEDS[split], groups)
                pairs.append(dict(budget=budget, split=split, A=a, B=b, **stats))
    write_csv(out / 'mse.csv', scores)
    if not fresh:
        write_csv(out / 'paired.csv', pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--output', type=Path, required=True, help='new directory for CSVs and PNGs')
    parser.add_argument('--fresh', action='store_true', help='only the 64 post-development prompts')
    args = parser.parse_args(argv)
    require(torch.cuda.is_available(), 'published DSS fits require CUDA noise')
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'set CUBLAS_WORKSPACE_CONFIG=:4096:8')
    require(G.TEXT_ENCODERS[ENCODER][1] == REVISION and torch.get_default_dtype() == torch.float32, 'precision/pin')
    torch.use_deterministic_algorithms(True)
    args.output.mkdir()
    teacher = solstice_hub.checkpoint(TEACHER)
    require(G.file_sha256(teacher, cache=None) == json.loads((DATA / '19/grid.json').read_bytes())['checkpoint_sha256'],
            'wrong Regular checkpoint')
    run(args.output, teacher, torch.device('cuda'), fresh=args.fresh)


if __name__ == '__main__':
    main()
