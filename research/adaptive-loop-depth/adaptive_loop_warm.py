"""Warm Torch integration: summarize the saved comparison, or reproduce it with --out on CUDA."""
import argparse
import csv
import random
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import numpy as np
import torch

from adaptive_loop_depth import G, HERE, WINDOWS, solstice_hub
from temporal_loop_placement import PROMPTS, metrics, seeds
import benchmark as B

ARMS = {"F20": 20, "Q4": 20, "F19": 19, "F18": 18}
REPEATS = {1: 5, 16: 3}
MODES = ("graph", "eager")
SEEDS = seeds(0) + seeds(1)
MARGIN = .025


def plan(block):
    rng = random.Random(80101 + block // 2)
    cells = []
    for mode in MODES:
        for batch in REPEATS:
            order = list(ARMS)
            rng.shuffle(order)
            cells.extend((mode, batch, arm) for arm in order)
    return cells[::-1] if block % 2 else cells


def phase(rows, frozen=None):
    """Use both block medians; never select a new control in confirmation."""
    times = {}
    start = 0 if frozen is None else 2
    expected = [(i, mode, batch, arm, rep) for i in (start, start + 1)
                for mode, batch, arm in plan(i) for rep in range(REPEATS[batch])]
    for key, r in zip(expected, rows, strict=True):
        i, mode, batch, arm, _ = key
        actual = (int(r['block']), r['mode'], int(r['batch']), r['arm'], int(r['repeat']))
        t = float(r['seconds'])
        if actual != key or not np.isfinite(t) or t <= 0:
            raise ValueError(f"Invalid timing at {key}")
        times.setdefault((i, mode, batch, arm), []).append(t)

    results = {}
    for mode in MODES:
        for batch in REPEATS:
            blocks = [{a: median(times[i, mode, batch, a]) for a in ARMS} for i in (start, start + 1)]
            sec = {a: median(b[a] for b in blocks) for a in ARMS}
            nearest = min(('F19', 'F18'), key=lambda a: abs(sec[a] - sec['Q4']))
            prior = frozen[mode, batch] if frozen is not None else None
            control = prior['control'] if prior else nearest
            residual = sec[control] / sec['Q4'] - 1
            matched = ((not prior or prior['matched']) and nearest == control and abs(residual) <= MARGIN + 1e-12
                       and sec['F18'] <= sec['Q4'] and all(b['F18'] < b['F19'] < b['F20'] and b['Q4'] < b['F20']
                                                          for b in blocks))
            results[mode, batch] = dict(seconds=sec, control=control, matched=matched, residual=residual,
                                        reduction=1 - sec['Q4'] / sec['F20'])
    return results


class DepthRoute:
    """One dedicated Torch backend. Shape alone cannot distinguish the two unrolled CUDA graphs."""
    guided = True
    self_cond = False

    def __init__(self, backend):
        if (backend.guided, backend.self_cond, backend.steps, backend.sampler, backend.model.core_loops,
                backend.model.dec_loops) != (True, False, 20, 'euler', 3, 2):
            raise ValueError('Expected Turbo 20')
        self.backend = backend
        self.graphs = {3: backend.graphs, 2: {}}

    def call(self, x, t, condition, guidance, sc):
        depth = 2 if self.window and self.window[0] < t <= self.window[1] else 3
        self.backend.model.core_loops = depth
        self.backend.graphs = self.graphs[depth]
        return self.backend.call(x, t, condition, guidance, sc)

    def solver(self, data, offset, batch, arm):
        noise, (cond, empty) = data
        i = offset % 32
        if i + batch > 32 or offset + batch > len(noise):
            raise ValueError('Batch crosses a prompt pack')
        x = noise[offset:offset + batch]
        c = tuple(t[i:i + batch] for t in cond)
        grid = torch.linspace(1, 0, ARMS[arm] + 1).tolist()

        def solve():
            self.window = WINDOWS.get(arm)
            try:
                return G._integrate(self, x, grid, 'euler', c, empty, 4.)
            finally:
                self.backend.model.core_loops = 3
                self.backend.graphs = self.graphs[3]

        return solve

    def keys(self):
        return {(depth, key) for depth, graphs in self.graphs.items() for key in graphs}


def setup(route, data, offset):
    backend = route.backend
    model = backend.model
    for batch in REPEATS:
        for arm, steps in ARMS.items():
            solve = route.solver(data, offset, batch, arm)
            backend.cuda_graph = False
            trace = []
            with ExitStack() as hooks:
                def start(_, args):
                    trace.append([args[1][0].item(), 0, 0])

                def core(*_):
                    trace[-1][1] += 1

                def decoder(*_):
                    trace[-1][2] += 1

                hooks.enter_context(model.register_forward_pre_hook(start))
                hooks.enter_context(model.bottleneck[0].register_forward_hook(core))
                hooks.enter_context(model.outer_decoder[0].register_forward_hook(decoder))
                ref = solve()
            expected = [[t, 2 if arm == 'Q4' and j >= 15 else 3, 2]
                        for j, t in enumerate(torch.linspace(1, 0, steps + 1).tolist()[:-1])]
            if trace != expected or not torch.isfinite(ref).all():
                raise RuntimeError(f'Invalid eager solve: {batch} {arm}')
            backend.cuda_graph = True
            B.time_runs(solve, backend.device, warmup=0, repeats=1)  # capture outside the comparison
            if not torch.equal(ref, solve()):
                raise RuntimeError(f'Graph replay differs from eager: {batch} {arm}')
    captured = {(depth, key[0][0][0]) for depth, key in route.keys()}
    if len(route.keys()) != 4 or captured != {(d, b) for d in (2, 3) for b in REPEATS}:
        raise RuntimeError('Expected one graph per depth and batch size')


def timed_block(route, data, block, offset):
    backend = route.backend
    keys = route.keys()
    for mode, batch, arm in plan(block):
        backend.cuda_graph = mode == 'graph'
        solve = route.solver(data, offset, batch, arm)
        ticks = []

        def clock():
            ticks.append(time.perf_counter())
            return ticks[-1]

        B.time_runs(solve, backend.device, warmup=1, repeats=REPEATS[batch], clock=clock)
        if route.keys() != keys:
            raise RuntimeError('Unexpected graph capture during timing')
        for rep, (start, end) in enumerate(zip(ticks[::2], ticks[1::2], strict=True)):
            yield dict(block=block, mode=mode, batch=batch, arm=arm, repeat=rep, seconds=end - start)


def fidelity(route, data):
    route.backend.cuda_graph = True
    keys = route.keys()
    for batch in REPEATS:
        for arm in ARMS:
            result = torch.cat([route.solver(data, i, batch, arm)() for i in range(0, 64, batch)])
            if not torch.isfinite(result).all() or route.keys() != keys:
                raise RuntimeError('Invalid fidelity solve')
            x, images = result.cpu().numpy(), np.stack(G.to_images(result))
            if arm == 'F20':
                ref, base = x, images
                continue
            for i, seed in enumerate(SEEDS):
                p = PROMPTS[i % 32]
                yield dict(batch=batch, arm=arm, design=p['design'], family=p['family'], seed=seed, block=i // 32,
                           **metrics(x[i], images[i], ref[i], base[i]))


def write(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(out):
    out.mkdir(parents=True)
    device = torch.device('cuda', torch.cuda.current_device())
    watch = B.Watch(device, retries=0)

    def check_gpu():
        if watch.lister() or watch.utilization() is None:
            raise RuntimeError('Other compute process or unavailable GPU telemetry; discard timings')

    check_gpu()
    checkpoint = solstice_hub.checkpoint('pytorch/d62-1224/student-20-step.safetensors')
    if B.sha256_prefix(checkpoint, 64) != 'de8931a0e27702f65bb1e079662bc7d720649b8636cd55754de631015c831399':
        raise ValueError('Expected the released Turbo 20 checkpoint')
    conditions = G.TextEncoder('prism-60m', device, 'fp32').encode_many([p['prompt'] for p in PROMPTS])
    noise = torch.stack([torch.randn((4, 32, 32), device=device, generator=torch.Generator(device=device).manual_seed(s))
                         for s in SEEDS])
    data = noise, conditions
    route = DepthRoute(G.TorchBackend(checkpoint, device, engine='torch'))
    rows, frozen = [], None
    for start, offset in ((0, 0), (2, 48)):
        check_gpu()
        setup(route, data, offset)
        check_gpu()
        trials = []
        for block in (start, start + 1):
            trials.extend(timed_block(route, data, block, offset))
            check_gpu()
        frozen = phase(trials, frozen)
        rows.extend(trials)
    pairs = list(fidelity(route, data))
    check_gpu()
    write(out / 'warm_times.csv', rows)
    write(out / 'warm_pairs.csv', pairs)


def report(folder):
    times = list(csv.DictReader((folder / 'warm_times.csv').read_text().splitlines()))
    pairs = list(csv.DictReader((folder / 'warm_pairs.csv').read_text().splitlines()))
    frozen = None
    for label, rows in [('Discovery', times[:len(times)//2]), ('Confirmation', times[len(times)//2:])]:
        frozen = phase(rows, frozen)
        for key, r in frozen.items():
            print(label, *key, {a: round(v * 1000, 3) for a, v in r['seconds'].items()}, 'ms',
                  f"Q4 reduction {r['reduction']:.2%}", r['control'], f"{r['residual']:+.2%}",
                  'matched' if r['matched'] else 'unmatched')
    sample = np.random.default_rng(42).integers(32, size=(10000, 32))
    for batch in REPEATS:
        groups = {}
        for arm in ('Q4', 'F19', 'F18'):
            group = [r for r in pairs if int(r['batch']) == batch and r['arm'] == arm]
            if [int(r['seed']) for r in group] != SEEDS:
                raise ValueError('Missing or reordered pairs')
            groups[arm] = group
            means = {}
            for field in ('alpha_xor_px', 'common_rgb_mae', 'endpoint_mse'):
                values = [float(r[field]) for r in group if r[field]]
                means[field] = float(np.mean(values)) if values else None
            unchanged = np.array([int(r['alpha_xor_px']) == 0 for r in group]).reshape(2, 32).sum(0)
            interval = np.percentile(unchanged[sample].sum(1), [2.5, 97.5])
            print(batch, arm, unchanged.sum(), 'unchanged, 95% interval', interval, means)
        for field in ('common_rgb_mae', 'endpoint_mse'):
            errors = [(float(q[field]), float(f[field])) for q, f in zip(groups['Q4'], groups['F19'])
                      if q[field] and f[field]]
            print(field, 'Q4 lower:', sum(q < f for q, f in errors), 'F19 lower:', sum(f < q for q, f in errors))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Run on CUDA in a new folder; omit for saved results only')
    args = parser.parse_args()
    if args.out:
        run(args.out)
    report(args.out or HERE)
