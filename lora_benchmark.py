"""Opt-in, local-only matched-update fixture and clock for train_lora.py.

Not another training loop. The reference uses the ordinary compiled train() path,
including GPU random draws, SC prefetch, compact estimates and optimizer hooks.
"""
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import torch

from lora_fixture import COMMON, REVISION, TEACHER, cpu_phase, digest, pinned_json, require, seal, verify_cpu

BATCHES = (4, 16, 64, 256)


def corpus(root, pin):
    root = root.resolve(strict=True)
    manifest = root / 'captions.jsonl'
    source = root / 'provenance.json'
    require(all(p.resolve(strict=True).is_relative_to(root) for p in (manifest, source)), 'manifest outside slice')
    provenance = json.loads(source.read_text())
    require(provenance['source'] == 'solstice-original' and provenance['split'] == 'train'
            and provenance['seed'] == 42 and re.fullmatch('[0-9a-f]{64}', provenance['source_sha256']),
            'expected seeded original training split')
    require(pin == provenance['manifest_sha256'] == digest(manifest), 'training slice fingerprint mismatch')
    records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    names, ids, paths = set(), set(), set()
    require(len(records) == 1000, 'need exactly 1000 training rows')
    for r in records:
        name = r['file']
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts and path.as_posix() == name and name.endswith('.png'),
                'invalid relative image path')
        real = (root / path).resolve(strict=True)
        require(real.is_relative_to(root) and real.is_file() and digest(real) == r['sha256'], 'image path or digest')
        key = str(r['source_id'])
        require(r['source_id'] is not None and key and name not in names and key not in ids and real not in paths,
                'invalid or duplicate row')
        require(r['caption'].strip() and r['caption'] == r['caption'].strip(), 'empty or untrimmed caption')
        names.add(name)
        ids.add(key)
        paths.add(real)
    require(names == {p.relative_to(root).as_posix() for p in root.rglob('*.png')}, 'unmapped images')
    return sorted(records, key=lambda r: r['file']), provenance


def device_info():
    d = torch.cuda.get_device_properties(0)
    return dict(uuid=str(d.uuid), torch=str(torch.__version__), cuda=torch.version.cuda, name=d.name)


def arguments(t):
    t.add_argument('--benchmark', choices=('preflight', 'prepare-cpu', 'prepare-gpu', 'torch', 'rust'), help='matched update benchmark only')
    t.add_argument('--fixture', type=Path)
    t.add_argument('--manifest-sha256')
    t.add_argument('--native-bin', type=Path)
    t.add_argument('--native-sha256')
    t.add_argument('--encoder-dir', type=Path)
    t.add_argument('--conditioning', type=Path)
    t.add_argument('--conditioning-sha256')
    t.add_argument('--cpu-dir', type=Path)
    t.add_argument('--cpu-sha256')
    t.add_argument('--fixture-sha256')
    t.add_argument('--benchmark-probe', action='store_true')
    t.add_argument('--execute-benchmark', action='store_true', help='without this, check arguments only')


def dispatch(a, api):
    if not a.benchmark:
        require(not (a.fixture or a.manifest_sha256 or a.native_bin or a.benchmark_probe or a.execute_benchmark
                     or a.cpu_dir or a.encoder_dir or a.conditioning or a.fixture_sha256 or a.native_sha256
                     or a.cpu_sha256 or a.conditioning_sha256), 'missing --benchmark')
        return False
    expected = dict(rank=16, alpha=16, lr=1e-4, wd=0., warmup=100, steps=1000, seed=42, precision='bf16',
                    device='cuda', text_encoder='t5gemma', blocks='all', layers='attn+mlp', compile='blocks',
                    triton_train='all', flip=0, p_empty=0., prior_frac=0., flow_shift=1., save_dtype='fp32',
                    schedule='constant', epoch_shuffle=True, log_step_losses=True)
    for name in ('fast_bf16', 'fuse_ab', 'ab_tiles', 'ab_split', 'ab_shadow', 'trim_prompt', 'sparse_sc',
                 'prefetch_sc', 'share_kv', 'check_optimizations'):
        expected[name] = True
    for name, value in expected.items():
        require(getattr(a, name) == value, f'benchmark requires {name}={value}')
    require(api.triton_fusions(a) == api.TRITON_FUSIONS, 'all Triton fusions required')
    for name in ('model config trigger val_frac val_list eval_every save extend_to score_images caption_mix '
                 'adaptive_repeats init_lora init_b rslora cosine reduce_colours text_cache text_encoder_dtype '
                 'set_batch neg_dir train_graph fast_prompt').split():
        require(not getattr(a, name), f'unexpected {name}')
    require(re.fullmatch('[0-9a-f]{64}', a.manifest_sha256 or ''), 'independent training slice digest required')
    require(a.batch in BATCHES and a.fixture and a.checkpoint and not a.data.startswith('hf:'), 'local inputs required')
    require(bool(a.native_bin) == (a.benchmark == 'rust'), 'only rust needs --native-bin')
    require(not a.benchmark_probe or a.benchmark in ('rust', 'torch'), 'probe only in trainer arms')
    if a.benchmark == 'rust':
        require(re.fullmatch('[0-9a-f]{64}', a.native_sha256 or ''), 'native binary pin required')
    if not a.execute_benchmark:
        print('dry run:', a.benchmark, a.batch)
        return True
    require(os.environ.get('HF_HUB_OFFLINE') == '1' and Path(a.checkpoint).is_file(), 'offline checkpoint required')
    require(digest(a.checkpoint) == TEACHER, 'need d62-1224 Regular teacher')
    a.config = str(api.ROOT / 'configs/d62-1224.json')
    records, provenance = corpus(Path(a.data), a.manifest_sha256)
    require(not api.is_pair_folder(a.data) and not api.is_pack(a.data), 'need ordinary training images')
    if a.benchmark in ('preflight', 'prepare-cpu', 'prepare-gpu'):
        a.text_device = 'cpu'
        api.use_teacher(a)
        if a.benchmark == 'prepare-gpu' or (a.benchmark == 'preflight' and a.cpu_dir):
            require(a.cpu_dir and a.cpu_sha256, 'sealed CPU fixture required')
            m = verify_cpu(api, a, records, provenance)
            if a.benchmark == 'prepare-gpu':
                prepare_draws(api, a, m)
        else:
            cpu_phase(api, a, records, provenance)
        return True
    m = pinned_json(a.fixture / 'fixture.json', a.fixture_sha256)
    require(m['provenance'] == provenance and m['records'] == records and m['encoder'] == REVISION
            and m['checkpoint'] == TEACHER and m['version'] == 3, 'fixture mismatch')
    require(not Path(a.out).exists(), 'output already exists')
    if a.benchmark == 'rust':
        # Do not initialise a CUDA context in this process before exec.
        native = a.native_bin.resolve(strict=True)
        require(digest(native) == a.native_sha256, 'untrusted native binary')
        os.execv(native, [str(native), '--benchmark', str(a.fixture), '--checkpoint', a.checkpoint,
                          '--manifest-sha256', a.manifest_sha256, '--fixture-sha256', a.fixture_sha256,
                          '--batch', str(a.batch), '--cuda', '0', '--steps', '1000', '--out',
                          str(Path(a.out) / 'lora.safetensors'), *(['--benchmark-probe'] if a.benchmark_probe else [])])
    require(m['device'] == device_info(), 'CUDA generator environment changed')
    for name in ('init.safetensors', 'common.safetensors', f'{a.batch}.safetensors'):
        require(digest(a.fixture / name) == m['files'][name], f'fixture changed: {name}')
    a.init_lora = str(a.fixture / 'init.safetensors')
    a.bench = Clock(api, a, m)
    return False


def prepare_draws(api, a, m):
    from safetensors.torch import save_file
    root = a.fixture
    root.mkdir(mode=0o700)
    for name in COMMON:
        shutil.copyfile(a.cpu_dir / name, root / name)
        require(digest(root / name) == m['files'][name], 'CPU payload changed during copy')
    offsets = {}
    for b in BATCHES:
        gen = torch.Generator().manual_seed(a.seed + api.PLAN_SEED_OFFSET)
        picks, _ = api.epoch_plan(len(m['records']), 1000, b, gen)
        x = torch.empty((b, 4, 32, 32), device='cuda')
        rng = torch.Generator(device='cuda').manual_seed(a.seed)
        offsets[b], times, flags = [], [], []
        with (root / f'{b}.noise').open('xb') as f:
            for _ in range(20):
                for t, eps, use, rows in api.sc_draws(x, 1., 50, rng):
                    require(torch.equal(use.nonzero().flatten(), rows), 'SC row order')
                    times.append(t.cpu())
                    flags.append(use.cpu())
                    f.write(eps.cpu().numpy().tobytes())
                offsets[b].append(rng.get_offset())
        save_file(dict(picks=picks.float(), time=torch.stack(times), sc=torch.stack(flags)), root / f'{b}.safetensors')
    m.update(offsets=offsets, cpu_sha256=a.cpu_sha256, device=device_info())
    seal(root, 'fixture.json', m, [*COMMON, *(f'{b}.{ext}' for b in BATCHES for ext in ('noise', 'safetensors'))])


def checked_optimizations(bench, compare, run, features):
    try:
        summary = compare(run, tuple(features))
    except torch.OutOfMemoryError:
        if bench is not None:
            raise
        print('WARNING: not enough GPU memory to check the optimizations against plain training', flush=True)
        return None
    if bench is not None:
        bench.checked = list(features)
    return summary


class Clock:
    def __init__(self, api, a, manifest):
        from safetensors.torch import load_file
        self.api = api
        self.a, self.manifest = a, manifest
        self.common = load_file(a.fixture / 'common.safetensors')
        self.schedule = load_file(a.fixture / f'{a.batch}.safetensors')
        self.rng = torch.Generator(device='cuda').manual_seed(a.seed)
        self.offsets = []
        self.checked = []
        self.probe = a.benchmark_probe
        self.probe_losses = []

    def conditioning(self, strings):
        require(strings == self.manifest['strings'], 'caption mismatch')
        return tuple(self.common[k] for k in ('tokens', 'mask', 'pool'))

    def check(self, x0, ids, width, plan, adapters):
        require(torch.equal(self.common['x0'], x0.permute(0, 2, 3, 1).cpu()), 'image mismatch')
        require(torch.equal(self.common['ids'], ids) and width == self.manifest['width'], 'conditioning mismatch')
        require(torch.equal(self.schedule['picks'], plan), 'schedule mismatch')
        from safetensors.torch import load_file
        initial = load_file(self.a.init_lora)
        for name, mod in adapters.items():
            for suffix, value in zip(('A', 'B'), mod.export()):
                require(torch.equal(value, initial[f'{name}.{suffix}']), 'initial factors changed')

        require(self.checked, 'optimization check not run')
        self.before = torch._dynamo.utils.counters['stats']['unique_graphs']

    def evidence(self, blocks):
        graphs = torch._dynamo.utils.counters['stats']['unique_graphs'] - self.before
        require(graphs > 0 and len(blocks.blocks) == 18 and blocks.step.graph is not None
                and all(call is not None and block._compiled_call_impl is call
                        for block, call in zip(blocks.blocks, blocks.compiled, strict=True)), 'compiled path not observed')
        return dict(checked=self.checked, compiled_graphs=graphs, compiled_blocks=len(blocks.blocks),
                    captured_step=True, sc_graphs=sorted(blocks.estimate.graphs))

    def snapshot(self, adapters, step, gradient):
        from safetensors.torch import save_file
        state = {}
        for name, mod in adapters.items():
            for side in ('A', 'B'):
                p = getattr(mod, side)
                state[f'{name}.{side}'] = (p.grad if gradient else p).detach().cpu().contiguous()
        kind = 'grad' if gradient else 'weights'
        save_file(state, Path(self.a.out) / f'{kind}-{step}.safetensors')

    def probe_step(self, step, loss, opt, params, adapters, blocks):
        self.snapshot(adapters, step, False)
        self.probe_losses.append(loss.item())
        if step == 2:
            self.verify_stream(opt, params, step)
            report = dict(backend='torch', batch=self.a.batch, fixture=self.a.fixture_sha256, updates=step,
                          losses=self.probe_losses, device=self.manifest['device']['uuid'], width=self.manifest['width'],
                          evidence=self.evidence(blocks))
            (Path(self.a.out) / 'probe.json').write_text(json.dumps(report, allow_nan=False))

    def window(self, draws):
        self.offsets.append(self.rng.get_offset())
        return draws

    def verify_draws(self):
        # After the save timestamp, independently replay the private generator.
        # Same implementation, shape, generator seed and per-window CUDA offsets;
        # no reference retention or extra reductions in the measured loop.
        b = self.a.batch
        rng = torch.Generator(device='cuda').manual_seed(self.a.seed)
        x = torch.empty((b, 4, 32, 32), device='cuda')
        noise = hashlib.sha256()
        for w, offset in enumerate(self.offsets):
            for j, (t, eps, use, rows) in enumerate(self.api.sc_draws(x, 1., 50, rng)):
                i = 50 * w + j
                require(torch.equal(self.schedule['time'][i], t.cpu()), 'time mismatch')
                mask = self.schedule['sc'][i]
                require(torch.equal(mask, use.cpu()) and torch.equal(mask.nonzero().flatten(), rows.cpu()), 'SC mismatch')
                noise.update(eps.cpu().numpy().tobytes())
            require(rng.get_offset() == offset, 'draw offset mismatch')
        if self.probe:
            with (self.a.fixture / f'{b}.noise').open('rb') as f:
                expected = hashlib.sha256(f.read(50*b*4096*4)).hexdigest()
        else:
            expected = self.manifest['files'][f'{b}.noise']
        require(noise.hexdigest() == expected, 'noise mismatch')

    def verify_stream(self, opt, params, count):
        windows = (count+49)//50
        require(self.offsets == self.manifest['offsets'][str(self.a.batch)][:windows] and len(self.offsets) == windows, 'draw stream changed')
        self.verify_draws()
        steps = {int(opt.state[p]['step'].item()) for p in params}
        require(len(params) == 256 and steps == {count}, 'incomplete optimizer')
        return steps.pop()

    def finish(self, opt, params, optimizations, blocks):
        saved = time.monotonic_ns()
        steps = self.verify_stream(opt, params, 1000)
        log = [json.loads(s) for s in (Path(self.a.out) / 'log.jsonl').read_text().splitlines()]
        losses = [x for rec in log for x in rec['losses']]
        require(len(losses) == 1000 and [r['step'] for r in log] == list(range(50, 1001, 50)), 'missing loss')
        group = opt.param_groups[0]
        recipe = dict(rank=self.a.rank, alpha=self.a.alpha, seed=self.a.seed, accumulate=1, warmup=self.a.warmup,
                      lr=group['lr'], wd=group['weight_decay'], optimizer=type(opt).__name__, betas=group['betas'],
                      eps=group['eps'], clip=1., loss='weighted-v1', window=[501, 1000])
        report = dict(backend='torch', sprites=len(self.manifest['records']), exposures=1000*self.a.batch,
                      batch=self.a.batch, updates=steps, evidence=self.evidence(blocks), first_s=self.first, saved_ns=saved, recipe=recipe,
                      steady_s=self.steady, steady_updates=500, fixture=digest(self.a.fixture / 'fixture.json'),
                      width=self.manifest['width'], losses=losses, optimizations=optimizations, compile=self.a.compile,
                      draw_windows=len(self.offsets), device=self.manifest['device']['uuid'])
        (Path(self.a.out) / 'updates.json').write_text(json.dumps(report, allow_nan=False))
