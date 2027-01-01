"""Replay the four FireFlow edit comparisons offline, or redraw with Solstice Turbo."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G

ARMS = {'euler': 9, 'heun': 5, 'fireflow': 8}
LETTERS = 'ABC'


def expected(arm):
    n = ARMS[arm]
    grid = torch.linspace(1., 0., n + 1, dtype=torch.float32).tolist()

    def times(g):
        if arm == 'fireflow':
            return [g[0]] + [(a + b) / 2 for a, b in zip(g, g[1:])]
        if arm == 'heun':
            return [g[0]] + [t for t in g[1:-1] for _ in range(2)]
        return g[:-1]

    return ([(t, 1., 'source') for t in times(grid[::-1])] +
            [(t, 4., 'target') for t in times(grid)])


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


@torch.inference_mode()
def compare(backend, encoder, row, image):
    if (not backend.guided or backend.steps != 20
            or backend.model.core_loops != 3 or backend.self_cond or backend.cuda_graph
            or backend.compiled or backend.engine is not None):
        raise ValueError('expected eager Turbo 20 with three core passes')
    if image.mode != 'RGBA' or image.size != (32, 32):
        raise ValueError('expected native input')
    init = G.init_from_image(image).to(backend.device)
    old, empty = encoder.encode(row['source'])
    new, _ = encoder.encode(row['target'])
    # sample rebuilds the tuples; compare the actual tensors seen by the generator.
    refs = {role: tuple(x.clone() for x in c) for role, c in
            [('source', old), ('target', new), ('empty', empty)]}
    if same(old, new) or same(old, empty) or same(new, empty):
        raise ValueError('ambiguous conditioning')
    outputs, traces = {}, {}
    for arm, steps in ARMS.items():
        plan, trace = expected(arm), []

        def check(module, args, kwargs):
            x, tt, pool, tokens, mask, w = args
            if (x.shape != init.shape or not torch.isfinite(x).all() or kwargs.get('sc') is not None
                    or (not trace and not torch.equal(x, init))):
                raise RuntimeError(f'{arm}: invalid state')
            roles = [r for r, ref in refs.items() if same((tokens, mask, pool), ref)]
            actual = (tt.item(), w.item(), roles[0] if len(roles) == 1 else 'unknown')
            if len(trace) >= 18 or actual != plan[len(trace)]:
                raise RuntimeError(f'{arm}: wrong forward {len(trace)}: {actual}')
            trace.append(actual)

        hook = backend.model.register_forward_pre_hook(check, with_kwargs=True)
        try:
            result = G.sample(backend, new, empty, steps, guidance=4., seed=0, sampler=arm,
                              init=init.clone(), source_condition=old, strength=1., scheduler='uniform')
        finally:
            hook.remove()
        if trace != plan or result.shape != init.shape or not torch.isfinite(result).all():
            raise RuntimeError(f'{arm}: incomplete trace or invalid endpoint')
        outputs[arm] = G.to_image(result)
        traces[arm] = trace
    return outputs, traces


HERE = Path(__file__).resolve().parent
COLUMNS = ('source', 'fireflow', 'euler', 'heun')


def tile(atlas, i, name):
    x, y = 32 * COLUMNS.index(name), 32 * i
    return atlas.crop((x, y, x + 32, y + 32))


def verify_row(row, i, atlas, blind):
    source, old = row['source'], row['old']
    if source.count(old) != 1 or source.replace(old, row['new']) != row['target']:
        raise ValueError('expected one prompt edit')
    marks = row['marks']
    if set(marks) != set(LETTERS) or {m['solver'] for m in marks.values()} != set(ARMS):
        raise ValueError('invalid letter key')
    for mark in marks.values():
        if not {mark['change'], mark['outside']} <= {'yes', 'no', 'unclear'}:
            raise ValueError('invalid visual mark')
    # The reviewer saw opaque grey behind the RGBA pixels. Check every tile in letter order.
    for j, name in enumerate(['source'] + [marks[k]['solver'] for k in LETTERS]):
        enlarged = tile(atlas, i, name).resize((192, 192), Image.Resampling.NEAREST)
        expected_tile = Image.new('RGB', enlarged.size, '#c8c8c8')
        expected_tile.paste(enlarged, mask=enlarged)
        x, y = 208 * j + 8, 240 * i + 40
        if blind.crop((x, y, x + 192, y + 192)) != expected_tile:
            raise ValueError(f"{row['id']}: {name} does not match the review panel")


def replay(priors=None):
    data = json.loads((HERE / 'locality.json').read_text())
    rows = data['cases']
    atlas = Image.open(HERE / 'locality-native.png')
    blind = Image.open(HERE / 'locality-blind.png')
    if (atlas.mode != 'RGBA' or atlas.size != (128, 128) or blind.mode != 'RGB' or blind.size != (832, 960)
            or hashlib.sha256(atlas.tobytes()).hexdigest() != data['native_rgba_sha256']
            or hashlib.sha256(blind.tobytes()).hexdigest() != data['blind_rgb_sha256']):
        raise ValueError('changed comparison pixels')
    for arm in ARMS:
        saved = data['forward_times'][arm]
        if len(saved) != 18 or not all(math.isclose(t, s, abs_tol=1e-3)
                                       for (t, _, _), s in zip(expected(arm), saved, strict=True)):
            raise ValueError(f'{arm}: solver grid mismatch')
    if len(rows) != 4 or len({r['id'] for r in rows}) != 4:
        raise ValueError('expected four distinct sources')
    prompts = [line for line in (HERE.parents[1] / 'prior_prompts.txt').read_text().splitlines()
               if line and not line.startswith('#')]
    for i, row in enumerate(rows):
        verify_row(row, i, atlas, blind)
        if row['source'] != prompts[int(row['id'])]:
            raise ValueError('unknown prompt')
        if priors is not None:
            path = priors / (row['id'] + '.png')
            with Image.open(path) as original:
                if (hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']
                        or original.copy() != tile(atlas, i, 'source')):
                    raise ValueError(f'changed source: {path}')
    return rows, atlas


def tally(rows, solver):
    marks = [m for r in rows for m in r['marks'].values() if m['solver'] == solver]
    return {key: [sum(m[key] == answer for m in marks) for answer in ('yes', 'no', 'unclear')]
            for key in ('change', 'outside')} | {'joint': sum(m['change'] == m['outside'] == 'yes' for m in marks)}


@torch.inference_mode()
def redraw(rows, atlas, out):
    import solstice_hub

    out.mkdir(parents=True)
    device = torch.device('cuda:0')
    checkpoint = solstice_hub.checkpoint()
    digest = 'de8931a0e27702f65bb1e079662bc7d720649b8636cd55754de631015c831399'
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
        raise ValueError('expected release Turbo 20')
    backend = G.TorchBackend(str(checkpoint), device)
    encoder = G.TextEncoder('prism-60m', device, dtype='fp32')
    differences = []
    for i, row in enumerate(rows):
        images, traces = compare(backend, encoder, row, tile(atlas, i, 'source'))
        stem = row['id']
        (out / f'{stem}.json').write_text(json.dumps(traces, indent=2) + '\n')
        for arm, image in images.items():
            image.save(out / f'{stem}-{arm}.png')
            if image != tile(atlas, i, arm):
                differences.append((stem, arm))
    if differences:
        raise SystemExit(f'RGBA differs from the recorded run: {differences}')
    print('All 12 edits match the recorded RGBA pixels.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--priors', type=Path, help='also verify original PNG files in this directory')
    parser.add_argument('--redraw', type=Path, help='run CUDA inference into a new directory')
    args = parser.parse_args()
    cases, native = replay(args.priors)
    print('Recorded marks: [yes, no, unclear]; joint = both yes')
    for group in ('part', 'recolour', 'all'):
        for solver in ARMS:
            print(group, solver, tally([r for r in cases if group in ('all', r['group'])], solver))
    if args.redraw:
        redraw(cases, native, args.redraw)
