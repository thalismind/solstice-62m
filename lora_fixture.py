"""CPU-only input checks and common conditioning for matched LoRA updates."""
import hashlib
import json
from pathlib import Path

import torch

REVISION = 'f7593b977d03307f371ad1e45d23a4ef83321435'
# Git LFS object ID at 6391630, pytorch/d62-1224/teacher.safetensors.
TEACHER = 'cef2731f5db023e5be5b1e8d8e72ba494abaa4b709bbb14e1bee16dc442514ef'
COMMON = ('common.safetensors', 'init.safetensors')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def pinned_json(path, pin):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, f'wrong seal: {path.name}')
    return json.loads(raw)


def seal(root, name, metadata, files):
    require({p.name for p in root.iterdir()} == set(files), 'unexpected fixture files')
    path = root / name
    metadata['files'] = {f: digest(root / f) for f in sorted(files)}
    path.write_text(json.dumps(metadata, sort_keys=True, allow_nan=False))
    for f in root.iterdir():
        f.chmod(0o400)
    root.chmod(0o500)
    print(f'{name} sha256: {digest(path)}', flush=True)


def encoder_assets(root):
    # Local path, not an HF alias: both tokenizer and model must use these bytes.
    lines = (Path(__file__).parent / 'configs/benchmark-t5gemma.sha256').read_text().splitlines()
    assets = {name: sha for sha, name in (line.split() for line in lines)}
    require({p.name for p in root.iterdir()} - {'README.md', '.gitattributes'} == assets.keys(),
            'unexpected T5Gemma snapshot contents')
    for name, sha in assets.items():
        require(digest(root / name) == sha, f'unpinned T5Gemma asset: {name}')


def import_conditioning(root, pin, strings):
    from safetensors.torch import load_file
    m = pinned_json(root / 'conditioning.json', pin)
    file = root / 'conditioning.safetensors'
    require(m['revision'] == REVISION and m['sha256'] == digest(file), 'untrusted conditioning')
    names = m['strings']
    index = {s: i for i, s in enumerate(names)}
    require(len(names) == len(index) and set(strings) <= index.keys(), 'missing/duplicate encoded caption')
    ids = torch.tensor([index[s] for s in strings])
    state = load_file(file)
    require(all(len(x) == len(names) for x in state.values()), 'encoder output length')
    return tuple(state[key][ids] for key in ('tokens', 'mask', 'pool'))


def check_encoding(tensors, strings):
    n = len(strings)
    tokens, mask, pool = tensors
    require(tokens.shape == (n, 64, 2304) and tokens.dtype == torch.float16 and mask.shape == (n, 64)
            and mask.dtype == torch.bool and pool.shape == (n, 2304) and pool.dtype == torch.float32,
            'wrong conditioning shape/dtype')
    # Texts puts the unprefixed unconditional prompt first. This tokenizer
    # gives it no active positions. No training caption may use that sentinel.
    require(n > 1 and strings[0] == '' and all(strings[1:]), 'expected one leading empty prompt')
    require(not mask[0].any() and not tokens[0].count_nonzero() and not pool[0].count_nonzero(),
            'invalid empty prompt')
    tokens, mask, pool = tokens[1:], mask[1:], pool[1:]
    require(mask[:, 0].all() and not (mask[:, 1:] & ~mask[:, :-1]).any(), 'missing or non-prefix mask')
    require(torch.isfinite(pool).all(), 'nonfinite conditioning')
    for tok, m, p in zip(tokens.split(64), mask.split(64), pool.split(64)):
        require(torch.isfinite(tok).all() and not tok[~m].count_nonzero() and tok.abs().amax((1, 2)).gt(0).all(),
                'invalid or missing token states')
        require(torch.allclose(tok.float().sum(1) / m.sum(1)[:, None], p, atol=1e-5, rtol=1e-5), 'pool mismatch')


def inputs(api, a, records):
    images, captions, files = api.read_folder(a.data, names=True)
    require(list(zip(files, captions)) == [(r['file'], r['caption']) for r in records], 'input order')
    caps = [api.template(t) for t in captions]
    mirrored = [api.template(api.mirror_text(t)) for t in captions]
    strings = [''] + sorted(set(caps + mirrored) - {''})
    ids = {s: i for i, s in enumerate(strings)}
    x0 = api.to_x0(images, 'cpu').permute(0, 2, 3, 1).contiguous()
    return x0, strings, torch.tensor([ids[s] for s in caps], dtype=torch.float32)


def cpu_phase(api, a, records, provenance):
    from safetensors.torch import save_file
    x0, strings, ids = inputs(api, a, records)
    if a.conditioning:
        require(not a.encoder_dir, 'choose imported conditioning or local encoder')
        tensors = import_conditioning(a.conditioning, a.conditioning_sha256, strings)
    else:
        require(a.encoder_dir and not a.conditioning_sha256, 'need a pinned full encoder or conditioning')
        encoder_assets(a.encoder_dir)
        if a.benchmark == 'preflight':
            return
        # Always CPU. No use of the mutable Hugging Face main ref or training text cache.
        text = api.Texts(strings, torch.device('cpu'), [str(a.encoder_dir.resolve())])
        require(text.strings == strings, 'unexpected caption order')
        tensors = text.sets[0]
    check_encoding(tensors, strings)
    if a.benchmark == 'preflight':
        return
    root = a.fixture
    root.mkdir(mode=0o700)
    tokens, mask, pool = tensors
    save_file(dict(x0=x0, tokens=tokens, mask=mask, pool=pool, ids=ids), root / COMMON[0])
    model = api.load_teacher('cpu')
    torch.manual_seed(a.seed)
    adapters = api.add_adapters(model, 16, 16, 'all', 'attn+mlp')
    api.save_lora(adapters, root / COMMON[1], dict(rank=16, alpha=16, blocks='all', layers='attn+mlp',
                  base=api.BASE, trigger='', train_steps=0, train_sprites=len(records)))
    seal(root, 'cpu.json', dict(version=3, records=records, provenance=provenance, encoder=REVISION,
         conditioning=a.conditioning_sha256, strings=strings, width=api.trim_width(mask), checkpoint=TEACHER), COMMON)


def verify_cpu(api, a, records, provenance):
    from safetensors.torch import load_file
    root = a.cpu_dir
    m = pinned_json(root / 'cpu.json', a.cpu_sha256)
    require(m['version'] == 3 and m['records'] == records and m['provenance'] == provenance
            and m['checkpoint'] == TEACHER and m['encoder'] == REVISION and set(m['files']) == set(COMMON),
            'CPU manifest mismatch')
    for name in COMMON:
        require(m['files'][name] == digest(root / name), f'CPU fixture changed: {name}')
    x0, strings, ids = inputs(api, a, records)
    f = load_file(root / COMMON[0])
    require(strings == m['strings'] and torch.equal(x0, f['x0']) and torch.equal(ids, f['ids'])
            and api.trim_width(f['mask']) == m['width'], 'CPU input mismatch')
    check_encoding((f['tokens'], f['mask'], f['pool']), strings)
    model = api.load_teacher('cpu')
    adapters = api.add_adapters(model, 16, 16, 'all', 'attn+mlp')
    meta, _ = api.load_init_lora(adapters, root / COMMON[1], 16, 16, 'all', 'attn+mlp', False)
    require(len(adapters) == 128 and int(meta['train_steps']) == 0 and int(meta['train_sprites']) == len(records),
            'not a step-zero adapter')
    for mod in adapters.values():
        a0, b0 = mod.export()
        require(torch.isfinite(a0).all() and a0.count_nonzero() and not b0.count_nonzero(), 'invalid fresh factors')
    return m
