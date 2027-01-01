"""Recover references to saved Euler starts and endpoints, optionally grouping candidates."""
import hashlib
import io
import json

import numpy as np


SEEDS = [171, 172, 173, 174]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def read_checked(path, digest):
    require(not path.is_symlink(), f'symlink: {path}')
    data = path.read_bytes()
    require(sha(data) == digest, f'digest mismatch: {path}')
    return data


def check_batch(z, x, rgba, trace, width):
    for a in (z, x):
        require(a.shape == (width, 4, 32, 32) and a.dtype.str == '<f4' and np.isfinite(a).all(),
                'invalid float32 NCHW tensor')
    require((z == z[0]).all(), 'expected one repeated draw per seed')
    require(trace['start'] == sha(z.tobytes()), 'first-call noise mismatch')
    times = trace['times']
    require(len(times) == 28 and times[0] == 1 and times[-1] == 0 and
            np.allclose(times, np.linspace(1, 0, 28), atol=1e-7, rtol=0), 'grid mismatch')
    calls = []
    for t in times[:-1]:
        calls.append(['c', t, width])
        if t <= .75001:
            calls.append(['u', t, width])
    require(trace['calls'] == calls, 'branch trace mismatch')

    # Check against the saved display, never reconstruct x from these pixels.
    rgb = np.rint((x[:, :3].clip(-1, 1) + 1) * 127.5)
    visible = x[:, 3:] > 0
    pixels = np.concatenate([rgb * visible, visible * 255], axis=1).transpose(0, 2, 3, 1)
    require(rgba.dtype == np.uint8 and np.array_equal(rgba, pixels), 'RGBA mismatch')


def tensor(key, row):
    return dict(key=key, shape=list(row.shape), dtype=row.dtype.str, sha256=sha(row.tobytes()))


def collect(source, campaign_id):
    campaign = json.loads(read_checked(source / 'campaign.json', campaign_id))
    prompts = campaign['prompts']
    require(campaign['seeds'] == SEEDS and prompts and len(set(prompts)) == len(prompts), 'wrong plan')
    require(campaign['solver'] == 'euler' and campaign['guidance'] == 4 and
            campaign['split'] == 'development', 'wrong campaign')
    records = []
    starts = set()
    for seed in SEEDS:
        archive, log = f'{seed}.npz', f'{seed}.json'
        hashes = campaign['sha256']
        data = read_checked(source / archive, hashes[archive])
        trace = json.loads(read_checked(source / log, hashes[log]))['euler']
        with np.load(io.BytesIO(data), allow_pickle=False) as pack:
            z, x, rgba = pack['noise'], pack['euler'], pack['euler_rgba']
        check_batch(z, x, rgba, trace, len(prompts))
        require(trace['times'] == campaign['times'], 'grid changed between seeds')
        starts.add(sha(z[0].tobytes()))
        for i, prompt in enumerate(prompts):
            record = dict(campaign_id=campaign_id, group_id=sha(encode([campaign_id, i, prompt])),
                          row=i, prompt=prompt, seed=seed, archive=archive, archive_sha256=hashes[archive],
                          trace=log, trace_sha256=hashes[log], batch_noise_sha256=trace['start'],
                          z=tensor('noise', z[i]), x=tensor('euler', x[i]), display=tensor('euler_rgba', rgba[i]))
            record['candidate_id'] = sha(encode(record))
            records.append(record)
    require(len(starts) == len(SEEDS), 'repeated seed noise')
    return records


def neutral_pairs(records):
    by_group = {}
    ids = set()
    for r in records:
        group = by_group.setdefault(r['group_id'], {})
        require(r['seed'] not in group and r['candidate_id'] not in ids, 'duplicate binding')
        ids.add(r['candidate_id'])
        group[r['seed']] = r
    pairs = []
    for gid, group in by_group.items():
        require(sorted(group) == SEEDS, 'missing group member')
        require(len({(r['campaign_id'], r['prompt'], r['row']) for r in group.values()}) == 1, 'mixed group')
        require(len({r['z']['sha256'] for r in group.values()}) == len(SEEDS), 'shared prior in group')
        for a, b in zip(SEEDS[::2], SEEDS[1::2]):
            members = [group[a]['candidate_id'], group[b]['candidate_id']]
            pairs.append(dict(group_id=gid, candidate_ids=members, kind='unlabeled'))
    return pairs


def project(source, campaign_id, pairs=False):
    records = collect(source, campaign_id)
    files = {'unselected.jsonl': b''.join(map(encode, records))}
    if pairs:
        files['pairs.jsonl'] = b''.join(map(encode, neutral_pairs(records)))
    return files


def verify(folder, source, campaign_id, pairs=False):
    expected = project(source, campaign_id, pairs)
    require(not folder.is_symlink() and {p.name for p in folder.iterdir()} == set(expected), 'wrong file set')
    for name, content in expected.items():
        read_checked(folder / name, sha(content))
