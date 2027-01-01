"""Offline CPU checks of saved references, neutral grouping and corruption detection."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matched_reflow_records as records
from capture_example import capture


@pytest.fixture
def example(tmp_path):
    source = tmp_path / 'source'
    return source, capture(source)


def test_unselected_roundtrip(example):
    source, campaign_id = example
    campaign = json.loads((source / 'campaign.json').read_bytes())
    rows = records.collect(*example)
    assert [(r['seed'], r['row']) for r in rows] == [(s, i) for s in range(171, 175) for i in range(2)]
    assert len({r['z']['sha256'] for r in rows}) == 4
    for r in rows:
        i = r['row']
        assert r['campaign_id'] == campaign_id and r['prompt'] == campaign['prompts'][i]
        assert r['archive'] == f"{r['seed']}.npz"
        with np.load(source / r['archive'], allow_pickle=False) as data:
            for role, key in [('z', 'noise'), ('x', 'euler'), ('display', 'euler_rgba')]:
                assert r[role] == records.tensor(key, data[key][i])
        trace = json.loads((source / r['trace']).read_bytes())['euler']
        assert [b for b, t, n in trace['calls']].count('c') == 27
        assert [b for b, t, n in trace['calls']].count('u') == 20


def test_unlabeled_pairs_leave_baseline_intact(example):
    baseline = records.project(*example)
    paired = records.project(*example, pairs=True)
    assert baseline == {'unselected.jsonl': paired['unselected.jsonl']}
    assert paired == records.project(*example, pairs=True)
    rows = [json.loads(line) for line in paired['unselected.jsonl'].splitlines()]
    lookup = {r['candidate_id']: r for r in rows}
    seen = []
    for line in paired['pairs.jsonl'].splitlines():
        p = json.loads(line)
        assert set(p) == {'group_id', 'kind', 'candidate_ids'} and p['kind'] == 'unlabeled'
        a, b = (lookup[k] for k in p['candidate_ids'])
        assert a['group_id'] == b['group_id'] == p['group_id']
        assert a['prompt'] == b['prompt'] and a['z'] != b['z']
        assert (a['seed'], b['seed']) in [(171, 172), (173, 174)]
        seen.extend(p['candidate_ids'])
    assert len(seen) == 8 and sorted(seen) == sorted(lookup)


def test_bad_joins(example):
    original = records.collect(*example)
    for field in ('z', 'candidate_id', 'seed', 'campaign_id', 'prompt', 'row'):
        rows = copy.deepcopy(original)
        rows[2][field] = rows[0][field] if field in ('z', 'candidate_id', 'seed') else 'mismatch'
        with pytest.raises(ValueError):
            records.neutral_pairs(rows)
    with pytest.raises(ValueError, match='missing group member'):
        records.neutral_pairs(original[:-1])


def test_rederive_from_source(example, tmp_path):
    folder = tmp_path / 'export'
    folder.mkdir()
    files = records.project(*example, pairs=True)
    for name, content in files.items():
        (folder / name).write_bytes(content)
    records.verify(folder, *example, pairs=True)
    for role in ('z', 'x', 'display'):
        rows = [json.loads(line) for line in files['unselected.jsonl'].splitlines()]
        rows[0][role], rows[2][role] = rows[2][role], rows[0][role]
        (folder / 'unselected.jsonl').write_bytes(b''.join(map(records.encode, rows)))
        with pytest.raises(ValueError, match='digest mismatch'):
            records.verify(folder, *example, pairs=True)
    (folder / 'unselected.jsonl').write_bytes(files['unselected.jsonl'])
    (folder / 'pairs.jsonl').write_bytes(b'')
    with pytest.raises(ValueError, match='digest mismatch'):
        records.verify(folder, *example, pairs=True)
    (folder / 'pairs.jsonl').unlink()
    with pytest.raises(ValueError, match='wrong file set'):
        records.verify(folder, *example, pairs=True)


def test_pinned_source(example):
    source, _ = example
    for name in ('171.npz', '171.json', 'campaign.json'):
        path = source / name
        data = path.read_bytes()
        path.write_bytes(data + b' ')
        with pytest.raises(ValueError, match='digest mismatch'):
            records.project(*example)
        path.write_bytes(data)


def test_trace_and_decode(example):
    source, _ = example
    trace = json.loads((source / '171.json').read_bytes())['euler']
    with np.load(source / '171.npz', allow_pickle=False) as data:
        z, x, rgba = data['noise'], data['euler'], data['euler_rgba']
    with pytest.raises(ValueError, match='first-call'):
        records.check_batch(-z, x, rgba, trace, 2)
    with pytest.raises(ValueError, match='branch trace'):
        records.check_batch(z, x, rgba, dict(trace, calls=trace['calls'][:-1]), 2)
    with pytest.raises(ValueError, match='grid'):
        records.check_batch(z, x, rgba, dict(trace, times=trace['times'][:-1]), 2)
    rgba[0, 0, 0, 0] ^= 1
    with pytest.raises(ValueError, match='RGBA'):
        records.check_batch(z, x, rgba, trace, 2)
    x[0, 0, 0, 0] = np.nan
    for invalid in (x, z[1:], z.astype('float64')):
        with pytest.raises(ValueError, match='invalid float32'):
            records.check_batch(z, invalid, rgba, trace, 2)
