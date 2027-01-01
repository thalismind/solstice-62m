"""CPU fixtures for paired Reflow exports and blind sheet replay."""
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reflow_paired_eval as ev


def fixture(root):
    data = root / 'data'
    data.mkdir()
    rows = []
    for i in range(8):
        png = data / f'{i}.png'
        Image.new('RGBA', (32, 32), (i, 0, 0, 255)).save(png)
        png.with_suffix('.txt').write_text(str(i))
        rows.append(dict(file=png.name, prompt=str(i), sha256=ev.digest(png), source=ev.LIBS[i // 4],
                         split=ev.SPLITS[(i // 2) % 2]))
    (root / 'manifest.json').write_text(json.dumps(rows))
    (root / 'splits.json').write_text(json.dumps({r['file']: r['split'] for r in rows}))


def runs(root, end):
    dirs = [root / f'{arm}-{end}' for arm in ev.ARMS]
    steps = ev.LONG if end == 3000 else (500,)
    exports = {s: dirs if s == 500 else [d / f'step_{s}' for d in dirs] for s in steps}
    for arm, d in enumerate(dirs):
        d.mkdir()
        weights = dict(graph_weight=.001 * arm, vector_weight=.001 * arm)
        cli = dict(steps=end, seed=101, batch=8, accum=1, eval_batch=8, eval_every=250, log_every=1, warmup=200,
                   cooldown=0., ema=.999, target_solver='euler', student_steps=4, improved_reflow=True,
                   reflow_prism=True, reflow_time='u', reflow_loss='huber', reflow_samples=[4, 8], reflow_audit=True,
                   precision='bf16', flip='off', p_short=0., p_row=0., p_reorder=0., p_empty=0., init='',
                   source_weights='', upweight_ids='', out=d.name, teacher='t', data='d', splits='s', **weights)
        if end == 3000:
            cli.update(reflow_sample_every=1500, reflow_keep_state=True, reflow_extend_from='')
        record = dict(train_steps=end, reflow_steps=20, w_range=[1., 7.], **weights)
        (d / 'config.json').write_text(json.dumps(dict(cli=cli, distill=record)))
        checkpoints = []
        with (d / 'metrics.jsonl').open('w') as f:
            for k in range(end + 1):
                if k % 250 == 0:
                    scores = dict(holdout_design=.125, train=.25)
                    checkpoints.append(dict(step=k, **scores))
                    print(json.dumps({'kind': 'eval', 'step': k, **{'distill/' + s: x for s, x in scores.items()}}), file=f)
                if k < end:
                    row = dict(kind='train', step=k, loss=1 + arm, grad_norm=1., lr=round(min(1, (k + 1) / 200), 5),
                               pair_sha256=sha256(str(k).encode()).hexdigest())
                    if arm:
                        row.update(velocity_loss=1, graph_loss=.5, vector_loss=.5)
                    print(json.dumps(row), file=f)
        (d / 'pick.json').write_text(json.dumps(dict(end_step=end, per_checkpoint=checkpoints)))
        for s in steps:
            folder = exports[s][arm]
            if folder != d:
                folder.mkdir()
            for seed in ev.SEEDS:
                fields = {k: np.full((4, 4, 32, 32), .25 if k in ev.CONTROLS else arm + s / 10000, np.float32)
                          for k in ev.ARRAYS}
                np.savez(folder / f'samples_{seed}.npz', **fields)
    return dirs, exports


def test_audit_and_blind_replay(tmp_path):
    fixture(tmp_path)
    ref, _, _ = ev.audit(tmp_path, *runs(tmp_path, 500))
    dirs, exports = runs(tmp_path, 3000)
    report, held, grids = ev.audit(tmp_path, dirs, exports, ref)
    assert len(report['velocity_mse']) == 13 and len(report['pins']['controls']) == 6
    a, b = tmp_path / 'a', tmp_path / 'b'
    ev.sheets(a, 1500, held, grids)
    order = ev.load(a / 'order.json')
    ev.sheets(b, 1500, held, grids, order)
    assert len(list((a / 'blind').glob('*.png'))) == 8
    for f in (a / 'blind').iterdir():
        assert ev.digest(f) == ev.digest(b / 'blind' / f.name)
    for source in ('source_a', 'source_b'):
        with Image.open(a / f'blind/1500_{source}_900_1x.png') as sheet:
            side = order[f'1500_{source}_900_4'][0]
            assert sheet.getpixel((102, 22))[0] == (255 if side == 'A' else 147)
    with pytest.raises(FileExistsError):
        ev.sheets(a, 1500, held, grids)
    with pytest.raises(ValueError, match='no pilot'):
        ev.sheets(a, 500, held, grids)
    with pytest.raises(ValueError, match='wrong sample step'):
        ev.audit(tmp_path, dirs, {1500: exports[3000], 3000: exports[1500]}, ref)
    path = exports[3000][1] / 'samples_901.npz'
    with np.load(path) as arrays:
        changed = dict(arrays)
    changed['teacher'][0, 0, 0, 0] += .01
    np.savez(path, **changed)
    with pytest.raises(ValueError, match='replay mismatch'):
        ev.audit(tmp_path, dirs, exports, ref)


def test_reflow_paired_cli(tmp_path, monkeypatch, capsys):
    """Follow the documented file layout and pass the serialized pilot pins to long."""
    def run(*args):
        monkeypatch.setattr(sys, 'argv', [ev.__file__, *map(str, args)])
        ev.main()
        return json.loads(capsys.readouterr().out)

    fixture(tmp_path)
    pilots, _ = runs(tmp_path, 500)
    longer, _ = runs(tmp_path, 3000)
    pilot = run('pilot', tmp_path, *pilots)
    reference = tmp_path / 'pilot.json'
    reference.write_text(json.dumps(pilot))
    review = tmp_path / 'review'
    report = run('long', tmp_path, *longer, reference, '--sheets', review)
    assert report['pins'] == pilot['pins']
    for step in ev.LONG:
        folder = review / str(step)
        ballot = (folder / 'blind/ballot.txt').read_text()
        votes = folder / 'votes.txt'
        votes.write_text(ballot.replace('?', 'T'))
        result = run('tally', tmp_path, step, folder / 'order.json', votes)
        assert result['counts']['all'] == dict(pixel=0, paper=0, tie=16)
    pilot['pins']['prefix'] = '0' * 64
    reference.write_text(json.dumps(pilot))
    with pytest.raises(ValueError, match='first 500 pairs'):
        run('long', tmp_path, *longer, reference)


def test_input_and_prefix_checks(tmp_path):
    fixture(tmp_path)
    rows = ev.inputs(tmp_path)
    projected = ev.exposure(rows)
    assert all(sum(map(sum, projected[k].values())) == k * 8 for k in (500, *ev.LONG))
    dirs, exports = runs(tmp_path, 500)
    path = dirs[1] / 'metrics.jsonl'
    original = path.read_text()
    path.write_text(original.replace(sha256(b'499').hexdigest(), 'a' * 64))
    with pytest.raises(ValueError, match='pair sequence'):
        ev.audit(tmp_path, dirs, exports)
    path.write_text(original + original)
    with pytest.raises(ValueError, match='sequence'):
        ev.audit(tmp_path, dirs, exports)
    (tmp_path / 'data/0.txt').write_text('other')
    with pytest.raises(ValueError, match='0.png'):
        ev.inputs(tmp_path)


@pytest.mark.parametrize('fault', ['dtype', 'shape', 'field', 'nan'])
def test_bad_npz(tmp_path, fault):
    fields = {k: np.ones((4, 4, 32, 32), np.float32) for k in ev.ARRAYS}
    if fault == 'dtype':
        fields['teacher'] = fields['teacher'].astype('f8')
    if fault == 'shape':
        fields['ema_8'] = fields['ema_8'][:1]
    if fault == 'field':
        del fields['initial_4']
    if fault == 'nan':
        fields['ema_4'][0, 0, 0, 0] = np.nan
    np.savez(tmp_path / 'samples_900.npz', **fields)
    with pytest.raises(ValueError, match='samples_900'):
        ev.samples(tmp_path, 900, 4)


@pytest.mark.parametrize('step', [500, 1500, 3000])
def test_vote_key_and_completeness(step):
    order = {case: 'AB' for case in ev.cases(step).values()}
    text = ''.join(f'{case} {votes} notes\n' for case, votes in zip(order, ['AB', 'BA', 'AT', 'TT'] * 2))
    result = ev.tally(step, 2, order, text)
    assert result['all'] == dict(pixel=6, paper=4, tie=6)
    for invalid in (text + text, text.partition('\n')[2], text.replace('TT', 'TX'), text.replace('TT', 'T')):
        with pytest.raises(ValueError):
            ev.tally(step, 2, order, invalid)
    order[next(iter(order))] = 'AA'
    with pytest.raises(ValueError, match='unbalanced'):
        ev.tally(step, 2, order, text)
