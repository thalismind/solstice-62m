"""Run both published schedules on a CPU test field, never loading weights."""
import csv
import json
import shutil
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare
import replay as R
from test_solver_roundtrip import Field, Encoder


def test_replay_inputs_are_fixed(tmp_path):
    with pytest.raises(SystemExit):
        R.main(['--output', str(tmp_path / 'out'), '--prompts-file', 'other.txt'])
    assert not (tmp_path / 'out').exists()


def test_development_replay(tmp_path, monkeypatch):
    backend = R.G.TorchBackend.__new__(R.G.TorchBackend)
    backend.device = torch.device('cpu')
    backend.engine = None
    backend.core_loops = 3
    backend.cuda_graph = backend.compiled = backend.guided = False
    backend.steps, backend.sampler, backend.self_cond = 30, 'heun', True
    backend.model = Field().eval().requires_grad_(False)
    monkeypatch.setattr(R.G, 'make_backend', lambda *args: backend)
    monkeypatch.setattr(R.G, 'TextEncoder', Encoder)

    # Only adapt the checkpoint and noise device in disposable copies. No scores as input.
    teacher = tmp_path / 'toy.safetensors'
    teacher.write_bytes(b'toy')
    data = shutil.copytree(R.DATA, tmp_path / 'inputs', ignore=shutil.ignore_patterns('*.csv'))
    monkeypatch.setattr(R, 'DATA', data)
    for budget in R.BUDGETS:
        root = data / str(budget)
        for name in ('grid', *R.BNS, *R.DSS):
            path = root / f'{name}.json'
            record = json.loads(path.read_bytes())
            record['checkpoint_sha256'] = record['reference_sha256'] = R.G.file_sha256(teacher)
            if name in R.DSS:
                record['noise_device'] = 'cpu'
            if name == 'bns_fitted':
                record['grid_sha256'] = R.G.file_sha256(root / 'grid.json')
            path.write_text(json.dumps(record))

    out = tmp_path / 'out'
    out.mkdir()
    R.run(out, teacher, backend.device)
    means, contrasts = compare.compare(out)
    assert len(means) == 4 and len(contrasts) == 4 * 66
    assert len(list((out / 'validation').rglob('*.png'))) == 2 * 15 * 128
    assert len(backend.model.calls) == 2 * 16 * (2 * 103 + 15 * (19 + 15))
    for budget, split in means:
        assert contrasts[budget, split, 'dss_times', 'fixed_dss_times']['pairs_equal'] == 128
        assert means[budget, split]['fixed_dss_coefficients'] == means[budget, split]['euler']
    for name, columns in [('mse.csv', 5), ('paired.csv', 4)]:
        with (out / name).open() as replay, (compare.DATA / name).open() as saved:
            rows, published = csv.reader(replay), csv.reader(saved)
            assert next(rows) == next(published)
            assert [r[:columns] for r in rows] == [r[:columns] for r in published]
