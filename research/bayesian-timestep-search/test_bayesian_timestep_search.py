from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bayesian_timestep_search as b


@pytest.mark.parametrize('bad', [.1, .75, .5, float('nan'), True])
def test_checked(bad):
    grid = np.linspace(1, 0, 9).tolist()
    assert b.checked(grid) == tuple(grid)
    grid[5] = bad
    with pytest.raises(ValueError):
        b.checked(grid)


def test_ei_for_minimization():
    values = b.improvement(np.array([-10., 0., 10.]), 1.)
    np.testing.assert_allclose(values, [0., 1/np.sqrt(2*np.pi), 10.], atol=1e-18)
    assert b.kernel(0., 1.) == 1


def test_rejects_and_duplicates_consume_slots(monkeypatch):
    engine = b.torch.quasirandom.SobolEngine(7, scramble=True, seed=1)
    controls = b.draw(engine, 5)
    original = b.draw
    monkeypatch.setattr(b, 'POOL', 32)
    monkeypatch.setattr(b, 'draw', lambda eng, n: [controls[0], (1., 0.)]*7 if n == 14 else original(eng, n))
    seen = []
    best, events = b.search(controls, lambda key: seen.append(key) or 1.)
    assert best == controls[0] and len(events) == 33 and len(set(seen)) == len(seen) == 19
    assert [e['skipped'] for e in events[5:19]] == ['duplicate', 'invalid']*7
    assert all(e['source'] == 'ei' for e in events[19:])
    with pytest.raises(ValueError, match='nonfinite'):
        b.search(controls, lambda key: np.inf)
