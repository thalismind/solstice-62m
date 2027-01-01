from pathlib import Path
import runpy

import numpy as np
import pytest
import torch
from ays import forward, mass, interval_table, fit


def test_forward_and_pure_noise_limit():
    x = torch.tensor(2.0)
    eps = torch.tensor(3.0)
    assert forward(x, 0.0, 0.5, eps) == 2.5
    assert forward(x, 0.5, 1.0, eps) == eps
    assert forward(x, 0.25, 0.5, eps).item() == pytest.approx(4 / 3 + 3 * np.sqrt(0.25 - 1 / 36))


def test_weight_terminal_and_interval_cost():
    with pytest.raises(ValueError):
        mass(0.0, 0.1)
    assert mass(0.25, 0.75) == pytest.approx(mass(0.25, 0.5) + mass(0.5, 0.75))
    assert mass(0.5, 0.500001) / 1e-6 == pytest.approx(1.0, rel=0.00001)
    cost = interval_table([0.25, 0.5, 1.0], np.arange(5)[:, None])
    assert cost[0, 2] == pytest.approx(9 * mass(0.25, 0.5) + mass(0.5, 1.0))


def test_fit_preserves_calls_and_ties():
    knots = [i / 64 for i in range(3, 65)]
    zero = np.zeros((62, 62))
    grid, trace = fit(knots, zero)
    assert grid == [1 - i / 8 for i in range(7)] + [3 / 64, 0.0]
    grid, trace = fit(knots, np.subtract.outer(knots, knots) ** 2)
    assert len(trace) == 12 and sum(t > 0.75001 for t in grid) == 2
    assert all(a > b for a, b in zip(grid, grid[1:])) and grid[-2:] == [3 / 64, 0.0]


def test_recorded_search_and_paired_replay():
    # Other projects also ship replay.py. Load this one without changing the module search path.
    replay = runpy.run_path(str(Path(__file__).with_name("replay.py")))
    grid, totals = replay["replay_search"]()
    assert grid[-2] == 3 / 64
    assert totals == pytest.approx({"fitted": 0.55041297549, "ays": 0.13845062206})
    scores = replay["paired_scores"]()
    expected = {
        "uniform": (0.076844, 0.052214, 23.625, 14.45149),
        "shifted": (0.077862, 0.050636, 22.6875, 14.25306),
        "fitted": (0.072178, 0.048022, 21.625, 14.61299),
        "ays": (0.101898, 0.074822, 36.75, 17.24128),
    }
    for method, (fit_mse, mse, xor, mae) in expected.items():
        assert scores["fit"][method][:, 0].mean() == pytest.approx(fit_mse, abs=5e-7)
        values = scores["replay"][method]
        assert values.mean(axis=0) == pytest.approx([mse, xor, mae], abs=5e-6)
        if method != "ays":
            assert (scores["replay"]["ays"][:, 0] < values[:, 0]).sum() == 3
