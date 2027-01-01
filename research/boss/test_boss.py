from pathlib import Path

import pytest
import torch
from boss_pilot import read, replay

ROOT = Path(__file__).parent


def test_nonuniform_native_euler():
    class Field:
        guided, self_cond = True, False

        def call(self, x, t, c, w, sc):
            assert sc is None and w == 4.0 and t > 0
            calls.append(t)
            return x + t

    calls = []
    grid = read(ROOT / "grid.json")["grid"]
    x = torch.ones(8, 4, 32, 32)
    y = replay(Field(), x, None, None, grid)
    for a, b in zip(grid, grid[1:]):
        x = x + (b - a) * (x + a)
    assert torch.equal(y, x) and calls == grid[:-1]
    with pytest.raises(ValueError):
        replay(Field(), x, None, None, grid[:-1] + [0.025])


def test_published_grid_and_scores():
    # Use the page script, not an unrelated research folder's analyze module.
    import runpy

    _, scores = runpy.run_path(str(ROOT / "analyze.py"))["verify"]()
    grid = read(ROOT / "grid.json")
    assert grid["times"] == torch.linspace(1, 0, 41).tolist()
    assert grid["grid_sha256"] == "dde856cc1508c50532208ae8a681cc235a6d9a6fb1e73ba90c5421261184e396"
    uniform, boss = scores
    assert uniform.mean((0, 1)) == pytest.approx([0.03532821, 19.0625, 10.87715926])
    assert boss.mean((0, 1)) == pytest.approx([0.03069337, 16.328125, 9.74813625])
    assert (boss[:, :, 0] < uniform[:, :, 0]).sum() == 50
    assert (boss[:, :, 0].mean(1) < uniform[:, :, 0].mean(1)).all()
