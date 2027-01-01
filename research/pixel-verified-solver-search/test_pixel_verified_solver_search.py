"""Offline checks of the two search paths, normalization and decoded structure."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pixel_verified_solver_search as search


def test_saved_search_paths():
    controls, selected, scores, rows = search.replay()
    assert len(controls) == 5 and len(rows) == 5 + 28 + 28
    assert len(search.SPLIT['rows']) == 32 and len(search.SPLIT['seeds']) == 2
    assert selected['mse'] == list(rows)[5 + 27]
    assert selected['pixel'] == list(rows)[5 + 53]
    for grid, mse, pixel in [(controls[0], .114055, -.073539), (selected['mse'], .107305, .095155),
                             (selected['pixel'], .111033, -.150616)]:
        np.testing.assert_allclose([scores[grid]['mse'], scores[grid]['pixel']], [mse, pixel], atol=5e-7)


def test_first_minimum_and_shared_measurements():
    seen = set()

    def measure(grid):
        assert tuple(grid) not in seen
        seen.add(tuple(grid))
        return [[1., -1., -.5], [1., 1., .5]]

    controls, selected, scores, _ = search.fit(measure)
    assert len(seen) == 33
    assert selected['mse'] == selected['pixel'] == controls[0]
    assert scores[controls[0]]['pixel'] == 0


def test_structure():
    pytest.importorskip('scipy')
    image = np.zeros((32, 32, 4), dtype=np.uint8)
    assert search.structure(image) == 10
    image[1:4, 1:4, 3] = 255
    assert search.structure(image) == -2
    image[10, 10, 3] = 255
    assert search.structure(image) == pytest.approx(-2 + 1 + .15 + .3)
