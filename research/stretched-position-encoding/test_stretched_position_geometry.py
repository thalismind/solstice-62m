"""Check the sampler's coordinates and rotary tables on CPU, without a model or weights."""

import numpy as np
import pytest

from canvas import Rotary2D, positions, rotary


@pytest.mark.parametrize("side,step,start", [(32, 1, 0), (48, 2 / 3, -1 / 6), (64, 1 / 2, -1 / 4)])
def test_stretched_centres_invert_enlargement(side, step, start):
    fine = None
    for stride in (1, 2, 4):
        n, s = side // stride, 32 // stride
        j = np.arange(n)
        p = positions(n, s, "stretched")
        np.testing.assert_array_equal(positions(n, s, "extended"), j)
        np.testing.assert_allclose(p, start + step * j, rtol=0, atol=1e-13)
        np.testing.assert_allclose((p + 0.5) * n / s - 0.5, j, rtol=0, atol=1e-13)
        np.testing.assert_allclose([p[0] - step / 2, p[-1] + step / 2], [-0.5, s - 0.5], rtol=0, atol=1e-13)
        if fine is not None:
            np.testing.assert_allclose(fine.reshape(-1, 2).mean(axis=1), 2 * p + 0.5, rtol=0, atol=1e-13)
        fine = p


@pytest.mark.parametrize("side", [32, 48, 64])
@pytest.mark.parametrize("stride,pairs", [(1, 8), (2, 16), (4, 16)], ids=["pixel", "outer", "core"])
def test_stretched_rotary_origin_cancels_but_spacing_remains(side, stride, pairs):
    n, s = side // stride, 32 // stride
    native = Rotary2D(s, s, 4 * pairs)
    omega = 10_000.0 ** (-np.arange(pairs) / pairs)
    rows, cols = np.indices((n, n)).reshape(2, -1)
    for how, step in (("extended", 1), ("stretched", s / n)):
        table = rotary(native, n, how)
        for axis, index in (("row", rows), ("col", cols)):
            cos = getattr(table, f"cos_{axis}").numpy()
            sin = getattr(table, f"sin_{axis}").numpy()
            phase = cos.astype(np.float64) + 1j * sin.astype(np.float64)
            centre = step * index + (step - 1) / 2
            np.testing.assert_allclose(phase, np.exp(1j * np.outer(centre, omega)), rtol=0, atol=1e-7)
            # Compare every site with the top left: conjugation subtracts its angle.
            relative = np.conj(phase[0]) * phase
            np.testing.assert_allclose(relative, np.exp(1j * np.outer(step * index, omega)), rtol=0, atol=2e-7)
