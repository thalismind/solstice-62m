"""Full-field checks for fixed art, including the transparent side of an edge."""

import csv
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import shading_padding as padding


@pytest.mark.parametrize('left', [1, 0], ids=['halo', 'frame'])
def test_shading_padding_support(left):
    target, edit = padding.tile(left)
    padded = padding.transparent_pad(target)
    changed = padding.transparent_pad(edit)
    for small, large in [(target, padded), (edit, changed)]:
        assert torch.equal(large[..., 16:48, 16:48], small)
        assert (large[:, 3] != -1).sum() == 16
    b, j = padding.gradients(target, edit)
    bp, jp = padding.gradients(padded, changed)
    assert torch.count_nonzero(j[:, :3]) > 0
    assert torch.equal(4 * bp, F.pad(b, (16,) * 4))

    # The left neighbour of the edit has a velocity derivative of -1/128 in J.
    # Only in the frame case is it missing from the original field.
    assert jp[0, 3, 31, 15 + left] == -1 / 128
    expected = F.pad(j, (16,) * 4)
    if left == 0:
        expected[0, 3, 31, 15] = -1 / 128
    torch.testing.assert_close(jp, expected, rtol=1e-5, atol=1e-8)
    assert torch.equal(jp != 0, expected != 0)


def test_shading_padding_replay():
    with Path(__file__).with_name('padding-support.csv').open() as table:
        saved = list(csv.DictReader(table))
    rows = list(padding.measurements())
    halo, frame = rows
    assert halo['fixed_64'] == pytest.approx(4 * halo['ratio_32'])
    assert halo['weighted_norm_64'] == pytest.approx(halo['norm_32'] / 4)
    assert halo['relative_error'] < 1e-5
    assert frame['weighted_64'] > frame['ratio_32']
    assert frame['relative_error'] == pytest.approx((1 / 128) / frame['norm_32'])
    for row, record in zip(rows, saved, strict=True):
        assert row.keys() == record.keys()
        for key, value in row.items():
            if isinstance(value, float):
                assert value == pytest.approx(float(record[key]), rel=1e-3, abs=1e-6)
            else:
                assert str(value) == record[key]
