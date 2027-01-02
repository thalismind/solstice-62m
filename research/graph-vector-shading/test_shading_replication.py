"""Full-field identities, boundary weights and two failures of exact replication."""

import csv
from pathlib import Path

import pytest
import torch

import shading_replication as probe


@pytest.fixture(scope='module')
def fields():
    return {(case, x.shape[-1]): probe.gradients(x, y)[1] for case, x, y in probe.fixtures()}


def test_target_and_edit_are_both_repeated():
    images = {(name, x.shape[-1]): (x, y) for name, x, y in probe.fixtures()}
    assert len(images) == 14
    for case in probe.PAIRED:
        for small, large in zip(images[case, 32], images[case, 64]):
            for i in range(2):
                for j in range(2):
                    assert torch.equal(large[..., i::2, j::2], small)
    for case in ('opposite', 'glint'):
        assert (case, 32) not in images
        x, y = images[case, 64]
        assert not torch.equal((x - y)[..., ::2, ::2], (x - y)[..., ::2, 1::2])


def test_replication_fields(fields):
    for case in probe.PAIRED:
        low, high = fields[case, 32], fields[case, 64]
        expected = low['P'].output.repeat_interleave(2, -2).repeat_interleave(2, -1) / 4
        assert torch.equal(high['P'].output, expected)
        for name, scale in [('P', 1), ('G', 1), ('S', 1), ('I', 1), ('Hx', 22/23), ('Hy', 14/15)]:
            torch.testing.assert_close(high[name].shared, scale * low[name].output, rtol=1e-5, atol=1e-11)
        for name in ('G', 'S', 'I'):
            assert high[name].output.norm().item() == pytest.approx(low[name].output.norm().item() / 2**0.5)
        for data in (low, high):
            g = {name: field.output for name, field in data.items()}
            torch.testing.assert_close(g['H'], g['Hx'] + g['Hy'], rtol=1e-5, atol=1e-11)
            torch.testing.assert_close(g['V'], g['S'] + g['I'] + g['H'], rtol=1e-5, atol=1e-11)
    assert not torch.equal(fields['mixed', 64]['H'].shared, fields['mixed', 32]['H'].output)


def test_boundary_weights(fields):
    for case, b, o in [('contact', 1, 0), ('fill', 1, 0), ('edge', 5/6, 1/2), ('corner', 11/12, 3/4), ('alpha', 3/4, 0)]:
        for term, scale in [('B', b), ('O', o)]:
            fine, coarse = fields[case, 64][term].shared, fields[case, 32][term].output
            assert torch.equal(fine, scale * coarse)
            assert int(fine.count_nonzero()) == int(scale != 0)
    assert fields['corner', 64]['J'].output.count_nonzero() == 0


def test_opposing_children(fields):
    data = fields['opposite', 64]
    for term in ('P', 'B', 'O', 'B+O'):
        g = data[term].output
        assert data[term].loss > 0 and g.count_nonzero() == 2
        assert g[0, 2, 20, 26] == -g[0, 2, 20, 27] < 0
        assert data[term].shared.count_nonzero() == 0
    for term in ('G', 'V'):
        assert data[term].output.count_nonzero() == 0


def test_glint_contacts(fields):
    graph = fields['glint', 64]['G']
    g = graph.output[0, :, 28, 30]
    assert g.count_nonzero() == 3
    # Four equal contacts; the right and lower neighbours share the glint's parent.
    expected = torch.zeros_like(graph.shared)
    expected[0, :, 14, 15] = g / 2
    expected[0, :, 13, 15] = expected[0, :, 14, 14] = -g / 4
    torch.testing.assert_close(graph.shared, expected, rtol=1e-5, atol=1e-10)


def test_replication_tables():
    for table, rows in probe.results().items():
        with Path(__file__).with_name(f'replication-{table}.csv').open(newline='') as stream:
            saved = list(csv.DictReader(stream))
        assert len(rows) == len(saved) == {'geometry': 14, 'measurements': 210, 'pairs': 90}[table]
        for actual, recorded in zip(rows, saved):
            assert actual.keys() == recorded.keys()
            for key, value in actual.items():
                if isinstance(value, float):
                    # Float32 reduction order varies; sum_error measures the rounding itself.
                    if key == 'sum_vs_autograd_l2':
                        assert 0 <= value < 1e-7 and 0 <= float(recorded[key]) < 1e-7
                    else:
                        assert value == pytest.approx(float(recorded[key]), rel=1e-3, abs=1e-10)
                else:
                    assert recorded[key] == ('' if value is None else str(value))
