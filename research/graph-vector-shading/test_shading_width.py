"""Check source-unit identities and the independent fine-grid counterexamples."""

import csv
from pathlib import Path

import pytest
import torch

import shading_width as w
from graph_vector_shading import shading_terms


@pytest.fixture(scope='module')
def results():
    return {(case, s, term): (loss, r, g, h) for case, s, term, loss, r, g, h in w.fields()}


def test_masks_and_ray_counts():
    panels = list(w.cases())[:3]
    _, _, base, residual = panels[0]
    weights = w.channel_weights(base)
    fg = base[:, 3:4] > 0
    p = torch.nn.functional.pad(fg, (1,) * 4)
    outline = fg & ~(p[..., 2:, 1:-1] & p[..., :-2, 1:-1] & p[..., 1:-1, 2:] & p[..., 1:-1, :-2])
    for _, s, x, r in panels:
        bw, ow, diamond = w.masks(x, s)
        for image, original in [(x, base), (r, residual), (bw, weights), (ow, outline)]:
            assert torch.equal(image, original.repeat_interleave(s, -2).repeat_interleave(s, -1))
        assert int((diamond != ow).sum()) == {1: 0, 2: 5, 3: 15}[s]
        lab, alpha = w._features(x[0])
        rays = w._stencil(lab.numpy(), alpha.numpy(), x.shape[-1] + 2, 0.2, 0.065)[1]
        assert sorted(len(patch) for patch in rays) == {1: [2, 38], 2: [8, 24, 84], 3: [12, 36, 126]}[s]
        assert sum(len(ray) >= s for patch in rays for ray in patch) == 40 * s


def test_shared_fields(results):
    for (case, s, term), (loss, _, g, h) in results.items():
        if case != 'panel':
            continue
        original, _, ref, _ = results['panel', 1, term[0]]
        error = (h - ref).norm() / ref.norm()
        if s > 1 and term in ('B', 'O', 'H', 'T', 'Od', 'Hlocal'):
            assert error > 0.08
        else:
            assert loss == pytest.approx(original, rel=1e-5)
            assert error < 1e-5
        if term in ('Bw', 'Ow', 'Hphases'):
            torch.testing.assert_close(g, w.repeat(ref, s) / s**2, atol=1e-9, rtol=1e-5)


def test_original_sum(results):
    for case, s, x, r in w.cases():
        r.requires_grad_()
        graph, vector = shading_terms(x - r, x)
        (grad,) = torch.autograd.grad((graph + vector) / 2, r)
        pixel = sum(results[case, s, t][2] for t in ('B', 'O'))
        torch.testing.assert_close(results[case, s, 'T'][2], pixel + grad, atol=1e-8, rtol=1e-5)


def test_short_votes_and_partial_phases():
    # One 3-cell run and one short in patch A, one short in B. At pitch 2 only
    # phase zero can compare two points. The two shorts keep weights 1/4 and 1/2.
    e = torch.tensor([0.0, 2.0, 3.0, 0.0, 4.0, 0.0, 5.0])
    terms = w.profiles(e, [[[(0, 1), (0, 2)], [(3, 4)]], [[(5, 6)]]], 2)
    assert terms['first'] == terms['phases'] == 9
    assert terms['full'] == 13 + 16 / 4 + 25 / 2
    assert terms['local'] == (13 + 16) / 4 + 25 / 2


def test_independent_responses(results):
    for case in ('dot4', 'dot5', 'stripe', 'pair', 'opposite', 'cut'):

        def field(term):
            return results[case, 2, term][2]

        for t, missing in [('Hfirst', ('dot5', 'stripe', 'pair')), ('Hphases', ('stripe', 'pair'))]:
            assert (field(t).count_nonzero().item() == 0) == (case in missing)
        r = results[case, 2, 'T'][1]
        for term in ('H', 'T'):
            baseline = (r * field(term)).sum()
            assert baseline > 0
            assert (r * field(term + 'full')).sum() >= baseline * (1 - 1e-5)
    for term in ('Bw', 'Ow'):
        _, _, g, h = results['opposite', 2, term]
        assert g.count_nonzero() == 2 and h.count_nonzero() == 0
    assert results['cut', 2, 'O'][2].count_nonzero() == 0
    assert results['cut', 2, 'Ow'][2].nonzero().tolist() == [[0, 2, 10, 2]]


def test_saved_table(results):
    with Path(__file__).with_name('width.csv').open() as f:
        saved = list(csv.DictReader(f))
    assert len(saved) == len(results) == 126
    for expected, actual in zip(saved, w.rows((*key, *value) for key, value in results.items())):
        assert expected.keys() == actual.keys()
        for key, value in actual.items():
            if isinstance(value, float):
                # A field error near zero is only float32 rounding and differs between machines.
                tiny = 1e-6 if key == 'field_error' else 1e-8
                assert float(expected[key]) == pytest.approx(value, rel=1e-3, abs=tiny)
            else:
                assert expected[key] == ('' if value is None else str(value))
