"""Offline checks: recorded scores and choices, toy sampler and six-pass audit."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import output_guided_noise_search as search
import draw_noise_search as draw


def test_saved_decisions_and_intervals():
    measured = json.loads((search.HERE / 'diagnostics.json').read_text())
    for row in measured['summary'].values():
        for key in ('rgba_diversity', 'mask_diversity'):
            row.pop(key, None)  # needs pixels, not derivable from hashes
    got = search.replay()
    assert got == measured
    delta = got['local_minus']['independent']['score']
    assert (delta['positive'], delta['negative']) == (22, 15)
    np.testing.assert_allclose(delta['family_bootstrap95'], [-.06856, .15023], atol=5e-6)


def test_frozen_sibling_pivots_and_ties():
    scores = [[x] for x in [2, 4, 1, 4, 5, 3, 7, 8]]
    for j in range(8):
        assert search.parents('independent', [1], scores[:j]) is None
        assert search.parents('local', [1], scores[:j]) == (None if j < 4 else [1] if j < 6 else [4])
        assert search.parents('random_pivot', [1], scores[:j]) == search.parents('random_pivot', [1], scores[::-1][:j])


class Toy:
    device = torch.device('cpu')
    guided, self_cond = True, False

    def call(self, x, t, c, w, sc=None):
        return .5*x+t


def test_prior_injection_matches_generator():
    cond = (torch.ones(2, 1),)
    z = draw.innovations(Toy.device, [65536, 131072], 1)
    gold = draw.G.sample(Toy(), cond, cond, 20, 4., 0, batch=2, seeds=[65537, 131073])
    assert torch.equal(gold, draw.render(Toy(), z, cond, cond))


def test_complete_local_arm():
    pytest.importorskip('scipy')

    class Sig:
        def score(self, images, indices):
            return [(.25, .2)] * 32

    costs = Counter()
    groups = ((torch.ones(32, 1),), (torch.zeros(1, 1),))
    student, teacher = [draw.Counted(Toy(), costs, key) for key in ('student', 'audit')]
    winners, records, images = draw.arm_run('local', 0, student, teacher, Sig(), groups)
    assert costs == search.COST
    assert images.shape == (8, 32, 32, 32, 4)
    assert winners == np.argmax([[row['score'] for row in batch] for batch in records], axis=0).tolist()
    assert records[4][0]['parent'] == records[5][0]['parent']
    assert records[0][0]['self_loss'] > 0
