"""CPU checks for the lag, pooling, weighted null and the complete recorded table."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import causal_alpha_cache_diagnostics as trace
import generate as G


def test_lag_and_no_cross_row_leak():
    before = torch.zeros(2, 32, 32)
    before[0, 0, 0] = 1
    after = before.clone()
    after[:, 1, 1] = 1  # covered only in row zero; zero alpha is background
    after[0, 3, 3] = 1  # extra hit only when pooled to 8x8
    result = trace.counts(before, after)
    assert result['changed'].tolist() == [2, 1]
    assert result['tokens32'].tolist() == [4, 0]
    assert result['tokens16'].tolist() == [1, 0]
    assert result['hits16'].tolist() == [1, 0]
    assert result['hits8'].tolist() == [2, 0]
    assert not trace.boundary(torch.ones_like(before), 32).any()  # no imaginary off-canvas edge


def test_matched_uniform_and_zero_rows():
    zero = dict(changed=0, tokens16=192, hits16=0)
    change = dict(changed=8, tokens16=64, hits16=5)
    result = trace.summarize([zero, change], 16)
    assert result['protected_fraction'] == .5
    assert result['uniform_recall'] == .25
    assert result['recall'] == 5 / 8
    assert trace.summarize([zero], 16)['recall'] is None


def test_unchanged_sampling():
    class Toy:
        guided, self_cond = True, False
        device = torch.device('cpu')

        def call(self, x, t, c, g, sc):
            return .1*x+t

    m = trace.Recorder(Toy())
    c = (torch.zeros(1),)
    x = G.sample(m, c, c, 40, 4., 42, batch=2, seeds=[42]*2)
    assert m.rows == 80 and len(m.endpoints) == 40
    assert torch.equal(m.endpoints[-1], x)
    assert torch.equal(x, G.sample(Toy(), c, c, 40, 4., 42, batch=2, seeds=[42]*2))
    assert torch.equal(m.initial[0], m.initial[1])
    assert torch.equal(m.endpoints[0], m.initial - (.1*m.initial + 1))


def test_all_transitions():
    report = trace.replay()
    assert report == json.loads((trace.HERE / 'summary.json').read_text())
    main = report['16']['all']
    assert (main['n'], main['zero'], main['changed'], main['covered']) == (2496, 1489, 6759, 6638)
    assert report['8']['all']['covered'] - main['covered'] == 46
