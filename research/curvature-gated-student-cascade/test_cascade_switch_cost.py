"""Warm cascade timing contracts, with CPU students and the recorded blocks."""
import json

import pytest
import torch

import cascade_switch_cost as cost


class Toy:
    device = torch.device('cpu')
    guided, self_cond = True, False

    def __init__(self, steps):
        self.steps, self.starts = steps, []

    def call(self, x, t, cond, guidance, sc=None):
        assert guidance == 4 and sc is None and x.shape == (1, 4, 32, 32)
        if t == 1:
            self.starts.append((x.clone(), cond[0].item()))
        return .125*x + t*cond[0]/100


class Encoder:
    def encode_many(self, prompts):
        assert prompts == list(range(20))
        return (torch.arange(20),), None


@pytest.mark.parametrize('p', cost.ARMS)
def test_cohort_actual_b1_indexed_noise_and_scatter(p):
    models = {k: Toy(k) for k in cost.cascade.STEPS}
    bank = torch.arange(40).reshape(40, 1, 1, 1).expand(-1, 4, 32, 32).float()/50
    saved = bank.clone()
    rows = [dict(id=str(i), prompt=i//2) for i in range(40)]
    syncs = []
    images, chosen, record = cost.cohort(p, rows, models, Encoder(), bank, lambda: syncs.append(1))
    assert len(syncs) == 4 + int(p != 8)
    assert torch.equal(bank, saved) and sum(record['calls'].values()) == 320
    assert len(chosen) == cost.QUOTA[p] and chosen == sorted(set(chosen))
    for k, indices in [(p, list(range(40))), (20, chosen)]:
        assert len(models[k].starts) == len(indices)
        for i, (x, c) in zip(indices, models[k].starts):
            assert c == i//2 and torch.equal(x, saved[i:i+1])
    for i, im in enumerate(images):
        ref, _ = cost.cascade.draw(Toy(20 if i in chosen else p), (torch.tensor([i//2]),), saved[i:i+1])
        assert im.tobytes() == cost.cascade.G.to_image(ref).tobytes()
    assert sum(record['stages_ns'].values()) == record['total_ns']


def test_no_padding():
    with pytest.raises(ValueError, match='actual B1'):
        cost.Counted(Toy(4)).call(torch.zeros(2), 1., (torch.ones(2),), 4.)


@pytest.mark.parametrize('p', cost.ARMS)
def test_saved_routing_and_rgba(p):
    ids, scores, frames = cost.cascade.read_draws(cost.cascade.HERE)
    routes = cost.cascade.allocate(ids, scores, frames)
    selected = [i for i, name in enumerate(ids) if name in routes[p].get('restarted', [])]
    assert len(selected) == cost.QUOTA[p]
    images = [frames[20 if i in selected else p][i] for i in range(40)]
    cost.verify_replay(p, images, selected, ids, routes, frames)
    if selected:
        with pytest.raises(ValueError, match='routing'):
            cost.verify_replay(p, images, selected[::-1], ids, routes, frames)
    images[0] = images[0].copy()
    images[0][0, 0, 0] ^= 1
    with pytest.raises(ValueError, match='output changed'):
        cost.verify_replay(p, images, selected, ids, routes, frames)


def test_paired_deltas_exclude_warmup():
    cells = [json.loads(line) for line in cost.CELLS.read_text().splitlines()]
    results = cost.summary(cells)
    assert results[8]['median_ms_40'] == pytest.approx(8507.26644, abs=1e-3)
    for p, ms, pct, faster, packing in [(4, -.34894, -.163806, 4, .22147), (2, .249381, .116936, 2, .21902)]:
        r = results[p]
        assert len(r['paired_delta_ms_40']) == 6
        assert r['median_delta_ms_row'] == pytest.approx(ms, rel=1e-3)
        assert r['median_pct_vs_8'] == pytest.approx(pct, rel=1e-3)
        assert r['faster_blocks'] == faster
        assert r['median_decide_pack_ms'] == pytest.approx(packing, rel=1e-3)
    with pytest.raises(ValueError, match='incomplete'):
        cost.summary(cells[:-1])
    with pytest.raises(ValueError, match='reordered'):
        cost.summary(cells[::-1])
    with pytest.raises(ValueError, match='workload'):
        cost.summary([dict(cells[0], batch=2), *cells[1:]])
    with pytest.raises(ValueError, match='timing'):
        cost.summary([dict(cells[0], total_ns=1), *cells[1:]])
