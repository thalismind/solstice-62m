"""Offline checks for the recorded comparisons and the sampler with a CPU stand-in."""

import pytest
import torch
from PIL import Image

from research.fireflow import fireflow_locality as ff


class Model(torch.nn.Module):
    core_loops = 3

    def forward(self, x, t, pool, tokens, mask, w, sc=None):
        return torch.full_like(x, pool.item() / 8)


class Encoder:
    @staticmethod
    def encode(prompt):
        def cond(n):
            return torch.tensor([[[float(n)]]]), torch.tensor([[True]]), torch.tensor([[float(n)]])
        return cond({'old': 1, 'new': 2}[prompt]), cond(0)


@pytest.fixture
def setup():
    backend = ff.G.TorchBackend.__new__(ff.G.TorchBackend)
    backend.device, backend.model = torch.device('cpu'), Model()
    backend.guided, backend.steps, backend.engine = True, 20, None
    backend.self_cond = backend.cuda_graph = backend.compiled = False
    row = dict(source='old', target='new')
    image = Image.new('RGBA', (32, 32))
    image.putpixel((7, 4), (128, 128, 128, 255))
    return backend, Encoder(), row, image


def test_forward_inputs_and_budget(setup):
    backend, encoder, row, im = setup
    assert not hasattr(backend, 'core_loops')
    images, traces = ff.compare(*setup)
    assert set(traces) == set(images) == {'fireflow', 'heun', 'euler'}
    times = {'euler': [i/9 for i in range(9)], 'heun': [0,.2,.2,.4,.4,.6,.6,.8,.8],
             'fireflow': [0, *[i/16 for i in range(1, 16, 2)]]}
    for arm, trace in traces.items():
        t, guidance, role = zip(*trace)
        assert t == pytest.approx(times[arm] + [1 - v for v in times[arm]])
        assert guidance == (1.,)*9 + (4.,)*9
        assert role == ('source',)*9 + ('target',)*9
        # Two constant but distinct legs: the same source loses 1/8 in model space.
        assert images[arm].getpixel((7, 4)) == (112, 112, 112, 255)
    assert im.getpixel((7, 4)) == (128, 128, 128, 255)
    assert not backend.model._forward_pre_hooks


@pytest.mark.parametrize('bad', ['depth', 'guided', 'steps', 'identical', 'size'])
def test_reject_unmatched(setup, bad):
    backend, encoder, row, im = setup
    if bad == 'depth':
        backend.model.core_loops = 2
    elif bad == 'guided':
        backend.guided = False
    elif bad == 'steps':
        backend.steps = 10
    elif bad == 'identical':
        row['target'] = row['source']
    else:
        im = im.resize((64, 64))
    with pytest.raises(ValueError):
        ff.compare(backend, encoder, row, im)


@pytest.mark.parametrize('bad', ['time', 'role', 'guidance', 'nonfinite', 'initial', 'extra', 'short'])
def test_wrong_forward_is_fatal(setup, bad):
    backend = setup[0]
    call = backend.call

    def broken(x, t, condition, guidance, sc):
        if bad == 'time':
            t = .5
        if bad == 'role' and t == 1:
            condition = Encoder.encode('old')[0]
        if bad == 'guidance':
            guidance = 2.
        if bad == 'initial':
            x = x + 1
        if bad == 'short':
            return torch.zeros_like(x)
        if bad == 'extra':
            call(x, t, condition, guidance)
        velocity = call(x, t, condition, guidance)
        return velocity * float('nan') if bad == 'nonfinite' else velocity

    backend.call = broken
    with pytest.raises(RuntimeError):
        ff.compare(*setup)
    assert not backend.model._forward_pre_hooks


def test_fireflow_locality_replay():
    rows, _ = ff.replay()
    assert [r['id'] for r in rows] == ['00991', '00340', '00629', '00384']
    assert [r['group'] for r in rows] == ['part', 'recolour', 'recolour', 'part']
    for arm in ff.ARMS:
        assert ff.tally(rows, arm) == {'change': [4, 0, 0], 'outside': [1, 2, 1], 'joint': 1}
        assert [ff.tally([r], arm)['joint'] for r in rows] == [1, 0, 0, 0]
    assert ff.tally([rows[1]], 'fireflow')['outside'] == [0, 0, 1]
    assert ff.tally([rows[2]], 'fireflow')['outside'] == [0, 1, 0]


def test_fireflow_locality_swapped_letters():
    rows, atlas = ff.replay()
    marks = rows[0]['marks']
    marks['A'], marks['B'] = marks['B'], marks['A']
    with Image.open(ff.HERE / 'locality-blind.png') as blind, pytest.raises(ValueError, match='review panel'):
        ff.verify_row(rows[0], 0, atlas, blind)
