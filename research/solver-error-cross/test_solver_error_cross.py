"""Independent scalar rounding and coordinate checks for the synthetic diagnostic."""
import io
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import solver_error_cross as euler  # noqa: E402
import solver_error_layout as layout  # noqa: E402


def rounded(value, bits):
    # Quantize by integer spacing, including subnormals. Only for this finite example.
    exponent = max(math.frexp(value)[1] - bits, -24 if bits == 11 else -149)
    units = round(math.ldexp(abs(value), -exponent))
    return math.copysign(math.ldexp(units, exponent), value)


def scalar(x, v, dt, bits):
    product = rounded(rounded(v, bits) * rounded(dt, bits), bits)
    return rounded(rounded(x, bits) + product, bits)


def code(value):
    shifted = rounded(min(1., max(-1., value)) + 1., 24)
    return round(rounded(shifted * 127.5, 24))


@pytest.fixture(scope='module')
def report():
    return euler.cross(euler.example())


def test_cells_and_pair_supports(report):
    raw, alpha, rgb = {}, {}, {}
    with np.load(io.BytesIO(euler.example()), allow_pickle=False) as data:
        for name, arm in [('B', 'base'), ('H', 'half')]:
            t, x, v = (data[arm + '_' + s] for s in 'txv')
            dt = float(t[-1]) - float(t[-2])
            for last, bits in [('H', 11), ('B', 24)]:
                k = name + last
                z = [scalar(float(a), float(b), dt, bits) for a, b in zip(x[-2].flat, v[-1].flat)]
                cell = report['cells'][k]
                assert np.array(z, '<f4').tobytes() == np.array(cell['raw_rgba'], '<f4').tobytes()
                raw[k] = np.array(z).reshape(4, 32, 32)
                alpha[k] = (raw[k][3] > 0).astype(int)
                assert alpha[k].astype(bool).tolist() == cell['visible']
                rgb[k] = np.array([code(a) for a in z[:3072]]).reshape(3, 32, 32)
    common = sum(alpha.values()) == 4
    assert np.argwhere(common).tolist() == report['common_yx'] == [[10, x] for x in range(5, 9)]
    assert set(report['contrasts']) == {'HB-BB', 'BH-BB', 'HH-BH', 'HH-HB', 'HH-BB'}
    for key, result in report['contrasts'].items():
        a, b = key.split('-')
        delta = raw[a] - raw[b]
        assert delta.tolist() == result['raw_rgba']
        assert (alpha[a] - alpha[b]).tolist() == result['alpha']
        assert (rgb[a] - rgb[b])[:, common].T.tolist() == result['rgb_common']
        both = (alpha[a] + alpha[b]) == 2
        diff = abs(rgb[a] - rgb[b])[:, both]
        assert result['pair'] == dict(common_visible=int(both.sum()), rgb_abs_sum=int(diff.sum()),
                                     rgb_changed_sites=int(diff.any(0).sum()), rgb_max=int(diff.max()),
                                     rgb_changed_channels=int((diff != 0).sum()), max_abs=float(abs(delta).max()),
                                     alpha_lost=int((alpha[b] > alpha[a]).sum()),
                                     alpha_gained=int((alpha[b] < alpha[a]).sum()),
                                     rmse=pytest.approx(math.hypot(*delta.flat) / 64))
    for key, values in [('raw_rgba', raw), ('alpha', alpha), ('rgb_common', rgb)]:
        # Compute via the other axis: change in history effect, not change in last-step effect.
        effect = (values['HH'] - values['BH']) - (values['HB'] - values['BB'])
        if key == 'rgb_common':
            effect = effect[:, common].T
        assert effect.tolist() == report['interaction'][key]


def test_interaction_and_disagreement_sites(report):
    vis = np.array(report['interaction']['alpha'])
    assert np.argwhere(vis).tolist() == [[8, 6], [8, 7]]
    assert vis[8, 6:8].tolist() == [1, -1]
    assert report['interaction']['rgb_common'] == [[0]*3, [0]*3, [-1, 0, 0], [0]*3]
    assert report['reset_vs_rollout'] == {
        'alpha': dict(support=1024, new=[[8, 4], [8, 7], [8, 8]], shared=[[8, 5]], recovered=[[8, 6]]),
        'rgb': dict(support=4, new=[[10, 5]], shared=[[10, 6]], recovered=[[10, 7]])}
    assert [report['cells'][k]['raw_rgba'][3][8][4] * 4096 for k in ('BB', 'BH', 'HB', 'HH')] == [6, 8, 0, 0]
    assert report['contrasts']['HH-BB']['pair']['rgb_changed_sites'] == 3
    assert report['contrasts']['HH-BB']['pair']['common_visible'] == 5
    assert report['cells']['HH']['features']['line'] == dict(opportunities=0, lost=None)


def test_unpaired_and_inconsistent_inputs():
    with np.load(io.BytesIO(euler.example()), allow_pickle=False) as case:
        data = dict(case)
    for key, index, value, error in [('base_pins', 0, b'1'*64, 'pairing'),
                                     ('half_x', (13, 2, 6, 8), 2., 'inconsistent'),
                                     ('repeat_v', (1, 1, 1, 1), -0., 'repeat drift'),
                                     ('half_v', (0, 2, 1, 1), -0., 'identical inputs')]:
        modified = data[key].copy()
        modified[index] = value
        buf = io.BytesIO()
        np.savez(buf, **{**data, key: modified})
        with pytest.raises(ValueError, match=error):
            euler.cross(buf.getvalue())


def test_layout_gate_and_observation_bytes():
    states, pool, mask = layout.observations()
    observed = layout.logical(pool)
    for name, view in layout.transports(states):
        if name == 'C':
            layout.check(view, pool, mask, replay=False)
        else:
            with pytest.raises(ValueError, match='source layout'):
                layout.check(view, pool, mask, replay=False)
        layout.check(view, pool, mask, replay=True)
        native = view.sum(1) / mask.sum(1, keepdim=True).clamp_min(1).float()
        if layout.logical(native) != observed:
            with pytest.raises(ValueError, match='pool mismatch'):
                layout.check(view, native, mask, replay=True)
        for site in [(0, 29), (1, 29)]:
            bad = pool.clone()
            bad[site] = (-bad[site] if site[0] else torch.nextafter(bad[site], bad.new_tensor(1.)))
            with pytest.raises(ValueError, match='pool mismatch'):
                layout.check(view, bad, mask, replay=True)
        assert layout.logical(view) == layout.logical(states) and layout.logical(pool) == observed


def test_no_opaque_pixels_still_have_raw_differences():
    import hashlib

    with np.load(io.BytesIO(euler.example()), allow_pickle=False) as case:
        data = dict(case)
    data['marks'][:] = False
    for key in data:
        if key.endswith(('_x', '_v')):
            data[key][:, 3] = 0.
    for key in data:
        if key.endswith('_pins'):
            data[key][4] = hashlib.sha256(data['base_x'][0].tobytes()).hexdigest().encode()
    buf = io.BytesIO()
    np.savez(buf, **data)
    result = euler.cross(buf.getvalue())
    assert result['common_yx'] == result['interaction']['rgb_common'] == []
    assert result['reset_vs_rollout']['rgb'] == dict(support=0, new=[], recovered=[], shared=[])
    assert result['contrasts']['HH-BB']['pair']['rmse'] > 0
