"""Synthetic art only. python -m pytest -q research/graph-vector-shading"""
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from graph_vector_shading import add_shading, shading_terms
from solstice_data import channel_weights


def ramp(h=8, w=10):
    x = torch.zeros(1, 4, h, w)
    x[:, 3] = -1
    x[:, 3, 2:6, 2:8] = 1
    x[:, :3, 2:6, 2:5] = -0.4
    x[:, :3, 2:6, 5:8] = 0.4
    return x


def test_velocity_parity_and_separate_gradients():
    x = torch.cat([ramp(), ramp().flip(-1)])
    t = torch.tensor([0.25, 0.5])
    dt = t.view(-1, 1, 1, 1)
    noise = torch.linspace(-1, 1, x.numel()).reshape_as(x)
    zt = x.lerp(noise, dt)
    v = ((zt - x.flip(-1)) / dt).requires_grad_()
    base = (channel_weights(x) * (v - (noise - x)) ** 2).mean()
    args = (base, zt, v, t, x.requires_grad_())
    assert add_shading(*args) is base
    assert add_shading(*args, graph_weight=0., vector_weight=0.) is base
    g = add_shading(*args, graph_weight=1.)
    s = add_shading(*args, vector_weight=1.)
    both = add_shading(*args, graph_weight=2., vector_weight=3.)
    torch.testing.assert_close(both, base + 2 * (g - base) + 3 * (s - base))
    for term in (g, s, both):
        grad, target_grad = torch.autograd.grad(term - base, (v, x), retain_graph=True, allow_unused=True)
        assert target_grad is None
        assert torch.isfinite(grad).all() and (grad.abs().flatten(1).sum(1) > 0).all()
        assert (grad * (v - (noise - x))).sum() > 0  # descent corrects the reversal


def test_identity_reversal_and_same_global_contacts():
    x = ramp()
    assert shading_terms(x, x) == (0, 0)
    # Mirror keeps the palette, every unordered contact count and the silhouette.
    reverse = shading_terms(x.flip(-1), x)
    flat = shading_terms((x + x.flip(-1)) / 2, x)
    for r, f in zip(reverse, flat):
        assert r > f > 0


def test_adjacent_materials_are_not_a_ramp():
    x = ramp()
    x[:, :3, 2:6, 2:5] = torch.tensor([0.6, -0.6, -0.6])[:, None, None]
    x[:, :3, 2:6, 5:8] = torch.tensor([-0.6, -0.6, 0.8])[:, None, None]
    # Recolouring one flat material must not turn their seam into a shade target.
    y = x.clone()
    y[:, :3, 2:6, 2:5] *= 0.75
    assert shading_terms(y, x) == (0, 0)
    x[:, :3, 2:6, 2:4] *= 0.8  # a genuine shade inside the red material
    y = x.clone()
    y[:, :3, 2:6, 2:5] = y[:, :3, 2:6, 2:5].flip(-1)
    y.requires_grad_()
    for loss in shading_terms(y, x):
        assert loss > 0
        grad, = torch.autograd.grad(loss, y, retain_graph=True)
        assert grad[:, :3, :, 2:5].abs().sum() > 0
        assert not grad[:, :3, :, 5:].any()


def test_ink_and_alpha_are_not_dark_shades():
    x = ramp()
    x[:, :3, 2:6, 4:6] = -1  # pure black ink
    y = x.clone()
    y[:, :3, 2:6, 4:6] = -0.7
    y.requires_grad_()
    g, s = shading_terms(y, x)
    assert g == 0 and s > 0
    s.backward()
    assert torch.isfinite(y.grad).all()
    y = x.clone()
    y[:, 3] = y[:, 3].roll(1, -1)
    y.requires_grad_()
    g, s = shading_terms(y, x)
    assert g == 0 and s > 0
    s.backward()
    assert not y.grad[:, :3].any() and y.grad[:, 3].abs().sum() > 0
    assert torch.isfinite(y.grad).all()  # black at the cube-root singularity


def test_hidden_rgb_ignored_and_alpha_jump_continuous():
    x = ramp()
    x[:, 3, 2:6, 2] = 0.5
    y = x.clone()
    y[:, :3, :2, :] = -1
    x[:, :3, :2, :] = 1
    assert shading_terms(y, x) == (0, 0)
    y[:, 3, 2:6, 2] = 0.25
    y.requires_grad_()
    g, s = shading_terms(y, x)
    assert g == 0 and s > 0
    s.backward()
    assert not y.grad[:, :3, :2].any()


@pytest.mark.parametrize('size', [16, 32, 64])
def test_one_pixel_glint_has_same_vote_as_long_ramp(size):
    x = ramp(size, size)
    x[:, 3, 9, 2:4] = 1
    x[:, :3, 9, 2] = -0.4
    x[:, :3, 9, 3] = 0.4
    y = x.clone()
    y[:, :3, 9, 3] = -0.4
    g, s = shading_terms(y, x)
    assert g > 0 and s > 0
    # Repeated swatches, disconnected components, different contact lengths.
    ref = ramp()
    flat = ref.clone()
    flat[:, :3, 2:6, 5:8] = -0.4
    torch.testing.assert_close(g * 2, shading_terms(flat, ref).graph)


def test_empty_single_and_remote_fleck_blind_spot():
    x = torch.full((1, 4, 1, 1), -1.)
    y = x.clone().requires_grad_()
    losses = shading_terms(y, x)
    assert losses == (0, 0)
    sum(losses).backward()
    assert not y.grad.any()
    g, s = shading_terms(x, -x)
    assert g == 0 and s > 0  # exposed canvas edges
    x = ramp()
    y = x.clone()
    y[:, :, 0, 0] = 1
    assert shading_terms(y, x) == (0, 0)  # absent from the target contours
    assert (channel_weights(x) * (x - y).square()).mean() > 0


def test_like_chroma_material_seam_is_a_false_ramp():
    # Two touching flat grey materials are indistinguishable from one ramp.
    x = ramp()
    y = x.clone()
    y[:, :3, 2:6, 2:5] = -0.2
    assert all(loss > 0 for loss in shading_terms(y, x))


def test_streamed_evaluation_and_matched_control(tmp_path):
    import base64
    import json
    from PIL import Image
    from evaluate_shading import evaluate

    x = ramp(16, 16)
    image = Image.fromarray(((x[0].permute(1, 2, 0) + 1) * 127.5).byte().numpy())
    path = tmp_path / 'synthetic.png'
    image.save(path)
    rows = [{'path': str(path), 'source': 'toy', 'native': 16},
            {'png_b64': base64.b64encode(path.read_bytes()).decode(), 'source': 'inline', 'native': 16},
            {'path': str(tmp_path / 'missing.png'), 'source': 'missing', 'native': 32}]
    direct, streamed, missing = evaluate(map(json.dumps, rows))
    assert streamed['observed'] == 16 and streamed['native'] == 16 and streamed['source'] == 'inline'
    assert 'error' in missing
    cases = direct['cases']
    assert cases == streamed['cases']
    assert all(score['grad_norm'] >= 0 for case in cases.values() for score in case.values())
    assert all(score['loss'] == 0 for score in cases['identity'].values())
    assert cases['hidden_rgb']['baseline']['loss'] > 0
    assert cases['hidden_rgb']['graph_only']['loss'] == cases['hidden_rgb']['vector_only']['loss'] == 0
    assert cases['fleck']['joint']['loss'] == cases['fleck']['baseline']['loss'] > 0
    assert cases['contour']['vector_only']['grad_norm'] > 0
    assert cases['swap']['baseline']['loss'] == pytest.approx(cases['matched_tint']['baseline']['loss'])
    for variant in ('graph', 'vector', 'joint'):
        assert cases['swap'][variant]['loss'] > cases['matched_tint'][variant]['loss']


def test_distillation_uses_final_interval_and_teacher_endpoint():
    # The teacher, not the source sprite used for velocity weights, has
    # reversed shading. The student's current endpoint matches the source.
    x = ramp()
    endpoint = x.flip(-1).requires_grad_()
    dt = 0.125
    zt = x * (1 - dt)
    teacher_velocity = (zt - endpoint.detach()) / dt
    v = ((zt - x) / dt).requires_grad_()
    base = (channel_weights(x) * (v - teacher_velocity).square()).mean()
    loss = add_shading(base, zt, v, dt, endpoint, graph_weight=1, vector_weight=1)
    torch.testing.assert_close(loss, base + sum(shading_terms(x, endpoint)))
    grad, = torch.autograd.grad(loss - base, v)
    assert torch.isfinite(grad).all() and (grad * (v - teacher_velocity)).sum() > 0


def test_vector_uses_intact_normal_run_not_only_first_step():
    # Every outermost pair is unchanged. A new band inside a flat material
    # creates no target graph transition, but changes the inward profiles.
    x = torch.ones(1, 4, 5, 5)
    y = x.clone()
    y[:, :3, 2, 2] = 0
    g, s = shading_terms(y, x)
    assert g == 0 and s > 0
