"""Scalar checks and fresh CPU gradients on a small, different two-colour field."""

import torch
import torch.nn.functional as F

import nearest_palette_reversal as replay


# Solstice c11c043: keep the three loss helpers here so the test needs no trainer,
# evolving checkout, model, or hub. The spatial dimensions are arbitrary here.
# From distill.py
def outline_px(fg):
    """[B, 1, H, W] 0/1 opaque mask -> the opaque pixels with a transparent or off-canvas 4-neighbour."""
    p = F.pad(fg, (1, 1, 1, 1))
    inner = p[:, :, :-2, 1:-1] * p[:, :, 2:, 1:-1] * p[:, :, 1:-1, :-2] * p[:, :, 1:-1, 2:]
    return fg * (1 - inner)


def palette_loss(x_s, x_t, sel):
    """Off-palette distance per sample, [B]: over the teacher target's opaque pixels p, the sum of
    min_k |rgb_s(p) - rgb_t(k)|^2 with k over the same sprite's opaque target pixels (its palette, no clustering).
    x_s (student, with gradient) and x_t (teacher) are x0 estimates [B, 4, 32, 32]; samples outside `sel` give 0.
    k = p is always a candidate, so this is <= the pixel's own squared error and 0 at the target."""
    out = x_s.new_zeros(len(x_s))
    if not sel.any():
        return out
    s = x_s[sel, :3].flatten(2).transpose(1, 2)  # [M, 1024, 3]
    c = x_t[sel, :3].flatten(2).transpose(1, 2)
    fg = x_t[sel, 3].flatten(1) > 0  # [M, 1024]
    d = (s.square().sum(-1)[:, :, None] + c.square().sum(-1)[:, None, :] - 2 * s @ c.transpose(1, 2)).clamp(min=0)
    d = d.masked_fill(~fg[:, None, :], 1e4).amin(2)  # nearest colour among the opaque target pixels
    out[sel] = torch.where(fg, d, torch.zeros_like(d)).sum(1)
    return out


# From solstice_data.py
def channel_weights(x0):
    """Loss weights: RGB 0.15 background / 1.0 sprite / +0.5 on the silhouette ring; alpha 1 + 1 on the ring."""
    fg = (x0[:, 3:4] > 0).float()
    p = F.pad(fg, (1, 1, 1, 1))
    edge = (F.max_pool2d(p, 3, 1) + F.max_pool2d(-p, 3, 1)).clamp(0, 1)
    rgb = 0.15 * (1 - fg) + fg + 0.5 * edge
    return torch.cat([rgb.expand(-1, 3, -1, -1), 1 + edge], 1)


def test_reversal_sets():
    counts, negative = replay.replay_pixels()
    assert counts == dict(
        null=40,
        off=640,
        tie=8,
        active_unique=152,
        competitor=92,
        P=36,
        B_P=24,
        nearest=19,
        nearest_A=19,
        zero=2,
        positive=131,
        clean=11,
        velocity=8,
        anchor_nonpositive=0,
        baseline_nonpositive=0,
    )
    assert negative == {
        ("interior", "red", "clean"): [10, 12, 13, 14, 15],
        ("interior", "red", "velocity"): [50, 60, 70],
        ("interior", "oblique", "clean"): [10, 12],
        ("interior", "oblique", "velocity"): [50, 60],
        ("outline", "red", "clean"): [10, 12, 13],
        ("outline", "red", "velocity"): [50, 60],
        ("outline", "oblique", "clean"): [10],
        ("outline", "oblique", "velocity"): [50],
    }


def test_stripe_isolation():
    rows = replay.replay_stripes()
    for row, grey, score in zip(rows, (92, 120, 72, 96), (-3.961, 8.478, -2.170, 8.491), strict=True):
        _, mode, nearest, p, a, no_p, no_a, total, critical = row
        assert nearest == grey and abs(score - total) < 1e-3
        assert a > 0 and no_p > 0
        assert (critical is not None and 0 < critical < 8) if mode == "clean" else critical is None
        assert (total < 0) == (no_a < 0) == (p < 0) == (mode == "clean")


def field():
    # 16 own pixels, 8 competitors, and 24 background pixels.
    target = torch.zeros(5, 4, 6, 8, dtype=torch.float64, device="cpu")
    target[:, 3] = -1
    target[:, 3, 1:5, 1:7] = 1
    target[:, 0, 1:5, 5:7] = 30 / 128
    times = target.new_tensor([0.2, 0.4, 0.6, 0.8, 1])[:, None, None, None]
    teacher_v = torch.full_like(target, 5 / 32)
    z = target + times * teacher_v
    return z, times, teacher_v, (z - times * teacher_v).detach()


def test_velocity_gate_and_ties():
    z, t, teacher_v, target = field()
    selected = t.flatten() <= 0.2 + 1e-6
    assert selected.tolist() == [True, False, False, False, False]
    mask = outline_px((target[:, 3:4] > 0).float())
    weights = channel_weights(target) + mask * target.new_tensor([1, 1, 1, 0])[None, :, None, None]
    assert weights[0, 0, 1, 2] == 2.5 and weights[0, 0, 2, 2] == 1
    for mode, r, q in [
        ("clean", 20, -3),
        ("velocity", 20, 9),
        ("clean", 100, 6.6),
        ("velocity", 100, -3),
        ("clean", 15, 1 + 8 / 3),
        ("velocity", 0, 0),
    ]:
        # At x=15, the tied backward uses (8*30 + 16*0)/24 = 10.
        delta = torch.zeros_like(target)
        delta[:, 0, 2, 2] = -r / 128
        if mode == "clean":
            delta = delta / t
        v = (teacher_v + delta).requires_grad_()
        error = v - teacher_v
        base = (weights * error.square()).mean()
        p = 8 * (palette_loss(z - t * v, target, selected) / t.flatten().square()).sum() / v.numel()
        (gradient,) = torch.autograd.grad(base + p, v)
        expected = 2 * delta / v.numel()
        expected[0] *= q
        torch.testing.assert_close(gradient, expected, atol=1e-13, rtol=1e-10)


def test_teacher_mask_and_anchor_equivalence():
    z, t, teacher_v, target = field()
    selected = t <= 0.2 + 1e-6
    # An excluded teacher pixel exactly matches the student's edited foreground.
    z[:, 0, 0, 0] += 20 / 128
    target = (z - t * teacher_v).detach()
    delta = torch.zeros_like(target)
    delta[:, 0, 1, 2] = -100 / 128
    delta[:, 1:3, 3, 6] = 1 / 4
    delta[:, 1, 0, 0] = 1 / 2
    delta[:, 3] = 6  # even the edited student foreground goes transparent
    v = (teacher_v + delta).requires_grad_()
    student = z - t * v
    fg = target[:, 3:4] > 0
    p = palette_loss(student, target, selected.flatten())
    # First edit: nearest opaque candidate is 10 units away, not zero.
    assert abs(p[0].item() - ((10 / 128) ** 2 + 2 * (0.2 / 4) ** 2)) < 1e-12
    assert not p[1:].any()
    h = 8 * ((student[:, :3] - target[:, :3]).square() * fg * selected / t.square()).sum() / v.numel()
    mse = 8 * ((v[:, :3] - teacher_v[:, :3]).square() * fg * selected).sum() / v.numel()
    torch.testing.assert_close(h, mse)
    (gh,) = torch.autograd.grad(h, v)
    (gm,) = torch.autograd.grad(mse, v)
    torch.testing.assert_close(gh, gm, atol=1e-13, rtol=1e-10)
    assert gh[0, :3].count_nonzero() == 3 and not gh[:, 3].any() and not gh[1:].any()
