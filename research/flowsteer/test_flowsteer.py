"""Check the two paths against a full Euler trajectory and hand-built pixel weights."""
import pytest
import torch

from flowsteer_equations import example, fixture, terms, toy_teacher

# Different prefix lengths in the same batch, including both ends.
GRID = [10, 3, 7, 1, 9, 2, 6, 4, 8, 5]


def advance(y, time, w, c, steps):
    # Independent reference: constant step size, evaluate the field in double precision.
    for i in range(steps):
        y = y - (y + w * (time - i / 40) + c) / 40
    return y


@pytest.mark.parametrize('source', ['mixture', 'teacher'])
def test_two_student_paths(source):
    x, noise, k, w, cond = fixture(GRID)
    scale = torch.tensor(0.5, requires_grad=True)
    teacher_scale = torch.tensor(1., requires_grad=True)
    calls, predictions = [], []

    def teacher(y, t, pool, tokens, mask, guidance):
        assert not torch.is_grad_enabled()
        calls.append(t)
        return teacher_scale * toy_teacher(y, t, pool, tokens, mask, guidance)

    def student(y, t, pool, tokens, mask, guidance):
        torch.testing.assert_close(t, k / 10)
        assert pool is cond[2] and guidance is w
        predictions.append((y, scale * y))
        return predictions[-1][1]

    losses = terms(student, teacher, source, x, noise, k, w, cond)
    assert len(calls) == (40 if source == 'teacher' else 4)
    (image_state, image_v), (local_state, local_v) = predictions
    time = k[:, None, None, None] / 10
    m = (1 - time) * x + time * noise
    torch.testing.assert_close(image_state, m)
    starts, ends = [], []
    for row, index in enumerate(GRID):
        guidance = float(w[row])
        if source == 'teacher':
            # Take two points from a solve starting at noise. Never restart at the observed state.
            n = 4 * (10 - index)
            start = advance(noise[row].double(), 1, guidance, 0.25, n)
            end = advance(noise[row].double(), 1, guidance, 0.25, n + 4)
        else:
            start = m[row].double()
            end = advance(start, index / 10, guidance, 0.25, 4)
        starts.append(start)
        ends.append(end)
    start_grid, end_grid = torch.stack(starts), torch.stack(ends)
    z = start_grid.float()
    target = ((start_grid - end_grid) * 10).float()
    torch.testing.assert_close(local_state, z)

    # Outer transparent ring, inner opaque ring, opaque centre, background elsewhere.
    weight = torch.full_like(x, 0.15)
    weight[:, 3] = 1
    weight[:, :3, 14:19, 14:19] = 0.65
    weight[:, :3, 15:18, 15:18] = 1.5
    weight[:, 3, 14:19, 14:19] = 2
    weight[:, :, 16, 16] = 1
    image_error = 0.5 * m - (noise - x)
    local_error = 0.5 * z - target
    expected = torch.stack(((weight * image_error.square()).mean(), local_error.square().mean()))
    torch.testing.assert_close(losses, expected)

    # Check each prediction's gradient and the sum on the shared parameter.
    image_v.retain_grad()
    local_v.retain_grad()
    losses.sum().backward()
    di = 2 * weight * image_error / x.numel()
    dl = 2 * local_error / x.numel()
    torch.testing.assert_close(image_v.grad * x.numel(), di * x.numel())
    torch.testing.assert_close(local_v.grad * x.numel(), dl * x.numel())
    # Recover the actual target from the uniform MSE derivative, then take one coarse step.
    recovered = local_v.detach() - local_v.grad * x.numel() / 2
    torch.testing.assert_close(local_state - 0.1 * recovered, end_grid.float())
    torch.testing.assert_close(scale.grad, (di * m + dl * z).sum())
    assert teacher_scale.grad is None


@pytest.mark.parametrize('k', [7, 10])
def test_change_image_without_changing_silhouette(k):
    mix, prefix = [torch.stack([example(source, [k], red) for red in (0.5, -0.5)])
                   for source in ('mixture', 'teacher')]
    # Columns: image loss, local loss, image gradient, local gradient, total gradient.
    torch.testing.assert_close(mix[:, [0, 2]], prefix[:, [0, 2]])
    assert prefix[0, 2] != prefix[1, 2]
    assert torch.equal(prefix[0, [1, 3]], prefix[1, [1, 3]])
    assert torch.equal(mix, prefix) == (k == 10)
    assert (mix[0, 3] == mix[1, 3]) == (k == 10)
    for result in (mix, prefix):
        torch.testing.assert_close(result[:, 4], result[:, 2] + result[:, 3])
        if k == 10:
            # Nine changed red targets: centre weight 1 and eight edge weights 1.5.
            torch.testing.assert_close(result[0, 4] - result[1, 4], torch.tensor(2 * 0.25 * 13 / 4096))
