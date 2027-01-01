"""Original-image anchored FlowSteer: CPU equations, not a trainer."""
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from distill import step_target
from solstice_data import channel_weights


@torch.no_grad()
def teacher_prefix(teacher, noise, k, w, cond):
    """Record each row on the same 40-step Euler grid, including untouched noise at k=10."""
    stop = 4 * (10 - k)
    grid = torch.linspace(1, 0, 41).tolist()
    tokens, mask, pool = cond
    state = result = noise
    for i in range(int(stop.max())):
        time = torch.full_like(w, grid[i])
        velocity = teacher(state, time, pool, tokens, mask, w).float()
        state = state + (grid[i + 1] - grid[i]) * velocity
        result = torch.where((stop == i + 1)[:, None, None, None], state, result)
    return result


def terms(student, teacher, source, x, noise, k, w, cond):
    """Two student calls, one shared set of parameters. Return the two losses before summing."""
    t = k / 10
    time = t[:, None, None, None]
    mixture = (1 - time) * x + time * noise
    if source == 'teacher':
        local = teacher_prefix(teacher, noise, k, w, cond)
    elif source == 'mixture':
        local = mixture
    else:
        raise ValueError(source)

    with torch.no_grad():
        cpu = SimpleNamespace(autocast=nullcontext)
        target = step_target(cpu, teacher, local, t, 0.1, w, cond, solver='euler', sub=4)
    tokens, mask, pool = cond
    image_v = student(mixture, t, pool, tokens, mask, w).float()
    local_v = student(local, t, pool, tokens, mask, w).float()
    image_loss = (channel_weights(x) * (image_v - (noise - x)).square()).mean()
    local_loss = (local_v - target).square().mean()
    return torch.stack((image_loss, local_loss))


def fixture(indices, red=0.5):
    k = torch.tensor(indices)
    x = torch.zeros(len(k), 4, 32, 32)
    x[:, 3] = -1
    x[:, 3, 15:18, 15:18] = 1
    x[:, 0, 15:18, 15:18] = red
    noise = torch.full_like(x, 0.25)
    w = 1.0 + k % 7
    cond = (None, None, torch.full_like(w, 0.25))  # scalar stand-in for pooled text
    return x, noise, k, w, cond


def toy_teacher(y, t, pool, tokens, mask, w):
    return y + (w * t + pool)[:, None, None, None]


def example(source, indices, red=0.5):
    slope = torch.tensor(0.5, requires_grad=True)

    def student(y, t, pool, tokens, mask, w):
        return slope * y

    losses = terms(student, toy_teacher, source, *fixture(indices, red))
    image, local = losses.unbind()
    gradients = [torch.autograd.grad(loss, slope, retain_graph=True)[0] for loss in (image, local, image + local)]
    return torch.stack((image, local, *gradients)).detach()


if __name__ == '__main__':
    print('k  start    red    image MSE  local MSE  d_image    d_local    d_sum')
    for k in (7, 10):
        for source in ('mixture', 'teacher'):
            for red in (0.5, -0.5):
                values = example(source, [k], red)
                print(f'{k:2} {source:7} {red:4.1f}', ' '.join(f'{v:10.6f}' for v in values))
