"""CPU arithmetic fixtures for original-image Reflow. No model, dataset or fitting."""
import math
import sys
from pathlib import Path
from typing import NamedTuple

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / 'graph-vector-shading')]
from graph_vector_shading import shading_terms
from solstice_data import channel_weights


def fixture():
    x = torch.zeros(2, 4, 32, 32)
    x[:, 3] = -1
    x[0, 3, 16, 15:17] = 1
    x[0, :3, 16, 15:17] = torch.tensor([-0.5, 0.5])
    residual = torch.zeros_like(x)
    residual[0, :, 16, 16] = 0.5  # colour step and silhouette
    residual[1, 0, 0, 0] = 1  # hidden red
    return x, residual


@torch.no_grad()
def toy_pair(start, *, inverse):
    """Euler on the analytic field v(y,t;w) = w(1+t). Return (image, noise) either way."""
    w = torch.tensor([1., 2.]).view(2, 1, 1, 1)
    dt = (1 if inverse else -1) / 20
    y = start
    for i in range(20):
        t = i / 20 if inverse else 1 - i / 20
        y = y + dt * w * (1 + t)
    return (start.detach(), y) if inverse else (y, start.detach())


def times(u, indices, *, u_shaped):
    """Replay a fixed draw and a prefix of a permutation of the reflected pool."""
    q = torch.log1p(math.expm1(4) * u) / 4 if u_shaped else u
    return 1e-5 + (1 - 2e-5) * torch.cat([q, 1 - q])[indices]


def chord(x, z, t):
    t = t[:, None, None, None]
    return (1 - t) * x + t * z, z - x


class Scores(NamedTuple):
    mse: torch.Tensor
    huber: torch.Tensor
    graph: torch.Tensor
    vector: torch.Tensor

    @property
    def pixel(self):
        return self.huber + 0.001 * self.graph + 0.001 * self.vector


def scores(x, z, t, prediction):
    """Score one velocity prediction. Only the prediction carries gradients."""
    x, z, t = x.detach(), z.detach(), t.detach()
    state, target = chord(x, z, t)
    d = x[0].numel()
    s = (channel_weights(x) * (prediction - target).square()).flatten(1).sum(1)
    c = 0.00054 * d
    huber = (s / ((s + c**2).sqrt() + c) / d).mean()
    clean = state - t[:, None, None, None] * prediction
    graph, vector = shading_terms(clean, x)
    return Scores(s.mean() / d, huber, graph, vector)


def main():
    x, residual = fixture()
    _, z = toy_pair(x, inverse=True)
    back, _ = toy_pair(z, inverse=False)
    for label, delta in [('inversion', z - x), ('round trip', back - x)]:
        print(label, [round(v, 5) for v in delta[:, 0, 0, 0].tolist()])

    u, indices = torch.tensor([0.25, 0.5]), [0, 3]
    uniform = times(u, indices, u_shaped=False)
    shaped = times(u, indices, u_shaped=True)

    # One toy predictor on both chords: target + t * residual.
    def predict(t):
        return z - x + t[:, None, None, None] * residual

    control = scores(x, z, uniform, predict(uniform))
    improved = scores(x, z, shaped, predict(shaped))
    print(f'uniform/MSE {control.mse:.8g}')
    print(f'U/pseudo-Huber {improved.huber:.8g}')
    print(f'U/pixel {improved.pixel:.8g} (G={improved.graph:.8g}, V={improved.vector:.8g})')
    _, target = chord(x, z, uniform)
    print(f'common uniform evaluation {(predict(uniform) - target).square().mean():.8g}')


if __name__ == '__main__':
    main()
