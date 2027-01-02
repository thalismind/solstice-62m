"""Patch correspondence in a synthetic rectified-flow objective. CPU only."""

import json

import torch
from torch import Tensor
from torch.nn import functional as F


def fixture():
    b, y, x = torch.meshgrid(torch.arange(2), torch.arange(32), torch.arange(32), indexing="ij")
    solid = ((x > 2 + b) & (x < 20 + 5 * b) & (y > 3 + b) & (y < 26 - 3 * b)) | (x == 3 * y + b)
    rgba = torch.stack((17 * x + y, 13 * y + 97 * b, x * y + 37 * b, 127 + solid), 1).byte()
    noise = torch.randn(rgba.shape, dtype=torch.double, generator=torch.Generator().manual_seed(31))
    return rgba, noise, torch.tensor([0.25, 0.75], dtype=torch.double)


def pixels(raw: Tensor) -> Tensor:
    opaque = (raw[:, 3:] > 127).double()
    return torch.cat(((raw[:, :3].double() / 127.5 - 1) * opaque, 2 * opaque - 1), 1)


@torch.no_grad()
def target(clean: Tensor, fill: float = 0.0) -> Tensor:
    """Each 14×14 block of repeated pixels represents a native 2×2 cell."""
    if clean.shape[1:] != (4, 32, 32):
        raise ValueError("expected 32×32 RGBA input")
    rgb = torch.where(clean[:, 3:] > 0, clean[:, :3], fill)
    view = rgb.repeat_interleave(7, 2).repeat_interleave(7, 3)
    grid = view.reshape(len(clean), 3, 16, 14, 16, 14).mean((3, 5)).movedim(1, -1)
    return torch.cat((grid, torch.ones_like(grid[..., :1])), -1)


def alignment(projection: Tensor, reference: Tensor) -> Tensor:
    if projection.ndim != 4 or projection.shape[1:3] != (16, 16) or reference.shape != projection.shape:
        raise ValueError("expected matching [batch, 16, 16, channels] grids")
    u = F.normalize(projection, dim=-1)
    v = F.normalize(reference.detach(), dim=-1)
    return -(u * v).sum(-1).mean()


def flow(velocity: Tensor, clean: Tensor, noise: Tensor) -> Tensor:
    opaque = (clean[:, 3:] > 0).double()
    fraction = F.avg_pool2d(opaque, 3, stride=1, padding=1)
    ring = ((fraction > 0) & (fraction < 1)).double()
    squared = (velocity - (noise - clean)).square()
    rgb = squared[:, :3].sum(1, keepdim=True) * (0.15 + 0.85 * opaque + 0.5 * ring)
    return (rgb + squared[:, 3:] * (1 + ring)).sum() / squared.numel()


def matrix(rows: int, cols: int, phase: int) -> Tensor:
    i = torch.arange(rows * cols, dtype=torch.double).reshape(rows, cols)
    return ((1.79 * i.square() + phase).sin() / rows**0.5).requires_grad_()


def student(clean: Tensor, noise: Tensor, time: Tensor):
    t = time[:, None, None, None]
    noisy = (1 - t) * clean + t * noise
    cells = F.pixel_unshuffle(noisy, 2).movedim(1, -1)
    inputs = torch.cat((cells, t.expand(-1, 16, 16, 1)), -1)
    prefix = matrix(17, 7, 1)
    hidden = torch.tanh(inputs @ prefix)
    decoder = matrix(7, 16, 2)
    velocity = F.pixel_shuffle((hidden @ decoder).movedim(-1, 1), 2)
    a, b, c = matrix(7, 9, 3), matrix(9, 9, 4), matrix(9, 4, 5)
    projection = F.silu(F.silu(hidden @ a) @ b) @ c
    return velocity, projection, dict(prefix=prefix, hidden=hidden, decoder=decoder, first=a, second=b, third=c)


def gradient(loss: Tensor, node: Tensor) -> Tensor:
    return torch.autograd.grad(loss, node, retain_graph=True)[0]


def pairings():
    return {
        "matched": lambda a: a,
        "sample_swap": lambda a: a.flip(0),
        "horizontal_flip": lambda a: a.flip(2),
        "transpose": lambda a: a.transpose(1, 2),
        "one_cell_roll": lambda a: a.roll(1, 2),
    }


def marker(x: int) -> Tensor:
    raw = torch.zeros(1, 4, 32, 32, dtype=torch.uint8)
    raw[0, :, 6, x] = torch.tensor([255, 0, 0, 255])
    return target(pixels(raw))


def results():
    raw, noise, time = fixture()
    clean = pixels(raw)
    v, p, nodes = student(clean, noise, time)
    y = target(clean)
    rf = flow(v, clean, noise)
    aux = alignment(p, y)
    total = rf + 0.5 * aux
    base = gradient(total, nodes["prefix"])
    rows = {}
    for name, permute in pairings().items():
        other = permute(y)
        score = alignment(p, other)
        delta = gradient(rf + 0.5 * score, nodes["prefix"]) - base
        rows[name] = dict(perfect=alignment(y, other).item(), noisy=score.item(), gradient_change=delta.norm().item())

    fixed = marker(9).requires_grad_()
    moves = {}
    for x in (9, 8, 10):
        score = alignment(fixed, marker(x))
        magnitudes = gradient(score, fixed).norm(dim=-1).flatten()
        moves[str(x)] = dict(loss=score.item(), gradient_sites=torch.where(magnitudes > 1e-14)[0].tolist())
    return dict(rf=rf.item(), alignment=aux.item(), total=total.item(), pairings=rows, marker=moves)


if __name__ == "__main__":
    print(json.dumps(results(), indent=2, allow_nan=False))
