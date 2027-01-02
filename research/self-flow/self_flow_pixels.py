"""Self-Flow arithmetic on two synthetic arrays. CPU only; no optimizer or checkpoints."""

import json
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

DOUBLE = torch.float64


def draw(count, seed):
    generator = torch.Generator().manual_seed(seed)
    t, s = torch.rand(2, count, generator=generator, dtype=DOUBLE)
    use_s = torch.rand(count, 8, 8, generator=generator, dtype=DOUBLE) < 0.25
    return t, s, use_s


def times(t, s, use_s):
    if t.ndim != 1 or s.shape != t.shape or use_s.shape != (len(t), 8, 8) or use_s.dtype != torch.bool:
        raise ValueError("Expected two vectors and an 8 by 8 selector per example")
    pair = torch.stack((t, s), dim=1)
    if not ((pair >= 0) & (pair <= 1)).all():
        raise ValueError("Times are noise fractions")
    local = torch.where(use_s, s[:, None, None], t[:, None, None])
    # Fig. 3: a draw still counts for the teacher if no patch used it.
    return local, pair.amin(dim=1)


def tile(grid, side=32):
    """Copy each patch value to its footprint, preserving any trailing channels."""
    if grid.shape[1:3] != (8, 8) or side not in (8, 16, 32):
        raise ValueError("Expected an 8 by 8 grid and an exact scale")
    axis = torch.arange(side) * 8 // side
    return grid[:, axis[:, None], axis[None, :]]


def fixture():
    row, y, x = torch.meshgrid(torch.arange(2), torch.arange(32), torch.arange(32), indexing="ij")
    opaque = (x + 2 * y + 5 * row) % 13 < 8
    rgb = torch.stack((x / 16 - 1, y / 16 - 1, row - 0.5), dim=1)
    clean = torch.cat((rgb * opaque[:, None], 2 * opaque[:, None] - 1), dim=1).double()
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(3301), dtype=DOUBLE)
    t, s = torch.tensor([[1 / 8, 3 / 4], [7 / 8, 1 / 64]], dtype=DOUBLE)
    use_s = ((x + 3 * y + row) % 5 == 0)[:, :8, :8]
    return clean, noise, t, s, use_s


def views(clean, noise, t, s, use_s):
    if clean.shape != (len(t), 4, 32, 32) or clean.shape != noise.shape:
        raise ValueError("Expected matching RGBA and noise arrays")
    tau, u = times(t, s, use_s)
    student = torch.lerp(clean, noise, tile(tau)[:, None])
    teacher = torch.lerp(clean, noise, u[:, None, None, None])
    return student, tau, teacher, u, noise - clean


def weights(clean):
    opaque = (clean[:, 3:4] > 0).double()
    # Outside the canvas counts as transparent.
    fraction = F.avg_pool2d(opaque, kernel_size=3, stride=1, padding=1)
    edge = (fraction > 0) & (fraction < 1)
    rgb = 0.15 + 0.85 * opaque + 0.5 * edge.double()
    return torch.cat((rgb.expand(-1, 3, -1, -1), 1 + edge.double()), dim=1)


def matrix(rows, cols, phase):
    i = torch.arange(rows * cols, dtype=DOUBLE)
    return nn.Parameter((0.4 * torch.sin(phase + 0.31 * i + 0.013 * i.square())).view(rows, cols))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.prefix = matrix(5, 6, 0.2)
        self.deeper = matrix(6, 6, 1.7)
        self.head = matrix(6, 4, 2.5)

    def features(self, image, time):
        if time.shape == (len(image),):
            time = time[:, None, None].expand(-1, 8, 8)
        if time.shape != (len(image), 8, 8):
            raise ValueError("One time per example or per patch")
        cells = image.reshape(-1, 4, 8, 4, 8, 4).mean((3, 5)).movedim(1, -1)
        early = torch.tanh(torch.cat((cells, time[..., None]), dim=-1) @ self.prefix)
        late = torch.tanh((early + early.mean((1, 2), keepdim=True)) @ self.deeper)
        return early, late

    def forward(self, image, time):
        early, late = self.features(image, time)
        estimate = tile(late @ self.head).movedim(-1, 1)
        scale = time[:, None, None, None] if time.ndim == 1 else tile(time)[:, None]
        return (image - estimate) / scale.clamp_min(0.05), early, estimate


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = matrix(6, 12, 0.4)
        self.down = matrix(12, 6, 0.9)

    def forward(self, features):
        return F.silu(features @ self.up) @ self.down


@torch.no_grad()
def snapshot(student):
    """A single EMA calculation on invented states, not a history of training."""
    teacher = deepcopy(student).eval().requires_grad_(False)
    for dest, current in zip(teacher.parameters(), student.parameters(), strict=True):
        previous = 0.1 - 0.7 * current
        dest.copy_(0.9999 * previous + 0.0001 * current)
    return teacher


def patch_scores(projected, target):
    if projected.ndim != 4 or projected.shape[1:] != (8, 8, 6) or projected.shape != target.shape:
        raise ValueError("Need two matching grids of six-component features")
    return -F.cosine_similarity(projected, target.detach(), dim=-1, eps=1e-12)


def losses(student, projector, teacher, pair, clean, gamma=0.8):
    image, tau, reference, u, velocity = pair
    prediction, early, _ = student(image, tau)
    rf = (weights(clean) * (prediction - velocity).square()).mean()
    if gamma == 0:
        return rf, None, rf
    with torch.no_grad():
        _, target = teacher.features(reference, u)
    scores = patch_scores(projector(early), target)
    return rf, scores, rf + gamma * scores.mean()


def calculate():
    clean, noise, t, s, use_s = fixture()
    pair = views(clean, noise, t, s, use_s)
    image, tau, reference, u, velocity = pair
    student, projector = Backbone(), Projection()
    teacher = snapshot(student)
    rf, scores, total = losses(student, projector, teacher, pair, clean)
    homogeneous = views(clean, noise, t, t, use_s)
    baseline = losses(student, None, None, homogeneous, clean, gamma=0)[0]
    params = dict(student.named_parameters()) | dict(projector.named_parameters())
    lengths = {}
    for label, loss in (("rf", rf), ("rep", scores.mean()), ("total", total)):
        grads = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True, retain_graph=True)
        lengths[label] = {k: None if g is None else g.norm().item() for k, g in zip(params, grads, strict=True)}

    # Negative control: same teacher-view input on both sides, no stop on a trainable copy.
    live = deepcopy(teacher).requires_grad_(True)
    target = live.features(reference, u)[1]
    projected = projector(student.features(reference, u)[0])
    leaky = -F.cosine_similarity(projected, target, dim=-1).mean()
    leak = torch.autograd.grad(leaky, live.deeper)[0]
    a, b, mask = draw(32, 3302)
    pixels = tile(tau)[:, None]
    return {
        "s_lower_rows": (b < a).sum().item(),
        "sampled_s_tokens": mask.sum().item(),
        "mask_count": use_s.sum((1, 2)).tolist(),
        "student_noisier": (tau > u[:, None, None]).sum((1, 2)).tolist(),
        "teacher_time": u.tolist(),
        "path_residual": (image - reference - (pixels - u[:, None, None, None]) * velocity).abs().max().item(),
        "below_floor_pixels": (pixels < 0.05).sum().item(),
        "uniform_rf": baseline.item(),
        "mixed_rf": rf.item(),
        "negative_cosine": scores.mean().item(),
        "mask_only": scores[use_s].mean().item(),
        "total": total.item(),
        "gradient_l2": lengths,
        "eval_only_control_grad": leak.norm().item(),
    }


if __name__ == "__main__":
    print(json.dumps(calculate(), indent=2, allow_nan=False))
