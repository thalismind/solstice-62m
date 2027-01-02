"""Fixed-art padding check. Print the two synthetic cases as CSV on CPU."""

import csv
import sys
from collections.abc import Iterator
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from graph_vector_shading import shading_terms
from solstice_data import channel_weights


def tile(left: int) -> tuple[torch.Tensor, torch.Tensor]:
    target = torch.zeros(1, 4, 32, 32)
    target[:, 3] = -1
    target[:, 3, 14:18, left:left + 4] = 1
    target[:, :3, 14:16, left:left + 4] = 0.5
    target[:, :3, 16:18, left:left + 4] = -0.5
    edit = target.clone()
    edit[:, :3, 15, left] = 0.25
    edit[:, 3, 15, left] = 0.5
    return target, edit


def transparent_pad(image: torch.Tensor) -> torch.Tensor:
    padded = F.pad(image, (16,) * 4)
    padded[:, 3] = F.pad(image[:, 3], (16,) * 4, value=-1)
    return padded


def gradients(target: torch.Tensor, edit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Make velocity a leaf *after* padding: the new pixels must be variables too.
    v = (-edit).requires_grad_()
    baseline = (channel_weights(target) * (v + target).square()).mean()
    graph, vector = shading_terms(-v, target)
    (b,) = torch.autograd.grad(baseline, v)
    (j,) = torch.autograd.grad((graph + vector) / 2, v)
    return b.double(), j.double()


def measurements() -> Iterator[dict[str, str | float | int]]:
    for case, left in [('halo', 1), ('frame', 0)]:
        target, edit = tile(left)
        b, j = gradients(target, edit)
        bp, jp = gradients(transparent_pad(target), transparent_pad(edit))
        # Embed the smaller field; cropping the larger one could hide new support.
        reference = F.pad(b + j, (16,) * 4)
        area_ratio = bp.numel() / b.numel()
        total = bp + jp / area_ratio
        yield dict(
            case=case,
            ratio_32=float(j.norm() / b.norm()),
            fixed_64=float(jp.norm() / bp.norm()),
            weighted_64=float((jp / area_ratio).norm() / bp.norm()),
            norm_32=float(reference.norm()),
            weighted_norm_64=float(total.norm()),
            support_32=int(reference.count_nonzero()),
            support_64=int(total.count_nonzero()),
            relative_error=float((area_ratio * total - reference).norm() / reference.norm()),
        )


if __name__ == '__main__':
    rows = list(measurements())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
