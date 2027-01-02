"""CPU-only shared local conditioning experiment; no backbone or checkpoint dependency."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

# Ordered (target identity, spatial transform identity) for each row.
Rows = tuple[tuple[str, str], ...]
SIZES = (32, 16, 8)


@dataclass(frozen=True)
class SpatialMap:
    rows: Rows
    values: Tensor
    present: Tensor | None = None  # [B], defaults to supplied for every row
    valid: Tensor | None = None  # [B,1,32,32], defaults to known everywhere


def draw_keep(batch: int, *, drop: tuple[float, float], keep_all: float,
              drop_all: float, generator: torch.Generator) -> Tensor:
    """Draw once per target, before any paired forward or guidance duplication."""
    if len(drop) != 2 or not all(0 <= p <= 1 for p in (*drop, keep_all, drop_all)):
        raise ValueError('expected two slot probabilities and two group probabilities')
    if keep_all + drop_all > 1:
        raise ValueError('group probabilities overlap')
    group = torch.rand(batch, 1, generator=generator)
    independent = torch.rand(batch, 2, generator=generator) >= torch.tensor(drop)
    return (group < keep_all) | ((group >= keep_all + drop_all) & independent)


def _check(x: Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> None:
    if x.device.type != 'cpu' or x.dtype != dtype or x.shape != shape:
        raise ValueError(f'expected CPU {dtype} {shape}')


def pack(rows: Rows, *, edge: SpatialMap | None = None, rough: SpatialMap | None = None,
         keep: Tensor | None = None) -> Tensor:
    """Pack each slot as [values, pixel validity, broadcast presence] without resampling."""
    b = len(rows)
    if not b:
        raise ValueError('empty batch')
    if keep is None:
        keep = torch.ones(b, 2, dtype=torch.bool)
    _check(keep, (b, 2), torch.bool)
    parts = []
    for i, (slot, channels) in enumerate(((edge, 3), (rough, 4))):
        if slot is None:
            parts.append(torch.zeros(b, channels + 2, 32, 32))
            continue
        if slot.rows != rows:
            raise ValueError('target row or spatial transform mismatch')
        _check(slot.values, (b, channels, 32, 32), torch.float32)
        present = keep[:, i]
        if slot.present is not None:
            _check(slot.present, (b,), torch.bool)
            present = present & slot.present
        present = present[:, None, None, None].expand(b, 1, 32, 32)
        valid = present
        if slot.valid is not None:
            _check(slot.valid, (b, 1, 32, 32), torch.bool)
            valid = valid & slot.valid
        values = torch.where(valid, slot.values, 0.0)
        if not torch.isfinite(values).all():
            raise ValueError('nonfinite known map value')
        parts.extend((values, valid.float(), present.float()))
    return torch.cat(parts, dim=1)


def _zero_link(cin: int, cout: int) -> nn.Conv2d:
    layer = nn.Conv2d(cin, cout, 1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class SpatialLevel(nn.Module):
    """Eq. 4 on a branch feature, then a separate zero-initialized residual link."""

    def __init__(self, hidden: int, width: int):
        super().__init__()
        self.inner = _zero_link(hidden, hidden)
        self.affine = nn.Conv2d(hidden, 2 * width, 1, bias=False)
        self.norm = nn.GroupNorm(1, width, affine=False)
        self.link = _zero_link(width, width)

    def forward(self, features: Tensor, hint: Tensor) -> Tensor:
        scale, shift = self.affine(self.inner(hint)).chunk(2, dim=1)
        return self.link(self.norm(features) * (1 + scale) + shift)


class SharedSpatial(nn.Module):
    """Map a packed tensor and three synthetic branch taps to (32, 16, 8) residuals."""

    def __init__(self, widths: tuple[int, int, int], hidden: int = 8):
        super().__init__()
        if len(widths) != len(SIZES):
            raise ValueError('expected three widths')
        self.widths = widths
        self.extract = nn.Sequential(nn.Conv2d(11, hidden, 3, padding=1), nn.SiLU())
        self.pool = nn.AvgPool2d(2)
        self.levels = nn.ModuleList(SpatialLevel(hidden, width) for width in widths)

    def forward(self, packed: Tensor, taps: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        b = len(packed)
        _check(packed, (b, 11, 32, 32), torch.float32)
        for tap, width, size in zip(taps, self.widths, SIZES, strict=True):
            _check(tap, (b, width, size, size), torch.float32)
        # Presence is constant across the grid by construction in pack(). Don't let
        # a learned bias or an unconditioned branch feature leak into omitted rows.
        active = packed[:, [4, 10], 0, 0].bool().any(dim=1).nonzero().flatten()
        if not len(active):
            return tuple(torch.zeros_like(tap) for tap in taps)
        hint = self.extract(packed[active])
        residuals = []
        for i, (tap, level) in enumerate(zip(taps, self.levels, strict=True)):
            if i:
                hint = self.pool(hint)
            extra = level(tap[active], hint)
            residuals.append(torch.zeros_like(tap).index_copy(0, active, extra))
        return tuple(residuals)
