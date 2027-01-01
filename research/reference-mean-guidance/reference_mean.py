"""Reference-Mean Guidance for Solstice's noise-to-clean clock (Curvo et al., arXiv:2605.10302)."""
import math

import numpy as np
import torch


class ReferenceMeanGuidance(torch.nn.Module):
    """One shared bank of clean RGBA sprites, with independent posterior weights per sample."""

    def __init__(self, references: torch.Tensor, strength: float, temperature: float = 64., cutoff: float = .15):
        super().__init__()
        if references.ndim != 4 or references.shape[1:] != (4, 32, 32) or not len(references):
            raise ValueError("RMG needs a nonempty [N, 4, 32, 32] reference bank")
        if not references.is_floating_point() or not (references.abs() <= 1).all():
            raise ValueError("RMG references must be floating point in [-1, 1]")
        if not math.isfinite(strength) or strength < 0:
            raise ValueError("RMG strength must be finite and nonnegative")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("RMG temperature must be finite and positive")
        if not 0 <= cutoff <= 1:
            raise ValueError("RMG cutoff must be in [0, 1]")
        self.strength, self.temperature, self.cutoff = strength, temperature, cutoff
        bank = references.detach().float().flatten(1).clone()
        self.register_buffer("bank", bank)
        self.register_buffer("norm2", bank.square().sum(1))

    def active(self, t: float) -> bool:
        return self.strength > 0 and np.float32(t) > np.float32(self.cutoff)

    def forward(self, x: torch.Tensor, t: float, v: torch.Tensor) -> torch.Tensor:
        # Paper time is 1-t: quadratic strength and a late cutoff (§C.2.1).
        if not self.active(t):
            return v
        # Eqs. 5–6: expand the squared distances and drop the common ||x||² term.
        # Only [batch, references] scores, never [batch, references, 4, 32, 32].
        s = 1 - t
        scores = s * (x.float().flatten(1) @ self.bank.T) - .5 * s**2 * self.norm2
        # Centre before scaling so even very sharp matches have a finite maximum.
        scores = scores - scores.amax(dim=1, keepdim=True)
        scale = max(self.temperature * t**2, torch.finfo(scores.dtype).tiny)
        weights = (scores / scale).softmax(dim=1)
        mean = (weights @ self.bank).view_as(x)
        # Eq. 11: subtract in Solstice's velocity convention; gamma(t)/t = strength*t.
        clean = x.float() - t * v.float()
        return (v.float() - self.strength * t * (mean - clean)).to(v.dtype)
