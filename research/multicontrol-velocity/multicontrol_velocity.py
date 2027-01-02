"""MixDiffusion for one rectified-flow evaluation. No solver, hooks or model dependencies."""

import math
from collections.abc import Callable, Sequence
from typing import Literal

from torch import Tensor

Arm = Literal["positive", "empty"]
Predict = Callable[[Tensor, float, Arm, float, Tensor | None, int | None], Tensor]


def mixed_velocity(
    predict: Predict,
    x: Tensor,
    t: float,
    weights: Sequence[float],
    *,
    schedule: Literal["full", "quadratic"] = "full",
    guidance: float = 1.0,
    distilled: bool = False,
    sc: Tensor | None = None,
) -> Tensor:
    """Return one velocity, using the same state and incoming self-condition for all calls.

    predict(x, t, arm, guidance, sc, index) returns a complete floating-point velocity.
    None bypasses all controls; integer i enables only map i. The callback must not
    mutate inputs or advance history. Weights scale output deltas, not map features.
    """
    if not 0 <= t <= 1 or schedule not in ("full", "quadratic"):
        raise ValueError("expected RF time in [0, 1] and a full or quadratic schedule")
    intensity = t * t if schedule == "quadratic" else 1.0
    gains = tuple(intensity * weight for weight in weights)
    if not math.isfinite(guidance) or not all(map(math.isfinite, gains)):
        raise ValueError("guidance and weights must be finite")

    def velocity(arm: Arm, index: int | None) -> Tensor:
        v = predict(x, t, arm, guidance, sc, index)
        if v.shape != x.shape or v.device != x.device or not v.is_floating_point():
            raise ValueError("expected a floating velocity matching the state shape and device")
        return v

    def mix(arm: Arm) -> Tensor:
        # Eq. 20 with output gains. One no-map prediction shared within this arm only.
        result = (1 - math.fsum(gains)) * velocity(arm, None)
        for i, gain in enumerate(gains):
            if gain != 0:
                result = result + gain * velocity(arm, i)
        return result

    positive = mix("positive")
    if distilled or guidance == 1.0 or t > 0.75 + 1e-5:
        return positive
    empty = mix("empty")
    return empty + guidance * (positive - empty)


def implied_endpoints(x: Tensor, t: float, v: Tensor) -> tuple[Tensor, Tensor]:
    """Clean and noise estimates for v = noise - clean, without endpoint division."""
    return x - t * v, x + (1 - t) * v
