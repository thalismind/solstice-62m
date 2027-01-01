"""Bajpai et al., arXiv:2610.03202v1, Eqs. 3–5, frozen feasibility only."""

import numpy as np


def reward(velocity):
    """Return per-sprite variation and intrinsic reward; never normalize across prompts."""
    steps, batch = velocity.shape[:2]
    if steps not in (10, 15, 20) or not np.isfinite(velocity).all():
        raise ValueError("expected finite 10, 15 or 20 step trajectories")
    v = np.asarray(velocity, dtype=float).reshape(steps, batch, -1)
    norm = lambda x: np.abs(x).sum(-1)
    change = norm(np.diff(v, axis=0)) / np.maximum(norm(v[:-1]), 1e-8)
    variation = change.mean(0)
    return variation, np.maximum(0.0, 1.0 - variation - steps / 20.0)


def crossover(scores):
    """Utility to maximize: seed x prompt x increasing budget. First half chooses, second replays."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (4, 16, 3) or not np.isfinite(scores).all():
        raise ValueError("expected four seeds, sixteen prompts, three budgets")
    fit = scores[:2].mean(0)
    replay = scores[2:].mean(0)
    fixed = int(fit.mean(0).argmax())
    action = fit.argmax(1)
    # Balanced allocation under the middle budget. Stable tie-break by manifest order.
    gain = fit[:, 2] - fit[:, 0]
    balanced = np.zeros(16, dtype=int)
    balanced[np.argsort(-gain, kind="stable")[:8]] = 2

    def value(ids):
        return replay[np.arange(16), ids].mean().item()

    gap = replay[:, 2] - replay[:, 0]
    return dict(
        fixed_index=fixed,
        lookup_indices=action.tolist(),
        balanced_indices=balanced.tolist(),
        fit_best_fixed_replayed=value(fixed),
        replay_best_fixed=float(replay.mean(0).max()),
        lookup_replayed=value(action),
        balanced_replayed=value(balanced),
        middle_replayed=value(1),
        positive_both=int(((gain > 0) & (gap > 0)).sum()),
        negative_both=int(((gain < 0) & (gap < 0)).sum()),
        ties_either=int(((gain == 0) | (gap == 0)).sum()),
        sign_reversed=int((gain * gap < 0).sum()),
    )
