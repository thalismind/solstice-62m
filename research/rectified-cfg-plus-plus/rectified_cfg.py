"""Saini, Gupta & Bovik (2025), Eqs. 5–8 and 15, deterministic Regular adaptation."""

import torch


@torch.inference_mode()
def rectified_cfg(backend, x, times, condition, uncondition, peak=3.0):
    if backend.guided or not backend.self_cond:
        raise ValueError("requires self-conditioned Regular")
    if times[0] != 1 or times[-1] != 0 or not all(t > s for t, s in zip(times, times[1:])):
        raise ValueError("expected decreasing grid from 1 to 0")
    sc = None
    for t, end in zip(times, times[1:]):
        dt = end - t
        v = backend.call(x, t, condition, 4.0, sc)
        alpha = peak * (1 - t)  # Eq. 15 with gamma=1, evaluated at the start
        if alpha and t <= 0.75 + 1e-5:
            mid = t + dt / 2
            predicted = x + (dt / 2) * v
            c = backend.call(predicted, mid, condition, 4.0, sc)
            u = backend.call(predicted, mid, uncondition, 4.0, sc)
            v = v + alpha * (c - u)
        # No provisional self-conditioning; commit from the original point once.
        sc = (x - t * v).clamp(-1, 1)
        x = x + dt * v
    return x
