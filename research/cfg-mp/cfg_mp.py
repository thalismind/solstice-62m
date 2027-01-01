"""Cai et al. (arXiv:2601.21892v2) Algorithms 1–2, one projection phase."""

import torch


def project(z, next_time, dt, unconditional, conditional, *, steps=3, accelerate=False):
    """Callbacks include fixed prior conditioning. dt is negative in noise time."""
    if not 0 < next_time < 1 or dt >= 0 or steps < 1:
        raise ValueError("need positive interior time, decreasing step, positive K")
    previous = None
    diagnostics = []
    for _ in range(steps):
        shifted = z - (dt / 2) * unconditional(z, next_time)
        mapped = shifted + (dt / 2) * conditional(shifted, next_time)
        residual = mapped - z
        weight = None
        if accelerate and previous is not None:
            old, old_residual = previous
            # AA(1,1): eliminate the last coefficient using sum(alpha)=1.
            diff = (old_residual - residual).flatten(1).double()
            norm2 = diff.square().sum(1)
            weight = -(diff * residual.flatten(1).double()).sum(1) / torch.where(norm2 == 0, 1.0, norm2)
            a = weight.to(z.dtype).reshape(-1, *([1] * (z.ndim - 1)))
            z = mapped + a * (old - mapped)
        else:
            z = mapped
        diagnostics.append((residual.flatten(1).norm(dim=1), weight))
        previous = mapped, residual
    return z, diagnostics


def solve(backend, x, times, c, u, guidance, *, accelerate, steps=3):
    if backend.guided or not backend.self_cond or guidance <= 1:
        raise ValueError("requires Regular CFG")
    if times[0] != 1 or times[-1] != 0 or not all(t > s for t, s in zip(times, times[1:])):
        raise ValueError("need descending grid from 1 to 0")
    sc, history = None, []
    for t, end in zip(times, times[1:]):
        dt = end - t
        v = backend.call(x, t, c, guidance, sc)
        if t <= 0.75 + 1e-5:
            vu = backend.call(x, t, u, guidance, sc)
            v = vu + guidance * (v - vu)
        sc = (x - t * v).clamp(-1, 1)
        x = x + dt * v
        if steps and 0 < end <= 0.75 + 1e-5:
            # Freeze the outer Euler estimate throughout this projection.
            x, stats = project(
                x,
                end,
                dt,
                lambda z, s: backend.call(z, s, u, guidance, sc),
                lambda z, s: backend.call(z, s, c, guidance, sc),
                steps=steps,
                accelerate=accelerate,
            )
            history.append((end, stats))
    return x, history
