"""Verify the tracing adapter against stock Euler on CPU without loading weights."""

import torch
from coflow import Trace, groups

import generate as G


class Toy:
    guided, self_cond, device = True, False, torch.device("cpu")

    def call(self, x, t, condition, guidance, sc):
        return x.square() * 0.01 + condition[0][:, None, None, None] * t


def test_euler_and_partition():
    expected = {(b, i) for b in (10, 15, 20) for i in range(16)}
    for n in range(4):
        actual = [(b, i) for b, p in groups(n) for i in range(16) if p is None or i % 2 == p]
        assert set(actual) == expected and len(actual) == len(expected)
    for b in (10, 15, 20):
        backend = Toy()
        trace = Trace(backend)
        args = ((torch.arange(2),), (torch.zeros(1),), b, 4.0, 101)
        opts = dict(batch=2, seeds=[101, 101])
        y = G.sample(trace, *args, **opts)
        assert torch.equal(y, G.sample(backend, *args, **opts))
        assert torch.equal(trace.initial[0], trace.initial[1])
        assert trace.times == torch.linspace(1, 0, b + 1).tolist()[:-1]
        x = trace.initial
        for t, u, v in zip(trace.times, trace.times[1:] + [0], trace.velocities, strict=True):
            x = x + (u - t) * v
        assert torch.equal(x, y)


def test_coflow_saved_results():
    from coflow_results import summarize

    summarize()
