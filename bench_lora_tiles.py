"""Time individual rank-16 BF16 adapter kernels on representative Solstice training shapes."""
import json
import statistics

import torch
import triton

from fused_adapter import _project, _weights


def time_us(fn):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(25):
            fn()
    samples = []
    for _ in range(7):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 25)
    return statistics.median(samples)


def sweep(m, k, n):
    def data(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    x, g = data(m, k), data(m, n)
    a, b = data(16, k).float(), data(n, 16).float()
    z, h = data(m, 16), data(m, 16)
    da, db = torch.empty_like(a), torch.empty_like(b)
    y, dx = torch.empty_like(g), torch.empty_like(x)

    def project(rev, tm, tk, tn, warps):
        _project[(triton.cdiv(m, tm),)](
            g if rev else x, a, b, x if rev else g, dx if rev else y, h if rev else z,
            m, 1., n if rev else k, k if rev else n, 16, 16, tm, tk, tn, rev, True, True, 1,
            True, False, num_warps=warps, enable_fp_fusion=False)

    def weights(tm, tf, warps):
        _weights[(triton.cdiv(k, tf) + triton.cdiv(n, tf),)](
            x, g, z, h, da, db, m, 1., k, n, 16, 16, tm, tf, True, False,
            num_warps=warps, enable_fp_fusion=False)

    tiles = [(16, 64, 64, 2), (16, 128, 128, 2), (16, 128, 128, 4),
             (16, 64, 128, 4), (16, 128, 64, 4), (32, 64, 64, 2), (32, 128, 128, 4)]
    reductions = [(64, 32, 2), (64, 16, 1), (64, 16, 2), (128, 16, 2), (128, 32, 2), (64, 32, 1)]
    for name, fn, choices, outputs in (
        ("fwd", lambda *args: project(False, *args), tiles, (y, z)),
        ("dx", lambda *args: project(True, *args), tiles, (dx, h)),
        ("weights", weights, reductions, (da, db)),
    ):
        fn(*choices[0])
        expected = [v.clone() for v in outputs]
        results = {}
        for choice in choices:
            fn(*choice)
            exact = all(torch.equal(a, b) for a, b in zip(outputs, expected))
            results[str(choice)] = round(time_us(lambda: fn(*choice)), 3) if exact else None
        print(json.dumps(dict(shape=(m, k, n), op=name, us=results)), flush=True)


if __name__ == "__main__":
    torch.manual_seed(42)
    for rows, hidden in ((1024, 1024), (4096, 1152)):
        for widths in ((384, 384), (384, 1152), (384, hidden * 2), (hidden, 384)):
            sweep(rows, *widths)
