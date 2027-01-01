"""The remembered Triton argument analysis equals a fresh one for every call torch.compile makes."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
pytest.importorskip("triton")
import triton_cache  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("rank,dtype", [(8, torch.float32), (16, torch.bfloat16)])
def test_remembered_accesses_match(rank, dtype, monkeypatch):
    from torch._higher_order_ops import triton_kernel_wrap as wrap
    from fused_adapter import install
    from lora_triton import install as fuse
    from test_share_kv import tiny
    import train_lora as T

    assert triton_cache.install() and triton_cache.install()
    cached, calls = wrap.identify_accessed_tensors, [0, 0]
    before = len(cached.known)

    def both(kernel, kwargs, meta):
        calls[0] += 1
        calls[1] += triton_cache.access_key(kernel, kwargs) is not None
        got, want = cached(kernel, dict(kwargs), meta), cached.plain(kernel, dict(kwargs), meta)
        assert got == want
        return got
    monkeypatch.setattr(wrap, "identify_accessed_tensors", both)
    m, adapters = tiny(3, 2)
    for layer in adapters.values():
        layer.A = torch.nn.Parameter(torch.randn(rank, layer.A.shape[1]))
        layer.B = torch.nn.Parameter(torch.randn(layer.B.shape[0], rank))
    m.cuda()
    install(adapters)
    fuse(m, "all")
    x, tok = torch.randn(3, 4, 32, 32).cuda(), torch.randn(3, 8, 16).cuda()
    run = torch.compile(m, fullgraph=True, dynamic=False)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        run(x, torch.full((3,), 0.5).cuda(), tok.mean(1), tok, torch.ones(3, 8, dtype=torch.bool).cuda(),
            sc=x * 0.1).square().mean().backward()
    assert calls[1] == calls[0] > len(cached.known) - before > 0   # every call had a key, and some were repeats


def test_other_kernels_are_left_alone():
    class Kernel:
        def fn(self):
            pass
    assert triton_cache.access_key(Kernel(), {}) is None
