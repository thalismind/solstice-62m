import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_lora as T  # noqa: E402
from model import SolsticeGenerator  # noqa: E402


def tiny(loops, dec):
    torch.manual_seed(0)
    m = SolsticeGenerator(text_dim=16, pool_dim=16, text_tokens=8, cond_dim=16, outer_blocks=1, core_blocks=2,
                          outer_dim=32, core_dim=32, outer_heads=2, core_heads=2, outer_hidden=32, core_hidden=32,
                          stem=16, pred="x0", self_cond=True, core_loops=loops, dec_loops=dec)
    for p in m.parameters():   # leave the zero-initialised gates, or every gradient vanishes
        torch.nn.init.normal_(p, std=0.1)
        p.requires_grad_(False)
    adapters = T.add_adapters(m, 4, 4, "all", "attn+mlp")
    for a in adapters.values():
        torch.nn.init.normal_(a.B, std=0.1)
    return m, adapters


@pytest.mark.parametrize("loops,dec", [(1, 1), (3, 2)])
def test_shared_kv_matches_recomputed(loops, dec):
    m, adapters = tiny(loops, dec)
    calls = [0]
    for a in adapters.values():
        a.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
    params = [p for a in adapters.values() for p in (a.A, a.B)]
    x, tok = torch.randn(3, 4, 32, 32), torch.randn(3, 8, 16)
    mask = torch.arange(8)[None] < torch.tensor([[2], [5], [8]])
    out = []
    for share in (False, True):
        m.share_kv, calls[0] = share, 0
        y = m(x, torch.tensor([0.2, 0.5, 0.8]), tok.mean(1), tok, mask, sc=x * 0.1)
        out.append((y.detach(), torch.autograd.grad(y.square().mean(), params), calls[0]))
    (y0, g0, n0), (y1, g1, n1) = out
    torch.testing.assert_close(y1, y0)
    assert any(g.norm() > 0 for g in g0)
    for a, b in zip(g1, g0):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-6)
    assert n0 - n1 == 2 * (2 * (loops - 1) + (dec - 1))   # K and V, each skipped pass
