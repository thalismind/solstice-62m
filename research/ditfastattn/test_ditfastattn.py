import torch
from attention import Adapter, attend, qkv

from model import Rotary2D, SelfAttention


def test_projection_and_window():
    torch.manual_seed(9)
    m = SelfAttention(32, 2)
    x, rope = torch.randn(2, 256, 32), Rotary2D(16, 16, 16)
    v = qkv(m, x, rope)
    torch.testing.assert_close(m(x, rope), attend(m, v), rtol=0, atol=0)
    pieces = [attend(m, tuple(z[:, :, i : i + 64] for z in v)) for i in range(0, 256, 64)]
    torch.testing.assert_close(attend(m, v, 64), torch.cat(pieces, dim=1))


def test_branch_and_loop():
    from types import SimpleNamespace as NS

    m = SelfAttention(32, 2)
    x, rope = torch.randn(2, 256, 32), Rotary2D(16, 16, 16)
    a = Adapter(NS(outer_encoder=[NS(self_attn=m)], bottleneck=[], outer_decoder=[], pix_blocks=[]))
    for mode in ("ast", "asc", "wa"):
        a.reset(mode)
        for step in (2, 3):
            for branch in ("c", "u"):
                a.begin(step, branch)
                for loop in (0, 1):
                    v = qkv(m, x + step + loop + (branch == "u"), rope)
                    y = m(x + step + loop + (branch == "u"), rope)
                    expected = attend(m, v)
                    if mode == "asc" and branch == "u":
                        expected = attend(m, qkv(m, x + step + loop, rope))
                    if mode != "asc" and step == 3:
                        prev = qkv(m, x + 2 + loop + (branch == "u"), rope)
                        expected = attend(m, prev)
                        if mode == "wa":
                            expected = attend(m, v, 64) + (expected - attend(m, prev, 64))
                    torch.testing.assert_close(y, expected)
        assert a.counts["sites"] == 8 and a.counts["full"] == 4
        assert a.counts["local"] == (8 if mode == "wa" else 0)


def test_ditfastattn_saved_results():
    from ditfastattn_results import summarize

    summarize()
