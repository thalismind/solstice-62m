"""--compile blocks: recorded passes over block-compiled models match plain ones, step after step."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import train_lora as T  # noqa: E402
from lora_graph import BlockStep  # noqa: E402
from test_share_kv import tiny  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_matches_plain_steps():
    m, adapters = tiny(2, 2)
    m.cuda()
    params = [p for a in adapters.values() for p in (a.A, a.B)]
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=False)
    opt = torch.optim.SGD(params, lr=1e-3)
    fast, junk = BlockStep(m, opt, T.loss_weights, amp), []
    for seed in range(4):
        g = torch.Generator("cuda").manual_seed(seed)
        x, target, sc = (torch.randn(4, 4, 32, 32, device="cuda", generator=g) for _ in range(3))
        tok, t = torch.randn(4, 8, 16, device="cuda", generator=g), torch.linspace(0.2, 0.8, 4, device="cuda")
        mask = torch.arange(8, device="cuda")[None] < torch.tensor([[2], [5], [8], [3]], device="cuda")
        batch = x, t, tok.mean(1), tok, mask
        fast.plain(True)
        opt.zero_grad(set_to_none=True)
        loss = (T.loss_weights(x) * (m(*batch, sc=sc) - target) ** 2).mean()
        loss.backward()
        loss = loss.detach()   # a live autograd graph would block the recording
        want = torch.cat([p.grad.flatten() for p in params])
        with torch.no_grad():
            rows = [m(*(b[:n] for b in batch), sc=torch.zeros_like(x[:n])) for n in (2, 3)]
        opt.zero_grad(set_to_none=True)
        fast.plain(False)
        for n, row in zip((2, 3), rows):
            assert (fast.estimate(*(b[:n] for b in batch)) - row).norm() < 1e-3 * row.norm()
        got = fast.step(*batch, sc, x, target)
        torch.testing.assert_close(got, loss, rtol=1e-4, atol=1e-6)
        grad = torch.cat([p.grad.flatten() for p in params])
        assert (grad - want).norm() < 1e-3 * want.norm()
        opt.step()
        junk.append([torch.full((n, 4, 32, 32), 1e6, device="cuda") for n in (2, 3) for _ in range(8)])   # reuse freed memory


def test_refuses_unsupported_runs():
    args = ["train", "--device", "cpu", "--data", "missing", "--out", "unused", "--compile", "blocks"]
    for flags, message in (([], "requires --sparse-sc"), (["--sparse-sc", "--set-batch"], "requires --sparse-sc"),
                           (["--sparse-sc", "--batch", "2"], "--batch 3 or larger"), (["--sparse-sc"], "require CUDA")):
        with pytest.raises(SystemExit, match=message):
            T.main(args + flags)
