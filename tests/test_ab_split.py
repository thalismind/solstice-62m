"""Column splits and the BF16 factor copy must not change a bit. Select the CPU interpreter before starting pytest."""

import copy
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_lora as T

interp = os.environ.get("TRITON_INTERPRET") == "1"
device = "cpu" if interp else "cuda"
pytestmark = pytest.mark.skipif(
    not interp and not torch.cuda.is_available(), reason="requires CUDA or TRITON_INTERPRET=1"
)


@pytest.mark.parametrize("k,n,rows", [(64, 192, 40), (64, 64, 40), (192, 64, 40), (384, 2304, 64), (100, 230, 33)])
def test_split_and_shadow_are_exact(k, n, rows):
    import fused_adapter as L

    torch.manual_seed(3)
    base = torch.nn.Linear(k, n).requires_grad_(False)
    plain = T.LoRALinear(base, 16, 12, init_b=0.45).to(device)
    fast = copy.deepcopy(plain)
    opts = [torch.optim.AdamW([m.A, m.B], lr=1e-2) for m in (plain, fast)]
    shadow = L.Shadow({"m": fast})
    opts[1].register_step_post_hook(shadow.refresh)
    L.install({"m": plain}, tiles=True)
    L.install({"m": fast}, tiles=True, split=True, shadow=shadow)
    assert set(plain.state_dict()) == set(fast.state_dict())
    for _ in range(3):   # later steps fail if the copy goes stale
        x, g = torch.randn(1, rows, k, device=device), torch.randn(1, rows, n, device=device).bfloat16()
        out = []
        for m, opt in zip((plain, fast), opts):
            xx = x.clone().requires_grad_()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16):
                y = m(xx)
            y.backward(g)
            out.append([y.detach(), xx.grad, m.A.grad.clone(), m.B.grad.clone()])
            opt.step()
        for a, b in zip(*out):
            assert torch.equal(a, b)
    assert torch.equal(fast.A_low, fast.A.detach().bfloat16()) and torch.equal(fast.B_low, fast.B.detach().bfloat16())


def test_split_choice():
    from fused_adapter import _parts

    assert _parts(1024, 384, 2048) == 3 and _parts(4096, 384, 1152) == 2
    assert _parts(4096, 1152, 384) == 1 and _parts(1024, 384, 384) == 1
