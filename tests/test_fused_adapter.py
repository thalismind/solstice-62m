"""Fused adapter parity. Select the CPU interpreter before starting pytest."""

import copy
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_lora as T
from bench_lora_fast import rel, vector

interp = os.environ.get("TRITON_INTERPRET") == "1"
device = "cpu" if interp else "cuda"
kernel = pytest.mark.skipif(
    not interp and not torch.cuda.is_available(), reason="requires CUDA or TRITON_INTERPRET=1"
)


def make(k, n, r, scale, zero=False, bias=True):
    torch.manual_seed(2)
    base = torch.nn.Linear(k, n, bias=bias).requires_grad_(False)
    m = T.LoRALinear(base, r, r * scale, init_b=0 if zero else 0.45).to(device)
    return m


@kernel
@pytest.mark.parametrize(
    "k,n,r,scale,zero,dx,bias",
    [
        (33, 71, 8, 0.625, False, True, True),
        (128, 128, 32, 1.0, True, True, False),
        (384, 384, 16, 1.0, False, False, False),
        (384, 1152, 16, 0.5, False, True, False),
        (1152, 384, 16, 1.0, False, True, True),
        (384, 2304, 16, 0.125, False, True, True),
    ],
)
@pytest.mark.parametrize("kind", ["float", "amp", "low"])
def test_projection(k, n, r, scale, zero, dx, bias, kind):
    import fused_adapter as L

    orig = make(k, n, r, scale, zero, bias)
    candidate = copy.deepcopy(orig)
    L.install({"proj": candidate})
    dtype = torch.bfloat16 if kind == "low" else torch.float32
    data = torch.randn(2, k, 9, device=device, dtype=dtype).transpose(1, 2)
    g = torch.randn(2, n, 9, device=device, dtype=dtype if kind == "float" else torch.bfloat16).transpose(
        1, 2
    )
    saved = []

    def run(m):
        x = data.detach().requires_grad_(dx)

        def pack(t):
            if m is candidate:
                saved.append((tuple(t.shape), t.dtype))
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            with torch.autocast(device, dtype=torch.bfloat16, enabled=kind != "float"):
                y = m(x)
        if m is candidate:
            assert type(y.grad_fn).__name__ == "_AdapterBackward"
        y.backward(g)
        assert m.base.weight.grad is None
        assert m.A.grad is not None and m.B.grad is not None
        assert (x.grad is not None) == dx
        if zero:
            assert torch.count_nonzero(m.A.grad) == 0 and m.B.grad.norm() > 0
        return [y.detach(), m.A.grad, m.B.grad] + ([x.grad] if dx else [])

    a, b = run(orig), run(candidate)
    errs = []
    for ref, out in zip(a, b):
        assert torch.isfinite(out).all() and ref.dtype == out.dtype
        errs.append(rel(out.float(), ref.float()))
    print(kind, k, n, r, "errors y,dA,dB,dx", errs)
    assert max(errs) < (3e-6 if kind == "float" else 0.012)
    assert (18, r) in [s for s, _ in saved]
    assert (18, n) not in [s for s, _ in saved] or k == n
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=kind != "float"):
        y = candidate(data)
    assert torch.equal(b[0], y) and not y.requires_grad


@kernel
@pytest.mark.parametrize("amp", [False, True])
def test_tied_adamw(amp):
    import fused_adapter as L

    a = make(128, 128, 16, 0.75, True)
    b = copy.deepcopy(a)
    L.install({"m": b})
    opts = [torch.optim.AdamW([m.A, m.B], lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0) for m in (a, b)]
    start = vector([a.A, a.B])
    loss_diff = []
    for _ in range(12):
        data = torch.randn(2, 16, 128, device=device)
        tgt = torch.randn_like(data)
        losses = []
        for opt, m in zip(opts, [a, b]):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                z = m(data)
                y = m(z) + m(data.flip(1))
            loss = (y.float() - tgt).square().mean()
            losses.append(loss.detach())
            loss.backward()
            assert m.A.grad.isfinite().all() and m.B.grad.isfinite().all()
            torch.nn.utils.clip_grad_norm_([m.A, m.B], 1.0)
            opt.step()
        loss_diff.append(rel(losses[1], losses[0]))
    diff = rel(vector([b.A, b.B]) - start, vector([a.A, a.B]) - start)
    print("amp", amp, "max loss relative", max(loss_diff), "update relative", diff)
    assert max(loss_diff) < (0.01 if amp else 2e-6)
    assert diff < (0.1 if amp else 2e-4)
    assert a.A.grad.norm() > 0 and a.B.grad.norm() > 0


@kernel
def test_fallback():
    import fused_adapter as L

    x = torch.randn(2, 7, 64, device=device)
    for case in ["rank", "sign", "compensation", "base_grad", "hook"]:
        layer = make(64, 64, 4 if case == "rank" else 16, 1.0)
        if case == "sign":
            layer.sign = x.new_tensor([1.0, -1.0])
        if case == "compensation":
            layer = T.LoRALinear(layer.base, 16, 16, init_b=0.1, compensate=True).to(device)
        if case == "base_grad":
            layer.base.requires_grad_(True)
        if case == "hook":
            layer.base.register_forward_hook(lambda m, a, y: y * 2)
        y = layer(x)
        layer.fuse_ab = True
        assert not L.eligible(layer, x)
        assert torch.equal(y, layer(x))


@pytest.mark.skipif(interp or not torch.cuda.is_available(), reason="CUDA graph replay requires a GPU")
@pytest.mark.parametrize("amp", [False, True])
def test_replay(amp):
    from test_train_lora_slider import toy_inputs, toy_model

    import fused_adapter as L
    from lora_graph import CapturedStep

    a = toy_model().eval().requires_grad_(False)
    T.add_adapters(a, 16, 16, "all+pix", "attn+mlp", init_b=0.2)
    a.cuda()
    b = copy.deepcopy(a)
    L.install({n: m for n, m in b.named_modules() if isinstance(m, T.LoRALinear)})
    params = [[p for p in m.parameters() if p.requires_grad] for m in (a, b)]
    opts = [torch.optim.AdamW(ps, lr=1e-4) for ps in params]
    cast = {"device_type": "cuda", "enabled": amp, "dtype": torch.bfloat16}
    replay = CapturedStep(b, opts[1], T.lora_prediction, T.loss_weights, cast, True)
    initial = vector(params[0])
    for i in range(5):
        *inputs, target = [x.cuda() for x in toy_inputs(2, seed=80 + i)]
        x = inputs[0]
        use = torch.tensor([i % 2 == 0, i > 1], device=device)
        opts[0].zero_grad(set_to_none=True)
        out = T.lora_prediction(a, *inputs, cast, use_sc=use)
        loss = (T.loss_weights(x) * (out - target).square()).mean()
        loss.backward()
        got = replay(*inputs, use, x, target)
        assert rel(got, loss.detach()) < 0.01
        g = [vector(p.grad for p in ps) for ps in params]
        assert rel(g[1], g[0]) < 0.05
        for opt in opts:
            opt.step()
    assert rel(vector(params[1]) - initial, vector(params[0]) - initial) < 0.1


@pytest.mark.skipif(interp or not torch.cuda.is_available(), reason="native BF16 CUDA tile comparison")
@pytest.mark.parametrize("m,k,n", [(384, 384, 384), (1024, 384, 2048), (4096, 384, 2304),
                                   (4096, 1152, 384), (2051, 385, 391)])
def test_tuned_tiles_match_original(m, k, n):
    import fused_adapter as L
    layer = make(k, n, 16, 0.625, bias=True)
    x = torch.randn(m, k, device=device, requires_grad=True)
    grad = torch.randn(m, n, dtype=torch.bfloat16, device=device)

    def run(tiles):
        L.install({"layer": layer}, tiles=tiles)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = layer(x)
        assert type(y.grad_fn).__name__ == "_AdapterBackward"
        return y.detach(), *torch.autograd.grad(y, (x, layer.A, layer.B), grad)

    for ref, out in zip(run(False), run(True)):
        assert torch.equal(ref, out)
