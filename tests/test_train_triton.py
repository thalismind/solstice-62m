"""TRITON_INTERPRET=1 for CPU kernel execution. Default runs kernels on CUDA when present."""

import copy
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_train_lora_slider import toy_inputs, toy_model

import model
import train_lora as T
from bench_lora_fast import rel, vector

INTERP = os.getenv("TRITON_INTERPRET") == "1"
DEVICE = "cpu" if INTERP else "cuda"
kernel = pytest.mark.skipif(
    not INTERP and not torch.cuda.is_available(), reason="set TRITON_INTERPRET=1 for CPU"
)
gpu = pytest.mark.skipif(INTERP or not torch.cuda.is_available(), reason="CUDA hardware required")


def _errors(ref, fast, x, dtype):
    y = ref(x)
    yf = fast(x)
    assert y.shape == yf.shape and y.dtype == yf.dtype
    assert type(yf.grad_fn).__name__ in {"_GateBackward", "_NormBackward", "_QKBackward"}
    g = torch.randn_like(y.transpose(0, 1)).contiguous().transpose(0, 1)
    dx = torch.autograd.grad(y, x, g)[0]
    dxf = torch.autograd.grad(yf, x, g)[0]
    errs = [rel(a.float(), b.float()) for a, b in [(yf, y), (dxf, dx)]]
    print(dtype, errs)
    bound = 2e-6 if dtype == torch.float32 else (0.025 if INTERP else 0.01)
    assert max(errs) < bound and torch.isfinite(dxf).all()


@kernel
@pytest.mark.parametrize("d,h,n", [(32, 4, 7), (64, 6, 5), (8, 2, 3)])
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_rotary_backward(d, h, n, dt):
    import lora_triton as L

    torch.manual_seed(17)
    x = torch.randn(3, n, 3 * h * d, device=DEVICE, dtype=dt, requires_grad=True)
    attn = model.SelfAttention(h * d, h).to(DEVICE).requires_grad_(False)
    rope = model.Rotary2D(1, n, d).to(DEVICE)
    w = attn.q_norm.weight, attn.k_norm.weight
    for v in w:
        v.uniform_(-1.5, 1.5)

    def ref(x):
        q, k, v = x.view(3, n, 3, h, d).permute(2, 0, 3, 1, 4).unbind()
        q, k = rope(attn.q_norm(q), attn.k_norm(k))
        return torch.stack([q.to(dt), k.to(dt), v], dim=2).transpose(1, 3).reshape_as(x)

    def fast(x):
        return L._QK.apply(x, *w, rope.cos_row, rope.sin_row, rope.cos_col, rope.sin_col, h, 1e-6)

    _errors(ref, fast, x, dt)


@kernel
@pytest.mark.parametrize("width", [128, 384, 93])
@pytest.mark.parametrize(
    "dt,ct",
    [(torch.float32, torch.float32), (torch.float32, torch.bfloat16), (torch.bfloat16, torch.bfloat16)],
)
def test_modulated_backward(width, dt, ct):
    import lora_triton as L

    torch.manual_seed(183)
    x = torch.randn(3, width, 5, device=DEVICE, dtype=dt).transpose(1, 2)
    x[0, 0] = 0
    x.requires_grad_()
    s, c, *_ = torch.randn(3, 1, 6 * width, device=DEVICE, dtype=ct).chunk(6, -1)
    norm = model.RMSNorm(width, affine=False)
    # BF16 factor (1+c) rounds even with an FP32 residual stream.
    # Also isolate the FP32 reduction with exactly representable factors.
    if ct != dt:
        exact = (c * 16).round() / 16
        _errors(lambda x: norm(x) * (1 + exact) + s, lambda x: L.modulated(x, exact, s, norm), x, dt)
    _errors(lambda x: norm(x) * (1 + c) + s, lambda x: L.modulated(x, c, s, norm), x, ct)


@kernel
@pytest.mark.parametrize("hid", [384, 1024, 1152, 71])
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
def test_swiglu_backward(hid, dt):
    import lora_triton as L

    torch.manual_seed(62)
    x = torch.randn(2, 3, hid * 2, device=DEVICE, dtype=dt, requires_grad=True)
    _errors(lambda v: F.silu(v[..., :hid]) * v[..., hid:], L.gate, x, dt)


@kernel
def test_trainable_modulation_falls_back():
    import lora_triton as L

    x = torch.randn(1, 5, 32, device=DEVICE, requires_grad=True)
    c = torch.randn(1, 1, 32, device=DEVICE, requires_grad=True)
    y = L.modulated(x, c, c, model.RMSNorm(32, affine=False))
    y.sum().backward()
    assert c.grad is not None and c.grad.abs().sum() > 0


@kernel
@pytest.mark.parametrize("released", [False, True])
def test_real_adapter_updates(released):
    torch.manual_seed(712)
    width, heads, hidden, cond = (384, 6, 1152, 384) if released else (64, 2, 96, 32)
    block = model.DiTBlock(width, heads, hidden, cond).eval().requires_grad_(False)
    if released:
        from safetensors import safe_open

        path = Path(T.ROOT) / "pytorch/d62-1224/teacher.safetensors"
        if not path.is_file():
            pytest.skip("d62-1224 teacher not installed")
        prefix = "outer_decoder.0."
        with safe_open(str(path), framework="pt") as f:
            block.load_state_dict(
                {k[len(prefix) :]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
            )
    else:
        block.cross_gate.fill_(0.3)
    holder = torch.nn.Module()
    holder.bottleneck = torch.nn.ModuleList([block])
    T.add_adapters(holder, 4, 4, "core", "attn+mlp", init_b=0.25)
    a = holder.to(DEVICE)
    b = copy.deepcopy(a)
    z = b.bottleneck[0]
    z.self_attn.triton_qk = z.triton_norm = z.mlp.triton_gate = True
    rope = model.Rotary2D(2, 3, width // heads).to(DEVICE)
    ps = [[p for p in m.parameters() if p.requires_grad] for m in (a, b)]
    opts = [torch.optim.AdamW(p, lr=1e-4, betas=(0.9, 0.99)) for p in ps]
    start = vector(ps[0])
    for step in range(6):
        inp = (
            torch.randn(2, 6, width, device=DEVICE),
            torch.randn(2, cond, device=DEVICE),
            rope,
            torch.randn(2, 5, width, device=DEVICE),
            torch.ones(2, 5, device=DEVICE, dtype=torch.bool),
        )
        target = torch.randn(2, 6, width, device=DEVICE)
        losses = []
        grads = []
        for m, params, opt in zip((a, b), ps, opts):
            opt.zero_grad(set_to_none=True)
            out = m.bottleneck[0](*inp)
            loss = (out - target).square().mean()
            loss.backward()
            losses.append(loss.detach())
            grads.append(vector(p.grad for p in params))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        assert rel(losses[1], losses[0]) < 1e-5
        assert rel(grads[1], grads[0]) < 1e-4 and grads[0].norm() > 0
    update_err = rel(vector(ps[1]) - start, vector(ps[0]) - start)
    print("released", released, "last_loss", *[x.item() for x in losses], "update_relative", update_err)
    assert update_err < 0.005


@gpu
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_graph_updates_and_loss_lifetime(fused, bf16):
    import lora_triton as L
    from lora_graph import CapturedStep

    a = toy_model().eval().requires_grad_(False)
    T.add_adapters(a, 4, 4, "all+pix", "attn+mlp", init_b=0.2)
    a.cuda()
    b = copy.deepcopy(a)
    if fused:
        L.install(b, "all")
    params = [[p for p in m.parameters() if p.requires_grad] for m in (a, b)]
    opts = [torch.optim.AdamW(ps, lr=1e-4) for ps in params]
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=bf16)
    graph = CapturedStep(b, opts[1], T.lora_prediction, T.loss_weights, amp, True)
    saved = []
    start = vector(params[0])
    for i in range(5):
        x, t, pool, tok, mask, target = (v.cuda() for v in toy_inputs(2, seed=120 + i))
        use = torch.tensor([i % 2 == 0, i > 1], device="cuda")
        opts[0].zero_grad(set_to_none=True)
        v = T.lora_prediction(a, x, t, pool, tok, mask, amp, use_sc=use)
        loss = (T.loss_weights(x) * (v - target).square()).mean()
        loss.backward()
        replay = graph(x, t, pool, tok, mask, use, x, target)
        saved.append((loss.detach(), replay))
        grads = [vector(p.grad for p in ps) for ps in params]
        assert rel(grads[1], grads[0]) < (0.05 if bf16 else 0.01)
        for ps, opt in zip(params, opts):
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step()
    for ref, out in saved:
        assert rel(out, ref) < (0.01 if bf16 else 0.001)
    assert rel(vector(params[1]) - start, vector(params[0]) - start) < (0.1 if bf16 else 0.02)


@pytest.mark.parametrize(
    "flags", [["--triton-train", "all"], ["--train-graph"], ["--train-graph", "--sparse-sc"]]
)
def test_cpu_rejects_cuda_options(flags):
    with pytest.raises(SystemExit, match="CUDA|dense ordinary"):
        T.main(["train", "--device", "cpu", "--data", "missing", "--out", "unused", *flags])


def test_graph_rejects_discovered_slider(monkeypatch, tmp_path):
    monkeypatch.setattr(T.G, "resolve_device", lambda device: torch.device("cuda"))
    monkeypatch.setattr(T, "open_data", lambda args: setattr(args, "neg_dir", "discovered"))
    with pytest.raises(SystemExit, match="paired data or sliders"):
        T.main(["train", "--data", "missing", "--out", str(tmp_path), "--train-graph"])
