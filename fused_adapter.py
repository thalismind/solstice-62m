"""Low-rank residual for Solstice's frozen Linear modules. First-order gradients only."""

import os

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

_INTERP = os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def _low(v, BF: tl.constexpr, EMU: tl.constexpr):
    # The 3.9 CPU interpreter uses NumPy dot with uint16 backing for BF16.
    # Keep dot operands FP32 there, explicitly rounding finite values to BF16.
    if BF:
        if EMU:
            bits = v.to(tl.float32).to(tl.uint32, bitcast=True)
            bias = 0x7FFF + ((bits >> 16) & 1)
            return ((bits + bias) & 0xFFFF0000).to(tl.uint32).to(tl.float32, bitcast=True)
        else:
            return v.to(tl.bfloat16)
    else:
        return v.to(tl.float32)


@triton.jit
def _project(
    X,
    A,
    B,
    BASE,
    OUT,
    Z,
    M,
    scale,
    K: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    RP: tl.constexpr,
    TM: tl.constexpr,
    TK: tl.constexpr,
    TN: tl.constexpr,
    REVERSE: tl.constexpr,
    SAVE: tl.constexpr,
    NEED_OUT: tl.constexpr,
    PARTS: tl.constexpr,
    BF: tl.constexpr,
    EMU: tl.constexpr,
):
    # Forward X[M,K] A[R,K] -> z[M,R] -> z B.T + base[M,N].
    # Reverse reuses this program with widths swapped. H=(scale*G)B, dX=HA+dXbase.
    # PARTS programs share one row tile. Each repeats the short rank projection
    # and owns a disjoint range of output columns. Only the first stores Z/H.
    part = tl.program_id(1)
    m = tl.program_id(0) * TM + tl.arange(0, TM)
    r = tl.arange(0, RP)
    acc = tl.zeros((TM, RP), dtype=tl.float32)
    for chunk in range(tl.cdiv(K, TK)):
        k = chunk * TK + tl.arange(0, TK)
        xx = tl.load(X + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), other=0.0)
        if REVERSE:
            inp = _low(xx.to(tl.float32) * scale, BF, EMU)
            ap = B + k[:, None] * R + r[None, :]
        else:
            inp = _low(xx, BF, EMU)
            ap = A + r[None, :] * K + k[:, None]
        aa = tl.load(ap, (k[:, None] < K) & (r[None, :] < R), other=0.0)
        acc = tl.dot(inp, _low(aa, BF, EMU), acc, input_precision="ieee")
    rank = _low(acc, BF, EMU)
    if SAVE:
        if part == 0:
            tl.store(Z + m[:, None] * R + r[None, :], rank, (m[:, None] < M) & (r[None, :] < R))
    if NEED_OUT:
        per = tl.cdiv(tl.cdiv(N, TN), PARTS)
        for tile in range(per):
            n = (part * per + tile) * TN + tl.arange(0, TN)
            if REVERSE:
                bp = A + r[:, None] * N + n[None, :]
            else:
                bp = B + n[None, :] * R + r[:, None]
            bb = tl.load(bp, (r[:, None] < R) & (n[None, :] < N), other=0.0)
            delta = tl.dot(rank, _low(bb, BF, EMU), input_precision="ieee")
            update = _low(delta, BF, EMU).to(tl.float32)
            if not REVERSE:
                update = _low(update * scale, BF, EMU).to(tl.float32)
            ix = m[:, None] * N + n[None, :]
            valid = (m[:, None] < M) & (n[None, :] < N)
            base = tl.load(BASE + ix, valid, other=0.0).to(tl.float32)
            result = base + update
            if OUT.dtype.element_ty == tl.bfloat16:
                tl.store(OUT + ix, _low(result, BF, EMU), valid)
            else:
                tl.store(OUT + ix, result, valid)


@triton.jit
def _weights(
    X,
    G,
    Z,
    H,
    DA,
    DB,
    M,
    scale,
    K: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    RP: tl.constexpr,
    TM: tl.constexpr,
    TF: tl.constexpr,
    BF: tl.constexpr,
    EMU: tl.constexpr,
):
    # Independent owners for each dA/dB tile. Fixed reduction order, no atomics.
    pid = tl.program_id(0)
    split = tl.cdiv(K, TF)
    r = tl.arange(0, RP)
    acc = tl.zeros((TF, RP), tl.float32)
    if pid < split:
        f = pid * TF + tl.arange(0, TF)
        for chunk in range(tl.cdiv(M, TM)):
            m = chunk * TM + tl.arange(0, TM)
            xx = tl.load(X + m[None, :] * K + f[:, None], (m[None, :] < M) & (f[:, None] < K), other=0.0)
            hh = tl.load(H + m[:, None] * R + r[None, :], (m[:, None] < M) & (r[None, :] < R), other=0.0)
            acc = tl.dot(_low(xx, BF, EMU), _low(hh, BF, EMU), acc, input_precision="ieee")
        tl.store(
            DA + r[None, :] * K + f[:, None],
            _low(acc, BF, EMU).to(tl.float32),
            (f[:, None] < K) & (r[None, :] < R),
        )
    else:
        f = (pid - split) * TF + tl.arange(0, TF)
        for chunk in range(tl.cdiv(M, TM)):
            m = chunk * TM + tl.arange(0, TM)
            gg = tl.load(G + m[None, :] * N + f[:, None], (m[None, :] < M) & (f[:, None] < N), other=0.0)
            zz = tl.load(Z + m[:, None] * R + r[None, :], (m[:, None] < M) & (r[None, :] < R), other=0.0)
            scaled = _low(gg.to(tl.float32) * scale, BF, EMU)
            acc = tl.dot(scaled, _low(zz, BF, EMU), acc, input_precision="ieee")
        tl.store(
            DB + f[:, None] * R + r[None, :],
            _low(acc, BF, EMU).to(tl.float32),
            (f[:, None] < N) & (r[None, :] < R),
        )


def _parts(m, k, n):
    """Column ranges per row tile. Small grids leave most of the GPU idle, and wide outputs stream longest.
    Measured with rank 16 BF16 on 110 SMs. Narrow outputs lose more to the repeated rank projection."""
    if n > 2 * k:
        return 2 if m >= 4096 and n < 2048 else 3
    return 2 if m < 1024 and k == n else 1


class _Adapter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b, w, bias, scale, dtype, save, tuned, split, al, bl):
        # All writes target new private results. Never mutate a caller-owned activation.
        k = x.shape[-1]
        m = x.numel() // k
        n, r = b.shape
        xc = x.to(dtype)
        xf = xc.contiguous().view(m, k)
        wf = w.to(dtype)
        # A strided, biased linear may use a separate bias add. Preserve that
        # rounding point instead of forcing an addmm on the flattened input.
        operand = xc if bias is not None and not xc.is_contiguous() else xf
        y = F.linear(operand, wf, None if bias is None else bias.to(dtype)).contiguous().view(m, n)
        z = xf.new_empty((m, r)) if save else y
        rp = max(16, triton.next_power_of_2(r))
        # Optional BF16 copies of the FP32 factors, so programs load half the bytes.
        pa, pb = (a, b) if al is None else (al, bl)
        parts = _parts(m, k, n) if split else 1
        # One CTA per row tile. Larger tiles favor the outer blocks with 4096 rows.
        tm = 32 if tuned and m >= 2048 else 16
        width = 128 if tuned else 64
        _project[(triton.cdiv(m, tm), parts)](
            xf,
            pa,
            pb,
            y,
            y,
            z,
            m,
            scale,
            k,
            n,
            r,
            rp,
            tm,
            width,
            width,
            False,
            save,
            True,
            parts,
            dtype == torch.bfloat16,
            _INTERP,
            num_warps=4 if tuned else 2,
            enable_fp_fusion=False,
        )
        if save:
            ctx.save_for_backward(xf, a, b, wf if ctx.needs_input_grad[0] else None, z, al, bl)
            ctx.scale = scale
            ctx.tuned = tuned
            ctx.split = split
            ctx.input_dtype = x.dtype
            ctx.input_shape = x.shape
        return y.view(*x.shape[:-1], n)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, a, b, w, z, al, bl = ctx.saved_tensors
        pa, pb = (a, b) if al is None else (al, bl)
        m, k = x.shape
        n, r = b.shape
        g = grad.contiguous().view(m, n)
        h = torch.empty_like(z)
        rp = max(16, triton.next_power_of_2(r))
        bf = x.dtype == torch.bfloat16
        dx = None
        if w is not None:
            # PyTorch's frozen and adapter branches each cast dX back to the
            # original input dtype before accumulation under autocast.
            base = torch.mm(g, w)
            dx = base if ctx.input_dtype == base.dtype else base.new_empty((m, k), dtype=ctx.input_dtype)
        tuned = ctx.tuned
        tm = 32 if tuned and m >= 2048 else 16
        width = 128 if tuned else 64
        parts = _parts(m, n, k) if ctx.split and w is not None else 1
        _project[(triton.cdiv(m, tm), parts)](
            g,
            pa,
            pb,
            base if w is not None else g,
            dx if dx is not None else g,
            h,
            m,
            ctx.scale,
            n,
            k,
            r,
            rp,
            tm,
            width,
            width,
            True,
            True,
            w is not None,
            parts,
            bf,
            _INTERP,
            num_warps=4 if tuned else 2,
            enable_fp_fusion=False,
        )
        da, db = torch.empty_like(a), torch.empty_like(b)
        tf = 16 if tuned and max(k, n) <= 1152 else 32
        _weights[(triton.cdiv(k, tf) + triton.cdiv(n, tf),)](
            x,
            g,
            z,
            h,
            da,
            db,
            m,
            ctx.scale,
            k,
            n,
            r,
            rp,
            128 if tuned else 64,
            tf,
            bf,
            _INTERP,
            num_warps=2,
            enable_fp_fusion=False,
        )
        return (dx.view(ctx.input_shape) if dx is not None else None, da, db, *(None,) * 9)


def eligible(layer, x):
    base = layer.base
    if (
        not (x.is_cuda or (_INTERP and x.device.type == "cpu"))
        or x.ndim < 2
        or type(base) is not torch.nn.Linear
        or base._forward_hooks
        or base._forward_pre_hooks
        or base._backward_hooks
        or base._backward_pre_hooks
        or layer.compensate
        or layer.sign is not None
        or layer.A.shape[0] not in (8, 16, 32)
        or x.dtype not in (torch.float32, torch.bfloat16)
        or x.numel() == 0
        or layer.A.shape != (layer.B.shape[1], base.in_features)
        or layer.B.shape[0] != base.out_features
        or x.shape[-1] != base.in_features
        or x.numel() // x.shape[-1] > 65536
        or max(base.in_features, base.out_features) > 4096
    ):
        return False
    if any(
        t.dtype != torch.float32 or not t.is_contiguous() or t.device != x.device or not t.requires_grad
        for t in (layer.A, layer.B)
    ):
        return False
    amp = torch.is_autocast_enabled(x.device.type)
    if amp and torch.get_autocast_dtype(x.device.type) != torch.bfloat16:
        return False
    return all(
        t is None
        or (
            not t.requires_grad
            and t.device == x.device
            and (t.dtype == x.dtype or (amp and t.dtype in (torch.float32, torch.bfloat16)))
        )
        for t in (base.weight, base.bias)
    )


def fused(layer, x):
    dtype = torch.bfloat16 if torch.is_autocast_enabled(x.device.type) else x.dtype
    tuned = getattr(layer, "ab_tiles", False) and dtype == torch.bfloat16 and layer.A.shape[0] == 16
    shadow = tuned and getattr(layer, "ab_shadow", False)
    return _Adapter.apply(
        x,
        layer.A,
        layer.B,
        layer.base.weight,
        layer.base.bias,
        float(layer.scale),
        dtype,
        torch.is_grad_enabled(),
        tuned,
        tuned and getattr(layer, "ab_split", False),
        layer.A_low if shadow else None,
        layer.B_low if shadow else None,
    )


class Shadow:
    """BF16 copies of every A and B in one buffer. Call refresh() after anything writes the FP32 factors."""

    def __init__(self, adapters):
        params = [p for layer in adapters.values() for p in (layer.A, layer.B)]
        self.flat = [p.detach().view(-1) for p in params]   # aliases, so in-place updates are seen
        self.full = torch.empty(sum(p.numel() for p in params), device=params[0].device)
        self.low = torch.empty_like(self.full, dtype=torch.bfloat16)
        views = iter(self.low.split([p.numel() for p in params]))
        for layer in adapters.values():
            for name, p in (("A_low", layer.A), ("B_low", layer.B)):
                layer.register_buffer(name, next(views).view(p.shape), persistent=False)
        self.refresh()

    @torch.no_grad()
    def refresh(self, *_):
        torch.cat(self.flat, out=self.full)
        self.low.copy_(self.full)


def install(adapters, enabled=True, *, tiles=False, split=False, shadow=None):
    """shadow is a Shadow for these adapters. Register its refresh as an optimizer step post hook."""
    if shadow is not None:
        shadow.refresh()
    for layer in adapters.values():
        layer.fuse_ab = enabled
        layer.ab_tiles = tiles
        layer.ab_split = split
        layer.ab_shadow = shadow is not None
