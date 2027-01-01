"""First-order Triton fusions for the frozen Solstice teacher. Imported only on request."""

import os

import torch
import triton
import triton.language as tl

_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def _norm(
    X,
    C,
    S,
    DY,
    OUT,
    rows,
    N,
    SXB,
    SXN,
    SXD,
    SCB,
    SSB,
    EPS: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    BACK: tl.constexpr,
):
    # X may be the transposed output of a convolution. C/S are slices of [B,6*D].
    row = tl.program_id(0)
    b = row // N
    col = tl.arange(0, BLOCK)
    ok = col < D
    raw = tl.load(X + b * SXB + (row % N) * SXN + col * SXD, ok, other=0.0)
    x = raw.to(tl.float32)
    c = tl.load(C + b * SCB + col, ok, other=0.0)
    factor = (c.to(tl.float32) + 1.0).to(c.dtype).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    if BACK:
        dy = tl.load(DY + row * D + col, ok, other=0.0).to(tl.float32)
        dz = (dy * factor).to(raw.dtype).to(tl.float32)
        proj = tl.sum(dz * x, 0) * (-0.5 * inv * inv * inv) / D
        y = (dz * inv).to(raw.dtype).to(tl.float32) + (2.0 * x * proj).to(raw.dtype).to(tl.float32)
    else:
        shift = tl.load(S + b * SSB + col, ok, other=0.0).to(tl.float32)
        z = (x * inv).to(raw.dtype).to(tl.float32)
        y = (z * factor).to(raw.dtype).to(tl.float32) + shift
    tl.store(OUT + row * D + col, y, ok)


@triton.jit
def _rope(x, co, si, j, D: tl.constexpr, INVERSE: tl.constexpr):
    # [row-real, row-imag, col-real, col-imag]. Each pair differs in bit D/4.
    other = tl.gather(x, j ^ (D // 4), axis=1)
    neg = (j & (D // 4)) == 0
    if INVERSE:
        neg = ~neg
    return x * co + tl.where(neg, -other, other) * si


@triton.jit
def _qk(
    X,
    QW,
    KW,
    CR,
    SR,
    CC,
    SC,
    DY,
    OUT,
    total,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    R: tl.constexpr,
    BACK: tl.constexpr,
):
    # A row is one head within a token. Q,K,V are packed [B,N,3,H,D].
    row = tl.program_id(0) * R + tl.arange(0, R)
    j = tl.arange(0, D)
    jj = tl.broadcast_to(j[None, :], (R, D))
    ok = row[:, None] < total
    off = ((row // H) * (3 * H) + row % H)[:, None] * D + j[None, :]
    table = ((row // H) % N)[:, None] * (D // 4) + j[None, :] % (D // 4)
    co = tl.where(jj < D // 2, tl.load(CR + table), tl.load(CC + table)).to(tl.float32)
    si = tl.where(jj < D // 2, tl.load(SR + table), tl.load(SC + table)).to(tl.float32)
    for side in tl.static_range(2):
        pos = off + side * H * D
        raw = tl.load(X + pos, ok, other=0.0)
        x = raw.to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
        if side == 0:
            w = tl.load(QW + j).to(tl.float32)
        else:
            w = tl.load(KW + j).to(tl.float32)
        if BACK:
            dy = tl.load(DY + pos, ok, other=0.0).to(tl.float32)
            du = _rope(dy, co, si, jj, D, True)
            dz = (du * w[None, :]).to(raw.dtype).to(tl.float32)
            proj = tl.sum(dz * x, 1) * (-0.5 * inv * inv * inv) / D
            y = (dz * inv[:, None]).to(raw.dtype).to(tl.float32) + (2.0 * x * proj[:, None]).to(raw.dtype).to(
                tl.float32
            )
        else:
            z = (x * inv[:, None]).to(raw.dtype).to(tl.float32)
            y = _rope(z * w[None, :], co, si, jj, D, False)
        tl.store(OUT + pos, y, ok)
    vpos = off + 2 * H * D
    if BACK:
        val = tl.load(DY + vpos, ok, other=0.0)
    else:
        val = tl.load(X + vpos, ok, other=0.0)
    tl.store(OUT + vpos, val, ok)


@triton.jit
def _gate(X, DY, OUT, size, HID: tl.constexpr, BLOCK: tl.constexpr, BACK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < size
    pos = (i // HID) * (2 * HID) + i % HID
    raw = tl.load(X + pos, ok, other=0.0)
    a = raw.to(tl.float32)
    b = tl.load(X + pos + HID, ok, other=0.0).to(tl.float32)
    sig = tl.sigmoid(a)
    silu = (a * sig).to(raw.dtype).to(tl.float32)
    if BACK:
        grad = tl.load(DY + i, ok, other=0.0).to(tl.float32)
        da = (grad * b).to(raw.dtype).to(tl.float32)
        tl.store(OUT + pos, da * sig * (1.0 + a * (1.0 - sig)), ok)
        tl.store(OUT + pos + HID, grad * silu, ok)
    else:
        tl.store(OUT + i, silu * b, ok)


def _run_norm(x, c, s, eps, grad=None):
    b, n, d = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _norm[(b * n,)](
        x,
        c,
        s,
        x if grad is None else grad.contiguous(),
        out,
        b * n,
        n,
        *x.stride(),
        c.stride(0),
        s.stride(0),
        eps,
        d,
        triton.next_power_of_2(d),
        grad is not None,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def _run_qk(x, qw, kw, cr, sr, cc, sc, h, eps, grad=None):
    b, n, width = x.shape
    d = width // (3 * h)
    out = torch.empty_like(x)
    r = 8
    _qk[(triton.cdiv(b * n * h, r),)](
        x,
        qw,
        kw,
        cr,
        sr,
        cc,
        sc,
        x if grad is None else grad.contiguous(),
        out,
        b * n * h,
        n,
        h,
        d,
        eps,
        r,
        grad is not None,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def _run_gate(x, grad=None):
    hid = x.shape[-1] // 2
    size = x.numel() // 2
    out = torch.empty_like(x) if grad is not None else x.new_empty((*x.shape[:-1], hid))
    _gate[(triton.cdiv(size, 512),)](
        x,
        x if grad is None else grad.contiguous(),
        out,
        size,
        hid,
        512,
        grad is not None,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, s, eps):
        ctx.save_for_backward(x, c, s)
        ctx.eps = eps
        return _run_norm(x, c, s, eps)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        return _run_norm(*ctx.saved_tensors, ctx.eps, grad), None, None, None


class _QK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, qw, kw, cr, sr, cc, sc, h, eps):
        ctx.save_for_backward(x, qw, kw, cr, sr, cc, sc)
        ctx.h, ctx.eps = h, eps
        return _run_qk(x, qw, kw, cr, sr, cc, sc, h, eps)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        return (_run_qk(*ctx.saved_tensors, ctx.h, ctx.eps, grad),) + (None,) * 8


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _run_gate(x)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        return _run_gate(ctx.saved_tensors[0], grad)


def _supported(x):
    return (x.is_cuda or (_INTERPRET and x.device.type == "cpu")) and x.dtype in (
        torch.float32,
        torch.bfloat16,
    )


def modulated(x, c, s, norm):
    if (
        _supported(x)
        and x.ndim == 3
        and x.shape[-1] <= 2048
        and c.shape == s.shape == (x.shape[0], 1, x.shape[-1])
        and not (c.requires_grad or s.requires_grad)
        and norm.weight is None
        and c.stride(-1) == s.stride(-1) == 1
        and c.dtype == s.dtype
        and (c.dtype == x.dtype or (c.dtype == torch.bfloat16 and x.dtype == torch.float32))
    ):
        return _Norm.apply(x, c, s, norm.eps)
    return norm(x) * (1 + c) + s


def qk(x, attn, rope):
    b, n, width = x.shape
    h, d = attn.heads, attn.hd
    w = (attn.q_norm.weight, attn.k_norm.weight)
    tables = (rope.cos_row, rope.sin_row, rope.cos_col, rope.sin_col)
    if (
        _supported(x)
        and x.is_contiguous()
        and d in (8, 16, 32, 64, 128)
        and width == 3 * h * d
        and attn.q_norm.eps == attn.k_norm.eps
        and all(
            t is not None
            and t.dtype == torch.float32
            and t.is_contiguous()
            and not t.requires_grad
            and t.device == x.device
            for t in (*w, *tables)
        )
        and all(t.shape == (n, d // 4) for t in tables)
        and all(t.shape == (d,) for t in w)
        and (
            x.dtype == torch.float32
            or (
                torch.is_autocast_enabled(x.device.type)
                and torch.get_autocast_dtype(x.device.type) == x.dtype
            )
        )
    ):
        y = _QK.apply(x, *w, *tables, h, attn.q_norm.eps)
        return y.view(b, n, 3, h, d).permute(2, 0, 3, 1, 4).unbind(0)
    q, k, v = x.view(b, n, 3, h, d).permute(2, 0, 3, 1, 4).unbind(0)
    q, k = rope(attn.q_norm(q), attn.k_norm(k))
    return q, k, v


def gate(x):
    if _supported(x) and x.is_contiguous() and x.shape[-1] % 2 == 0:
        return _Gate.apply(x)
    a, b = x.chunk(2, -1)
    return torch.nn.functional.silu(a) * b


def install(model, mode):
    names = {"qk", "norm", "gate"}
    if isinstance(mode, str):
        mode = names if mode == "all" else () if mode == "off" else (mode,)
    if not names.issuperset(mode):
        raise ValueError(mode)
    for block in model.dit_blocks():
        block.self_attn.triton_qk = "qk" in mode
        block.triton_norm = "norm" in mode
        block.mlp.triton_gate = "gate" in mode
