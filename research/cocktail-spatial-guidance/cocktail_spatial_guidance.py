"""Cocktail arithmetic and Solstice cross-attention checks on synthetic CPU inputs."""

import os
import sys

import torch
from torch.nn import functional as F

from cocktail_decoder import Branch, Control, SolsticeGenerator


def peak(t):
    assert torch.isfinite(t).all()
    return float(t.abs().max())


def arithmetic():
    # Hu Eq. 6 as printed: the mask terms are outside exp and Z stays unedited.
    logits = torch.zeros(2, dtype=torch.float64)
    a = logits.softmax(-1)
    w = 4 * torch.log1p(torch.tensor(1.0, dtype=a.dtype)) * a.max()  # Eq. 7 fixture only
    bias = torch.tensor([0.0, -1.0], dtype=a.dtype) * w
    literal = (logits.exp() + bias) / logits.exp().sum()
    shifted = ((logits + 2).exp() + bias) / (logits + 2).exp().sum()
    normalized = (logits + bias).softmax(-1)
    assert literal[1] < 0 < shifted[1] and literal.sum() < 1
    assert normalized.min() > 0 and torch.allclose(normalized.sum(), a.sum())
    # Eq. 8 replaces (not adds to) the selected column, using the branch probability.
    donor = torch.tensor([0.2, 0.8], dtype=a.dtype)
    swap = literal.clone()
    swap[1] = donor[1]
    assert torch.equal(swap, torch.stack([a[0], donor[1]])) and swap.sum() > 1
    # Eq. 2 at a single pixel; population stats, no epsilon needed for this input.
    x = torch.tensor([2.0, 4.0])
    z = (x - x.mean()) / x.std(correction=0)
    zero = torch.zeros_like(x)
    y = (1 + zero) * z + zero
    assert torch.equal(y, torch.tensor([-1.0, 1.0])) and not torch.equal(y, x)
    assert torch.equal(x + zero * y, x)
    print(
        "PASS printed arithmetic: literal",
        literal.tolist(),
        "shifted",
        shifted.tolist(),
        "logit alternative",
        normalized.tolist(),
        "swap sum",
        float(swap.sum()),
        "zero affine",
        y.tolist(),
    )


def area(mask, side):
    assert mask.shape == (32, 32) and side in (8, 16, 32)
    return F.avg_pool2d(mask[None, None], 32 // side).flatten()


def registration(marker):
    for side in (32, 16, 8):
        stride = 32 // side
        idx = (7 // stride) * side + 19 // stride
        grid = area(marker, side)
        assert grid.nonzero().flatten().tolist() == [idx] and grid[idx] == 1 / stride**2
        assert torch.equal(area(marker.flip(1), side), grid.view(side, side).flip(1).flatten())
        assert not torch.equal(area(marker.T, side), grid)
        assert not torch.equal(area(marker.roll(1, 1), side), grid)
        assert torch.equal(area(marker.roll(-1, 1), side), grid) == (side != 32)
        print("PASS registration:", side, "index", idx, "coverage", float(grid[idx]))


class Edit:
    """Instrument one CrossAttention instance. Keep native SDPA and add only the projected delta."""

    def __init__(self, side, region, mode="bias", source=None):
        self.side, self.region, self.mode, self.source = side, region, mode, source
        self.calls = 0
        self.error = 0.0

    def __call__(self, m, args, kwargs, output):
        self.calls += 1
        x, ctx, valid = args
        b, n, d = x.shape
        assert n == self.side**2 and valid[:, 0].all() and valid.dtype == torch.bool
        assert kwargs.get("kv") is None
        q = m.q_norm(m.q(x).view(b, n, m.heads, m.hd).transpose(1, 2))
        k, v = m.project_kv(ctx)
        logits = (q @ k.transpose(-2, -1) / m.hd**0.5).masked_fill(~valid[:, None, None], -torch.inf)
        a = logits.softmax(-1)

        def project(weights):
            return m.proj((weights @ v).transpose(1, 2).reshape(b, n, d))

        self.error = max(self.error, peak(project(a) - output))
        assert self.error < 1e-5
        if self.calls != 1:  # tied block: perturb first visit only
            return None
        self.weights = a
        self.valid = valid
        if self.mode == "capture":
            return None
        if self.mode == "swap":
            assert self.source.calls == 1 and self.source.weights.shape == a.shape
            assert torch.equal(self.source.valid, valid)
            edited = a.clone()
            edited[..., 2] = self.source.weights[..., 2]
        else:
            bias = torch.zeros_like(logits)
            bias[..., 2] = area(self.region, self.side)
            edited = (logits + bias).softmax(-1)
            torch.testing.assert_close(edited.sum(-1), torch.ones_like(edited[..., 0]))
        assert not edited.masked_select(~valid[:, None, None]).count_nonzero()
        self.mass_error = peak(edited.sum(-1) - 1)
        self.delta = project(edited - a)
        result = output + self.delta
        torch.testing.assert_close(result, project(edited), atol=1e-5, rtol=1e-5)
        return result


def emit(label, ref, changed, probe, live, t):
    v0, h0 = ref
    v1, h1 = changed
    dv, dh = v1 - v0, h1 - h0
    scale = t.clamp(min=0.05)[:, None, None, None]
    torch.testing.assert_close(scale * dv, -dh, atol=2e-6, rtol=1e-5)
    for a in (dv, dh):
        assert [peak(row) > 0 for row in a] == [live, live, False, False]
    print(
        f"PASS {label}: visits={probe.calls} pre_gate={peak(probe.delta):.7g} "
        f"dD={peak(dh):.7g} dv={peak(dv):.7g} row_mass_error={probe.mass_error:.3g} "
        f"native_error={probe.error:.3g}"
    )


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(18)
    print("Python", sys.version.split()[0], "torch", torch.__version__, "CPU, threads", torch.get_num_threads())
    arithmetic()
    marker = torch.zeros(32, 32)
    marker[7, 19] = 1
    registration(marker)
    # Public 32 px constructor with smaller widths, head counts and text length.
    base = SolsticeGenerator(
        text_dim=16,
        pool_dim=16,
        text_tokens=5,
        text_norm=True,
        cond_dim=16,
        outer_blocks=4,
        core_blocks=8,
        outer_dim=16,
        core_dim=24,
        outer_heads=2,
        core_heads=3,
        outer_hidden=32,
        core_hidden=48,
        stem=8,
        channels=4,
        phase_up=False,
        ada_rank=0,
        guidance=False,
        pred="x0",
        self_cond=True,
        pix_blocks=2,
        core_loops=3,
        pix_heads=1,
        pix_hidden=16,
        dec_loops=2,
    ).eval()
    branch = Branch(base).eval()
    assert all(peak(b.cross_gate) == 0 for b in base.dit_blocks())
    assert not base.out_conv.weight.count_nonzero() and not base.out_conv.bias.count_nonzero()
    links = [branch.link_32, branch.link_16, branch.link_8]
    for link in links:
        link.weight.zero_()
        link.bias.zero_()
    x = torch.randn(4, 4, 32, 32)
    t = torch.tensor([0.5, 0.02, 0.5, 0.5])
    pool, tokens = torch.randn(4, 16), torch.randn(4, 5, 16)
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 0], [1, 1, 0, 1, 0], [0] * 5], dtype=torch.bool)
    outputs = []
    head_hook = base.out_conv.register_forward_hook(lambda m, args, out: outputs.append(out))

    def forward(site=None, edit=None, text=tokens):
        hook = site.cross_attn.register_forward_hook(edit, with_kwargs=True) if site is not None else None
        try:
            v = base(x, t, pool, text, mask)
            h = outputs.pop()
            assert torch.equal(v, (x - h) / t.clamp(min=0.05)[:, None, None, None])
            return v, h
        finally:
            if hook:
                hook.remove()

    dec = base.outer_decoder[0]
    dec.cross_gate.fill_(1)
    p = Edit(16, marker)
    emit("zero head/open decoder", forward(), forward(dec, p), p, False, t)
    assert peak(p.delta) > 0
    dec.cross_gate.zero_()
    torch.nn.init.xavier_uniform_(base.out_conv.weight)
    native = forward()
    assert torch.equal(native[0], forward(text=tokens.roll(1, 1))[0])
    # One gate at a time. The rest of the DiT modulation stays at its zero start.
    sites = [
        ("encoder", base.outer_encoder[0], 16, 1),
        ("core", base.bottleneck[0], 8, 3),
        ("decoder", dec, 16, 2),
        ("pixel", base.pix_blocks[0], 32, 1),
    ]
    for name, site, side, visits in sites:
        for gate in (0, 1):
            site.cross_gate.fill_(gate)
            ref = forward()
            p = Edit(side, marker)
            changed = forward(site, p)
            assert p.calls == visits
            expected = area(marker, side).bool()
            assert torch.equal(p.delta[:2].abs().sum(-1) > 0, expected.expand(2, -1))
            assert not p.delta[2:].count_nonzero()
            emit(f"{name} gate={gate}", ref, changed, p, bool(gate), t)
        undo = Edit(side, marker * 0)
        assert torch.equal(forward(site, undo)[0], ref[0]) and peak(undo.delta) == 0
        shifted = Edit(side, marker.roll(1, 1))
        wrong = forward(site, shifted)
        assert not torch.equal(wrong[0], changed[0])
        assert torch.equal(shifted.delta[0].abs().sum(-1) > 0, area(marker.roll(1, 1), side).bool())
        # An edit at one query isn't a final-pixel constraint.
        off = (changed[0] - ref[0])[0, :, marker == 0]
        assert peak(off) > 0
        print(f"PASS {name} empty region / wrong registration; off-marker peak={peak(off):.7g}")
        site.cross_gate.zero_()

    # The public control computes branch features before the backbone, then clears them.
    c = Control(base, branch)
    maps = torch.zeros(4, 3, 32, 32)
    maps[:, 0] = marker
    c.map = maps
    enc, copied = base.outer_encoder[0], branch.outer_encoder[0]
    try:
        for opened in (False, True):
            if opened:
                torch.nn.init.dirac_(branch.link_16.weight)
            for gate in (0, 1):
                copied.cross_gate.fill_(gate)
                p = Edit(16, marker)
                emit(
                    f"branch gate={gate} link16={int(opened)}",
                    forward(),
                    forward(copied, p),
                    p,
                    opened and bool(gate),
                    t,
                )
                assert p.calls == 1 and peak(p.delta) > 0 and c.features is None
        c.strength = 0.0
        p = Edit(16, marker)
        assert torch.equal(native[0], forward(copied, p)[0]) and not p.calls
        c.strength, c.map = 1.0, None
        assert torch.equal(native[0], forward(copied, p)[0]) and not p.calls
        print("PASS omitted map and strength zero: branch not called")
        c.map = maps
        branch.link_16.weight.zero_()
        copied.cross_gate.zero_()
        # Only the matching encoder has a literal homolog. Transfer one complete column.
        for gate in (0, 1):
            enc.cross_gate.fill_(gate)
            donor = Edit(16, marker, "capture")
            swap = Edit(16, marker, "swap", donor)
            ref = forward()
            handle = copied.cross_attn.register_forward_hook(donor, with_kwargs=True)
            try:
                changed = forward(enc, swap)
            finally:
                handle.remove()
            assert peak(swap.delta) > 0 and swap.mass_error > 1e-5
            emit(f"column transfer gate={gate} links=0", ref, changed, swap, bool(gate), t)
        # Neutralize the reader: copied first-layer attention must now match exactly.
        branch.read_map[-1].weight.zero_()
        branch.read_map[-1].bias.zero_()
        donor = Edit(16, marker, "capture")
        swap = Edit(16, marker, "swap", donor)
        handle = copied.cross_attn.register_forward_hook(donor, with_kwargs=True)
        try:
            changed = forward(enc, swap)
        finally:
            handle.remove()
        assert torch.equal(swap.weights, donor.weights)
        emit("identical donor", ref, changed, swap, False, t)
    finally:
        c.remove()
        head_hook.remove()
    print("PASS all checks")


if __name__ == "__main__":
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError('Require assertions and CUDA_VISIBLE_DEVICES=""')
    run()
