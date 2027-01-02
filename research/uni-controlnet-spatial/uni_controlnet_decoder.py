"""Synthetic CPU probe of SharedSpatial through the repository's real decoder hooks."""

import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import nn

from uni_controlnet_spatial import SharedSpatial, SpatialMap, pack

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from model import SolsticeGenerator
from solstice_control import Branch, Control

WIDTHS = (8, 16, 24)
SITES = ("fuse_32", "fuse_16", "up_16")  # tuple order, not execution order
ROWS = ("absent", "edge", "rough", "both", "unknown-edge", "unknown-rough", "dropped", "marker")
MODES = {"FP32": torch.float32, "BF16": torch.bfloat16, "FP16": torch.float16, "BF16 autocast": torch.float32}


def mixed(*, requires_grad=False):
    keys = tuple((name, "native") for name in ROWS)
    b = len(keys)
    edge = torch.zeros(b, 3, 32, 32)
    rough = torch.zeros(b, 4, 32, 32)
    edge[-1, 0, 4:8, 12:16] = rough[-1, 0, 4:8, 12:16] = 1
    edge[4] = rough[5] = float("nan")  # pixels declared unknown
    edge[6] = rough[6] = 1
    keep = torch.ones(b, 2, dtype=torch.bool)
    keep[6] = False

    def slot(values, missing, unknown):
        present = torch.ones(b, dtype=torch.bool)
        present[[0, missing]] = False
        valid = torch.ones(b, 1, 32, 32, dtype=torch.bool)
        valid[unknown] = False
        return SpatialMap(keys, values, present, valid)

    edge.requires_grad_(requires_grad)
    rough.requires_grad_(requires_grad)
    return pack(keys, edge=slot(edge, 2, 4), rough=slot(rough, 1, 5), keep=keep), edge, rough


class ProbeBranch(nn.Module):
    def __init__(self, model, site_dtypes):
        super().__init__()
        self.site_dtypes = site_dtypes
        # Expose actual copied features. The only map path should be SharedSpatial.
        self.encoder = Branch(model, channels=11, hidden=8).float()
        nn.init.zeros_(self.encoder.read_map[-1].weight)
        nn.init.zeros_(self.encoder.read_map[-1].bias)
        self.encoder.link_32 = nn.Identity()
        self.encoder.link_16 = nn.Identity()
        self.encoder.link_8 = nn.Identity()
        self.adapter = SharedSpatial(WIDTHS)

    def forward(self, maps, x, t, pool, tokens, mask):
        # Control.run has already matched maps to x. All map values here are binary.
        with torch.autocast("cpu", enabled=False):
            taps = self.encoder(maps.float(), x.float(), t.float(), pool.float(), tokens.float(), mask)
            residuals = self.adapter(maps.float(), taps)
            return tuple(r.to(dtype) for r, dtype in zip(residuals, self.site_dtypes, strict=True))

    @torch.no_grad()
    def open_links(self, levels):
        """Route known flags and values through one shift. Keep the normalized tap and add bias."""
        for p in self.adapter.parameters():
            p.zero_()
        self.adapter.extract[0].weight[0, :, 1, 1] = torch.tensor([1, 0, 0, 1, 1, 2, 0, 0, 0, 4, 4])
        for i in levels:
            level = self.adapter.levels[i]
            level.inner.weight[0, 0, 0, 0] = 1
            level.affine.weight[WIDTHS[i], 0, 0, 0] = 1
            level.link.weight[0, 0, 0, 0] = 1
            level.link.bias[0] = 0.25


def fixture(dtype):
    model = SolsticeGenerator(
        stem=8,
        outer_dim=16,
        core_dim=24,
        outer_heads=2,
        core_heads=3,
        cond_dim=16,
        text_dim=8,
        pool_dim=8,
        text_tokens=3,
        outer_blocks=1,
        core_blocks=1,
        outer_hidden=32,
        core_hidden=48,
    )
    # The constructor zeros the output head. Leave that in place and every
    # decoder edit would appear to have no effect on velocity.
    nn.init.xavier_uniform_(model.out_conv.weight)
    model.eval().requires_grad_(False)

    def repeat(*shape):
        return torch.randn(1, *shape).expand(len(ROWS), *shape).contiguous().to(dtype)

    inputs = (
        repeat(4, 32, 32),
        torch.full((len(ROWS),), 0.5),
        repeat(8),
        repeat(3, 8),
        torch.ones(len(ROWS), 3, dtype=torch.bool),
    )
    return model, inputs


def observe(model, inputs, branch=None, maps=None, strength=0.5):
    """Bracket Control.add with observers: earlier additions can change later inputs."""
    before, after, links = {}, {}, []

    def capture(dest, site):
        def hook(module, args):
            dest[site] = args[0].detach().clone()

        return hook

    with ExitStack() as stack:
        for site in SITES:
            stack.callback(getattr(model, site).register_forward_pre_hook(capture(before, site)).remove)
        if branch is not None:
            control = Control(model, branch)
            stack.callback(control.remove)
            control.map, control.strength = maps, strength
            stack.callback(branch.register_forward_hook(lambda m, a, out: links.extend(out)).remove)
        for site in SITES:
            stack.callback(getattr(model, site).register_forward_pre_hook(capture(after, site)).remove)
        out = model(*inputs)
        if branch is not None:
            assert control.features is None
    return out, before, after, links


@torch.no_grad()
def probe(mode):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(18)
        model, inputs = fixture(MODES[mode])
        with torch.autocast("cpu", torch.bfloat16, enabled=mode == "BF16 autocast"):
            base, sites, _, _ = observe(model.to(MODES[mode]), inputs)
        dtypes = [sites[s].dtype for s in SITES]
        branch = ProbeBranch(model, dtypes).eval()
    maps, _, _ = mixed()
    assert torch.isfinite(base).all() and base.count_nonzero()
    active = [1, 2, 3, 4, 5, 7]
    counts = []
    with torch.autocast("cpu", torch.bfloat16, enabled=mode == "BF16 autocast"):
        for levels in ((), (0,), (1,), (2,), (0, 1, 2)):
            if levels:
                branch.open_links(levels)
            out, before, after, links = observe(model, inputs, branch, maps)
            assert list(before) == list(after) == list(reversed(SITES)) and len(links) == 3
            for i, site in enumerate(SITES):
                x, y, link = before[site], after[site], links[i]
                start = WIDTHS[i] if i < 2 else 0
                assert x.dtype == y.dtype == link.dtype == dtypes[i]
                assert x.shape == y.shape == sites[site].shape and x[:, start:].shape == link.shape
                assert torch.isfinite(link).all() and torch.isfinite(y).all()
                assert torch.equal(y[:, :start], x[:, :start])
                assert torch.equal(y[:, start:], x[:, start:] + 0.5 * link)
                changed = (x != y).flatten(1).any(1).nonzero().flatten().tolist()
                assert changed == (active if i in levels else [])
                assert not link[[0, 6]].count_nonzero()
                if i not in levels:
                    assert not link.count_nonzero()
                # All three pre-add targets are upstream of all other links.
                assert torch.equal(x[:, start:], sites[site][:, start:])
            assert out.dtype == base.dtype and torch.isfinite(out).all()
            changed = (out != base).flatten(1).any(1).nonzero().flatten().tolist()
            assert changed == (active if levels else [])
            counts.append(len(changed))
            if levels:
                for a, b in ((1, 3), (2, 3), (4, 3), (5, 3), (7, 3)):
                    assert not torch.equal(out[a], out[b])
        for disabled, gain in ((None, 0.5), (maps, 0.0)):
            bypass, _, _, links = observe(model, inputs, branch, disabled, gain)
            assert not links and torch.equal(base, bypass)
        assert torch.equal(model(*inputs), base)
    return dtypes, counts, base.float(), out.float()


def report():
    if not __debug__:
        raise RuntimeError("Run without -O so the checks are enabled")
    print(
        "| CPU setting | 32 / 16 / 8 input | Changed rows: initial / 32 / 16 / 8 / all | Max output change | Max gap to FP32 |"
    )
    print("|---|---|---|---:|---:|")
    labels = {torch.float32: "FP32", torch.float16: "FP16", torch.bfloat16: "BF16"}
    for mode in MODES:
        types, counts, base, out = probe(mode)
        if mode == "FP32":
            reference = out
        change = (out - base).abs().max().item()
        gap = (out - reference).abs().max().item()
        print(
            f"| {mode} | {' / '.join(labels[t] for t in types)} | {' / '.join(map(str, counts))} | {change:.4f} | {gap:.4f} |"
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    report()
