"""research/topological-guidance on the CPU with a tiny model: the barcode agrees with counting by hand, the loss is the paper's,
the guide moves a count the right way, and the command draws a sheet. No downloads, no GPU.

    python -m pytest research/topological-guidance/test_topological_guidance.py -q
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE)]
from model import SolsticeGenerator  # noqa: E402


def load(name):
    """Our own file, also when another page's file of the same name is loaded already."""
    spec = importlib.util.spec_from_file_location(f"topological_guidance_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import topology as T  # noqa: E402
D = load("draw")


class Backend:
    """A tiny untrained Turbo with random weights."""
    guided, self_cond, sampler, steps = True, False, "euler", 5

    def __init__(self, *_, **__):
        self.device = torch.device("cpu")
        torch.manual_seed(0)
        self.model = SolsticeGenerator(text_dim=8, pool_dim=8, cond_dim=16, outer_blocks=1, core_blocks=1, outer_dim=16,
                                       core_dim=16, outer_heads=2, core_heads=2, outer_hidden=16, core_hidden=16, stem=8,
                                       pred="x0", guidance=True).eval().requires_grad_(False)
        with torch.no_grad():
            for p in self.model.parameters():
                p.add_(0.1 * torch.randn_like(p))

    def call(self, x, t, condition, guidance, sc=None):
        tokens, mask, pool = condition
        return self.model(x, torch.full((len(x),), t), pool, tokens, mask, torch.full((len(x),), guidance))


class Encoder:
    def __init__(self, *_, **__):
        pass

    def encode_many(self, prompts):
        n, g = len(prompts), torch.Generator().manual_seed(1)
        rows = lambda k: (torch.randn(k, 4, 8, generator=g), torch.ones(k, 4, dtype=torch.bool), torch.randn(k, 8, generator=g))  # noqa: E731
        return rows(n), rows(1)


def ring(gap=0.0):
    a = np.zeros((12, 12))
    a[2:10, 2:10] = 1
    a[4:8, 4:8] = 0
    a[2:4, 5] = a[2:4, 6] = 1 - gap
    return a


def test_barcode_agrees_with_counting():
    rng = np.random.default_rng(0)
    for k in range(60):
        a = rng.random((9, 11))
        a = np.round(a, 1) if k % 2 else a
        parts, holes = T.barcode(a)
        v = a.ravel()
        for cut in (0.15, 0.35, 0.55, 0.75):
            n = sum(v[u] > cut and (d < 0 or v[d] <= cut) for _, u, d in parts)
            m = sum(v[u] > cut >= v[d] for _, u, d in holes)
            assert (n, m) == T.count(a > cut)


def test_shapes():
    assert T.count(ring() > 0.5) == (1, 1) and T.count(ring(1.0) > 0.5) == (1, 0)
    parts, holes = T.barcode(ring(0.25))
    assert [round(p[0], 6) for p in parts if p[0] > 0] == [1] and [round(h[0], 6) for h in holes if h[0] > 0] == [0.75]
    two = np.zeros((8, 8), dtype=bool)
    two[1:3, 1:3] = two[3:5, 3:5] = True        # corners touch: one part
    assert T.count(two) == (1, 0)


def test_loss_is_the_papers():
    """Equation 3: 1 - length squared for the bars asked for, length squared for the rest."""
    m = torch.tensor(ring(0.4), dtype=torch.float32)[None]
    assert T.Topology(1, 1).loss(m)[0].item() == pytest.approx(1 - 0.6 ** 2, abs=1e-5)
    assert T.Topology(1, 0).loss(m)[0].item() == pytest.approx(0.6 ** 2, abs=1e-5)
    assert T.Topology(1, 1).loss(torch.tensor(ring(), dtype=torch.float32)[None])[1] == []     # matches: left alone


def test_the_guide_closes_and_cuts():
    x = torch.zeros(1, 4, 12, 12)
    x[:, 3] = torch.tensor(ring(0.6)) * 2 - 1
    closed = T.Topology(1, 1)(x, 0.9)
    assert T.count(x[0, 3] > 0) == (1, 0) and T.count(closed[0, 3] > 0) == (1, 1)
    bar = torch.zeros(1, 4, 12, 12)
    bar[:, 3] = -1
    bar[:, 3, 4:8, 1:11] = 1
    bar[:, 3, 4:8, 5:7] = 0.1                   # weak in the middle
    assert T.count(T.Topology(2, None)(bar, 0.9)[0, 3] > 0)[0] == 2
    assert T.Topology(2, None)(bar, 0.5) is bar


def test_counts_by_colour():
    red, white = (185, 40, 30), (240, 234, 226)
    x = torch.ones(1, 4, 16, 16) * (torch.tensor([*white, 255.0]) / 127.5 - 1).view(1, 4, 1, 1)
    for k in (2, 7, 12):
        x[:, :3, 4:7, k:k + 3] = (torch.tensor(red) / 127.5 - 1).view(1, 3, 1, 1)
    assert T.count(T.Topology(colour=red, ground=white).mask(x)[0] > 0.5) == (3, 0)


def test_through_the_model():
    backend, (c, _) = Backend(), Encoder().encode_many(["x", "y"])
    x = torch.randn(2, 4, 32, 32, generator=torch.Generator().manual_seed(3))
    guide = T.Topology(3, 0)
    model = T.ThroughModel(backend, guide, 0.01)
    plain, pushed = backend.call(x, 0.9, c, 4.0), model.call(x, 0.9, c, 4.0)
    size = (0.9 * (pushed - plain)).pow(2).mean((1, 2, 3)).sqrt()
    assert torch.allclose(size, torch.full((2,), 0.01), atol=1e-4) and model.backward == 1
    assert torch.equal(model.call(x, 0.5, c, 4.0), backend.call(x, 0.5, c, 4.0))


def test_command(tmp_path, monkeypatch):
    monkeypatch.setattr(D.G, "TorchBackend", Backend)
    monkeypatch.setattr(D.G, "TextEncoder", Encoder)
    monkeypatch.setattr(D.G, "solstice_hub", SimpleNamespace(checkpoint=str))
    out = tmp_path / "sheet.png"
    blocks = D.main(["ring", "--parts", "1", "--holes", "1", "--seeds", "2", "--methods", "none", "guided", "direct",
                     "--out", str(out), "--device", "cpu"])
    assert out.is_file() and list(blocks[0][1]) == ["none", "guided", "direct"]
    for bad in (["ring", "--out", str(out)], ["--out", str(out)], ["ring", "--parts", "1", "--colour", "ff0000", "--out", str(out)]):
        with pytest.raises(SystemExit):
            D.main(bad)


def test_readme_numbers_come_from_the_results():
    R = load("table")
    page, data, computed = (HERE / "README.md").read_text(encoding="utf-8"), R.recount(), R.shapes()
    for row in [*R.equal_cost(data), *R.by_prompt(data, computed), *R.coins_apart(R.recount(R.apart)), *R.disagree(data, computed),
                *R.sprite_by_sprite(data, "regular", "guided"), *R.agreement(), R.unsure(), R.marks()]:
        assert row in page, row
    for model, method in computed:
        if method != "none":
            assert list(R.sprite_by_sprite(computed, model, method, R.LAST))[-1].split("|", 2)[2] in page


def test_recount_is_whole():
    """Every prompt with a number has 16 groups of three and two sprites, and "can't tell" is never right."""
    R = load("table")
    data = R.recount()
    for (subject, prompt), a in data["turbo", "none"].items():
        groups = 16 if subject in R.NUMBERS else 8 if subject == "scissors" else 4
        assert a.shape == (groups, 3) and data["turbo", "guided"][subject, prompt].shape == (groups, 2)
    assert len(data["turbo", "none"]) == 23 and len(data["regular", "none"]) == 12
    assert R.number("?j") is None and not R.right("five bronze coins, separate", "?")
    assert R.right("two gold coins, side by side, separate", "2t") and not R.apart("two gold coins, side by side, separate", "2t")
