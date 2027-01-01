"""research/autoguidance on the CPU with a tiny model: without the extra term it is the ordinary sampler, the term is the one in the paper, and the weaker model puts everything back. No downloads, no GPU.

    python -m pytest research/autoguidance/test_autoguidance.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/autoguidance")]
import autoguidance as A  # noqa: E402
import compare_autoguidance as C  # noqa: E402
import generate as G  # noqa: E402
from model import SolsticeGenerator  # noqa: E402


class Backend:
    """A tiny untrained Solstice with random weights, so every path of the real model is used."""
    guided, self_cond, sc_input, sampler, steps = False, True, True, "heun", 4

    def __init__(self, *_, **__):
        self.device = torch.device("cpu")
        torch.manual_seed(0)
        self.model = SolsticeGenerator(text_dim=8, pool_dim=8, cond_dim=16, outer_blocks=1, core_blocks=2, outer_dim=16,
                                       core_dim=16, outer_heads=2, core_heads=2, outer_hidden=16, core_hidden=16, stem=8,
                                       pred="x0", self_cond=True, core_loops=2).eval()
        with torch.no_grad():
            for p in self.model.parameters():
                p.add_(0.1 * torch.randn_like(p))
        self.graphs = {}

    @torch.no_grad()
    def call(self, x, t, condition, guidance, sc=None):
        tokens, mask, pool = condition
        return self.model(x, torch.full((len(x),), t), pool, tokens, mask, None, sc=sc)


class Encoder:
    def __init__(self, *_, **__):
        pass

    def encode_many(self, prompts):
        def rows(n, seed):
            g = torch.Generator().manual_seed(seed)
            return torch.randn(n, 4, 8, generator=g), torch.ones(n, 4, dtype=torch.bool), torch.randn(n, 8, generator=g)
        return rows(len(prompts), 1), rows(1, 2)


def conditions(n):
    c, u = Encoder().encode_many(["x"] * n)
    return c, tuple(v.expand(n, *v.shape[1:]) for v in u)


def ordinary(backend, n=2):
    c, u = conditions(n)
    return G.sample(backend, c, u, 4, 4.0, 5, "heun", n)


def run(backend, **settings):
    c, u = conditions(2)
    model = A.Autoguided(backend, u, A.FewerLoops(backend), **settings)
    return G.sample(model, c, u, 4, 4.0, 5, "heun", 2), model.runs


def test_without_the_term_it_is_the_ordinary_sampler():
    backend = Backend()
    want = ordinary(backend)
    got, runs = run(backend, scale=0)
    assert torch.allclose(got, want, atol=1e-3) and runs == 7 + 6
    got, runs = run(backend, scale=1, window=(2, 3))
    assert torch.allclose(got, want, atol=1e-3) and runs == 7 + 6
    got, runs = run(backend, scale=1)
    assert not torch.allclose(got, want, atol=1e-2) and runs == 7 + 6 + 7


def test_the_term_is_the_papers():
    backend, (c, u) = Backend(), conditions(1)
    x, t = torch.randn(1, 4, 32, 32), 0.5
    weak = A.FewerLoops(backend)
    got = A.Autoguided(backend, u, weak, scale=1.5, cfg=False).call(x, t, c, 4.0)
    good, bad = backend.call(x, t, c, 4.0), weak.call(x, t, c, 4.0)
    assert torch.allclose(got, bad + 2.5 * (good - bad), atol=1e-4)   # the paper's form, with weight 1 + scale


def test_fewer_loops_changes_nothing_for_good():
    backend, (c, _) = Backend(), conditions(1)
    x = torch.randn(1, 4, 32, 32)
    before, graphs = backend.call(x, 0.5, c, 4.0), backend.graphs
    weak = A.FewerLoops(backend)
    assert not torch.allclose(weak.call(x, 0.5, c, 4.0), before, atol=1e-3)
    assert backend.model.core_loops == 2 and backend.graphs is graphs and weak.graphs is not graphs
    assert torch.equal(backend.call(x, 0.5, c, 4.0), before)
    with pytest.raises(ValueError):
        A.FewerLoops(backend, 2)


def test_measurements():
    s = np.zeros((1, 2, 32, 32, 4), np.uint8)
    s[:, :, 4:8, 4:8] = (200, 0, 0, 255)
    other = s.copy()
    other[0, 1, 4:8, 8:12] = (200, 0, 0, 255)
    assert C.colours(s[0, 0]) == 1 and C.chroma(s[0, 0]) > 0.1 and C.chroma(np.zeros((32, 32, 4), np.uint8)) == 0
    assert C.variety(s[0]) == 0 and C.variety(other[0]) == pytest.approx(0.5)
    assert C.moved(other[0], s[0]) == pytest.approx(16 / 2048)
    table = C.measure({"a": s, "b": other})
    assert table["a"]["moved"][0] == 0 and table["b"]["d_variety"][0] == pytest.approx(0.5)


def test_every_method_draws(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(G.solstice_hub, "checkpoint", str)
    out = C.main(["owl", "cat", "--seeds", "0-1", "--device", "cpu", "--methods", *C.METHODS,
                  "--out", str(tmp_path / "sheet.png")])
    assert (tmp_path / "sheet.png").is_file() and list(out) == list(C.METHODS)
    assert all(s.shape == (2, 2, 32, 32, 4) for s in out.values())
    saved = json.loads((tmp_path / "sheet.json").read_text())
    assert set(saved["measures"]) == set(saved["runs"]) == set(C.METHODS)
    first = next(iter(out.values()))
    assert all(saved["measures"][k]["moved"][0] == pytest.approx(C.moved(s.reshape(-1, 32, 32, 4),
               first.reshape(-1, 32, 32, 4))) for k, s in out.items())
