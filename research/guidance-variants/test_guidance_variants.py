"""research/guidance-variants on the CPU with a tiny model: each form reduces to ordinary guidance where it should, and its equation is the paper's. No downloads, no GPU.

    python -m pytest research/guidance-variants/test_guidance_variants.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/guidance-variants")]
import compare_variants as C  # noqa: E402
import generate as G  # noqa: E402
import variants as V  # noqa: E402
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
    model = V.Guided(backend, u, **settings)
    return G.sample(model, c, u, 4, 0, 5, "heun", 2), model.runs


def test_ordinary_guidance_is_the_ordinary_sampler():
    backend = Backend()
    want = ordinary(backend)
    for settings in ({}, dict(weight=lambda t: 4.0)):
        got, runs = run(backend, **settings)
        assert torch.allclose(got, want, atol=1e-3) and runs == 7 + 6


def test_apg_removes_only_the_part_along_the_estimate():
    x0, empty = torch.randn(2, 4, 32, 32), torch.randn(2, 4, 32, 32)
    got, d = V.projected(x0, empty, 7)
    assert torch.allclose(d, x0 - empty)
    for c in (slice(0, 3), slice(3, 4)):
        assert V.dot(got[:, c] - x0[:, c], x0[:, c]).abs().max() < 1e-2   # nothing left along it
        full = (x0 + 6 * d)[:, c]
        rest = full - got[:, c]
        assert torch.allclose(rest, V.dot(rest, x0[:, c]) / V.dot(x0[:, c], x0[:, c]) * x0[:, c], atol=1e-4)
    short, _ = V.projected(x0, empty, 7, limit=1)
    assert (short - x0).flatten(1).norm(dim=1).max() <= 6.001
    _, d = V.projected(x0, empty, 7, momentum=-0.5, before=torch.ones_like(x0))
    assert torch.allclose(d, x0 - empty - 0.5)


def test_zero_star():
    v, e = torch.randn(2, 4, 32, 32), torch.randn(2, 4, 32, 32)
    assert torch.allclose(V.zero_star(v, 3 * v, 4), v, atol=1e-5)           # parallel runs: nothing to add
    got = V.zero_star(v, e, 1)
    assert torch.allclose(got, v, atol=1e-5)
    s = V.dot(v, e) / V.dot(e, e)
    assert V.dot(v - s * e, e).abs().max() < 1e-2                           # the best fit leaves nothing along e


def test_plus_plus_is_the_papers_step():
    x, v, e, lam, t, after = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8), 0.6, 0.5, 0.4
    want = (1 - after) * (x - t * (e + lam * (v - e))) + after * (x + (1 - t) * e)
    got = x + (after - t) * (e + V.plus_plus(lam, t, after) * (v - e))
    assert torch.allclose(got, want, atol=1e-3)


def test_blind_attention_returns_values_and_goes_away():
    backend, (c, _) = Backend(), conditions(1)
    x = torch.randn(1, 4, 32, 32)
    before, graphs, mine = backend.call(x, 0.5, c, 4.0), backend.graphs, {}
    layer = backend.model.bottleneck[0].self_attn
    with V.blind(backend, mine):
        assert backend.graphs is mine and not torch.allclose(backend.call(x, 0.5, c, 4.0), before, atol=1e-4)
        h = torch.randn(1, 64, 16)
        q, k, v = layer.qkv(h).view(1, 64, 3, layer.heads, layer.hd).permute(2, 0, 3, 1, 4)
        alone = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=torch.eye(64, dtype=torch.bool))
        assert torch.allclose(layer.forward(h, None), layer.proj(alone.transpose(1, 2).reshape(1, 64, 16)), atol=1e-5)
    assert backend.graphs is graphs and torch.equal(backend.call(x, 0.5, c, 4.0), before)


def test_a_turbo_model_takes_only_weights():
    backend, seen = Backend(), []
    backend.guided = True
    backend.call = lambda x, t, c, w, sc=None: seen.append(round(w, 3)) or torch.zeros_like(x)
    G.sample(V.Guided(backend, None, weight=lambda t: 2 + 5 * t), *conditions(1), 4, 0, 0, "euler", 1)
    assert seen == [7, 5.75, 4.5, 3.25]
    with pytest.raises(ValueError):
        V.Guided(backend, None, kind="apg")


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
