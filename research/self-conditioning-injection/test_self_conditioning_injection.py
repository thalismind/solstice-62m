"""research/self-conditioning-injection on the CPU with a tiny model: nothing injected is the ordinary sampler, a full injection is the one generate.py has, and the measurements count what they say. No downloads, no GPU.

    python -m pytest research/self-conditioning-injection/test_self_conditioning_injection.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/self-conditioning-injection")]
import compare_injection as C  # noqa: E402
import generate as G  # noqa: E402
import injection as I  # noqa: E402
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


def sprite():
    x = torch.zeros(1, 4, 32, 32)
    x[:, 3] = -1
    x[:, :, 8:24, 8:24] = -1       # black
    x[:, 3, 8:24, 8:24] = 1
    x[:, 0, 9:23, 9:23] = 1        # red inside a dark outline
    return x


def run(backend, **settings):
    c, u = conditions(2)
    return G.sample(I.Injected(backend, u, sprite().expand(2, -1, -1, -1), **settings), c, u, 4, 4.0, 5, "heun", 2)


def test_nothing_injected_is_the_ordinary_sampler():
    backend = Backend()
    want = ordinary(backend)
    assert torch.allclose(run(backend, amount=0, steps=4), want, atol=1e-3)
    assert torch.allclose(run(backend, amount=1, steps=0), want, atol=1e-3)
    assert not torch.allclose(run(backend, amount=1, steps=1), want, atol=1e-2)


def test_a_full_injection_is_the_reference_of_generate():
    backend, (c, u) = Backend(), conditions(2)
    want = G.sample(backend, c, u, 4, 4.0, 5, "heun", 2, reference=sprite(), reference_until=0)
    assert torch.allclose(run(backend, amount=1, steps=4), want, atol=1e-3)


def test_measurements():
    x = sprite()
    half = x.clone()
    half[:, 3, :, 16:] = -1
    assert I.overlap(x, x).item() == 1 and I.overlap(half, x).item() == pytest.approx(0.5)
    assert I.dark_edge(x).item() == 1
    pale = x.clone()
    pale[:, :3] = 1
    assert I.dark_edge(pale).item() == 0


def test_every_method_draws(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(G.solstice_hub, "checkpoint", str)
    blocks = C.main(["owl", "cat", "--seeds", "2", "--device", "cpu", "--out", str(tmp_path / "sheet.png")])
    assert (tmp_path / "sheet.png").is_file() and len(blocks) == 2
    assert all(list(b) == list(C.METHODS) and all(x.shape == (4, 4, 32, 32) for x in b.values()) for b in blocks.values())
    assert set(json.loads((tmp_path / "sheet.json").read_text())["blue slime"]) == set(C.METHODS)
    G.to_images(sprite())[0].save(tmp_path / "s.png")
    alone = C.main(["owl", "--other", "", "--source", str(tmp_path / "s.png"), "--seeds", "1", "--methods", "1-15",
                    "--device", "cpu", "--out", str(tmp_path / "one.png")])
    assert list(alone) == ["the prompt"]
    assert np.asarray(G.to_image(C.tidy(sprite()))).any()
