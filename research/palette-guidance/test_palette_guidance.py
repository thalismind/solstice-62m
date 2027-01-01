"""research/palette-guidance on the CPU with a toy model: each method ends where it should, rewriting x equals the
ordinary sampler when the hook changes nothing, and the measurements count what they say. No downloads, no GPU.

    python -m pytest research/palette-guidance/test_palette_guidance.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/palette-guidance")]
import compare_palettes as C  # noqa: E402
import generate as G  # noqa: E402
import palette as P  # noqa: E402
import pulls as L  # noqa: E402

COLOURS = P.parse_palette("#000000,#ff0000,#00ff00,#ffffff")


class Backend:
    """A model that wants one fixed picture, a little different for each prompt and noise level."""
    guided, self_cond, sc_input, sampler, steps = False, True, True, "heun", 6

    def __init__(self, *_, **__):
        self.device = torch.device("cpu")
        self.picture = torch.rand((1, 4, 32, 32), generator=torch.Generator().manual_seed(1)) * 2 - 1

    def call(self, x, t, condition, guidance, sc=None):
        want = self.picture + 0.1 * condition[2].view(-1, 1, 1, 1) + 0.1 * x + (0 if sc is None else 0.1 * sc)
        return (x - want) / max(t, 0.05)


class Encoder:
    def __init__(self, *_, **__):
        pass

    def encode_many(self, prompts):
        def rows(n):
            return torch.zeros(n, 2, 3), torch.ones(n, 2, dtype=torch.bool), torch.arange(n).float().view(n, 1) / n
        return rows(len(prompts)), rows(1)


def conditions(n):
    c, u = Encoder().encode_many(["x"] * n)
    return c, tuple(v.expand(n, *v.shape[1:]) for v in u)


def test_rewriting_x_with_an_empty_hook_is_the_ordinary_sampler():
    class Nothing:
        def __call__(self, x0, t):
            return x0

        def finish(self, x):
            return x
    backend, (c, u) = Backend(), conditions(2)
    want = G.sample(backend, c, u, 6, 4.0, 0, "heun", 2, seeds=[5, 6])
    assert torch.allclose(L.rewrite(backend, c, u, 6, 4.0, [5, 6], Nothing()), want, atol=1e-4)


def test_flat_has_no_slow_start():
    flat, lock = L.Flat(COLOURS, t_start=0.5), P.PaletteHook(COLOURS, t_start=0.5)
    assert [flat.weight(t) for t in (0.6, 0.5, 0.25)] == [0, 1, 1]
    assert [lock.weight(t) for t in (0.6, 0.5, 0.25, 0.0)] == [0, 0, 0.5, 1]


def test_measurements():
    s = np.zeros((32, 32, 4), np.uint8)
    s[4:8, 4:8] = (200, 0, 0, 255)
    s[5, 5] = (0, 0, 200, 255)
    assert L.isolated(s) == pytest.approx(1 / 16) and L.colours(s) == 2
    other = s.copy()
    other[5, 5] = (200, 0, 0, 255)
    other[20, 20] = (1, 1, 1, 255)
    assert L.reshaped(other, s) == pytest.approx(1 / 1024)
    assert L.recoloured(other, s) == pytest.approx(1 / 16)
    assert L.isolated(np.zeros_like(s)) == 0
    assert L.interval([[1, 1], [1, 1]]) == pytest.approx((1, 1, 1))


def test_every_method_draws(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(G.solstice_hub, "checkpoint", str)
    out = C.main(["owl", "cat", "--palette", "#000000,#ff0000,#00ff00,#ffffff", "--device", "cpu",
                  "--out", str(tmp_path / "sheet.png")])
    assert (tmp_path / "sheet.png").is_file() and list(out) == list(C.METHODS)
    assert set(json.loads((tmp_path / "sheet.json").read_text())) == set(C.METHODS)
    allowed = {tuple(c) for c in (COLOURS * 255).int().tolist()}
    for name, sprites in out.items():
        assert sprites.shape == (2, 2, 32, 32, 4)
        if name not in ("plain", "guide", "guide-0.6"):
            assert {tuple(c) for c in sprites[sprites[..., 3] > 0][:, :3].tolist()} <= allowed, name
    assert max(L.colours(s) for row in out["lock-4"] for s in row) <= 4


def test_the_prompts_are_there():
    assert len((ROOT / "research/palette-guidance/prompts.txt").read_text().splitlines()) == 16
