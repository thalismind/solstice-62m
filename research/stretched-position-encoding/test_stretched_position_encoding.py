"""research/stretched-position-encoding on the CPU with a toy model: a 32x32 canvas is exactly the ordinary model and sampler,
patches of one plain field join without a trace, the noise stays noise, and every method draws. No downloads, no GPU.

    python -m pytest research/stretched-position-encoding/test_stretched_position_encoding.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "research/stretched-position-encoding"),
                str(ROOT / "research/factorized-diffusion")]
import canvas as C  # noqa: E402
import draw as D  # noqa: E402
import enlarge as L  # noqa: E402
import generate as G  # noqa: E402
from test_factorized_diffusion import Backend, Encoder  # noqa: E402


@pytest.mark.parametrize("how", ["extended", "stretched"])
def test_a_32px_canvas_is_the_ordinary_sampler(how):
    backend = Backend()
    c, u = Encoder().encode_many(["owl", "cat"])
    want = G.sample(backend, c, u, 4, 4.0, 5, "heun", 2)
    got, _ = C.sample(backend, C.Whole(backend, how), c, tuple(v.expand(2, *v.shape[1:]) for v in u),
                      D.noise([5, 6], 32, backend.device))
    assert torch.allclose(got, want, atol=1e-5)


def test_positions():
    assert C.positions(24, 16, "extended").tolist() == list(range(24))
    p = C.positions(24, 16, "stretched")
    assert np.allclose(np.diff(p), 2 / 3) and p[0] == pytest.approx(-1 / 6) and p[-1] == pytest.approx(15 + 1 / 6)


@pytest.mark.parametrize("fade", [True, False])
def test_patches_join(fade):
    class Echo:
        def call(self, x, t, condition, guidance, sc=None):
            assert x.shape[-1] == 32
            return x
    x = torch.randn(2, 4, 48, 48)
    assert torch.allclose(C.Patches(Echo(), fade).call(x, 0.5, None, 4.0), x, atol=1e-5)


def test_finer_noise_is_still_noise():
    g = torch.Generator().manual_seed(0)
    small = torch.randn(64, 4, 32, 32, generator=g)
    big = C.finer_noise(small, torch.randn(64, 4, 96, 96, generator=g))
    assert big.shape[-1] == 48 and big.std().item() == pytest.approx(1, abs=0.01)
    for a, b in ((big[..., 1:], big[..., :-1]), (big[..., 1:, :], big[..., :-1, :])):
        assert abs((a * b).mean().item()) < 0.01


def test_enlarge():
    sprite = np.zeros((32, 32, 4), np.uint8)
    sprite[8:24, 8:24] = (200, 40, 40, 255)
    sprite[12:20, 12:20] = (40, 40, 200, 255)
    big = L.enlarge(sprite)
    want = np.zeros((48, 48, 4), np.uint8)
    want[12:36, 12:36] = (200, 40, 40, 255)
    want[18:30, 18:30] = (40, 40, 200, 255)
    assert (big != want).any(-1).sum() <= 8   # Scale3x may round the corners
    assert {tuple(c) for c in big.reshape(-1, 4)} <= {tuple(c) for c in sprite.reshape(-1, 4)}
    assert not L.enlarge(np.zeros_like(sprite)).any()


def test_every_method_draws(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(G.solstice_hub, "checkpoint", str)
    rows = D.main(["owl", "--seeds", "2", "--device", "cpu", "--out", str(tmp_path / "sheet.png")])
    assert (tmp_path / "sheet.png").is_file() and list(rows) == list(D.METHODS)
    assert all(x.shape == (2, 4, 32 if name == "sprite" else 48, 32 if name == "sprite" else 48) and x.isfinite().all()
               for name, x in rows.items())
    with pytest.raises(SystemExit):
        D.main(["owl", "--level", "1.5", "--out", str(tmp_path / "x.png")])
