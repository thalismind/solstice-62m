"""research/particle-guidance on the CPU with a toy model: no push is the ordinary sampler, a push lowers the likeness it is
meant to lower and keeps off the edge, EDDY's closed form is right, and the command draws a sheet. No downloads, no GPU.

    python -m pytest research/particle-guidance/test_particle_guidance.py -q
"""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "research/particle-guidance"
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(HERE), str(ROOT / "research/factorized-diffusion")]
import generate as G  # noqa: E402
import particles as P  # noqa: E402
from test_factorized_diffusion import Backend, Encoder  # noqa: E402

spec = importlib.util.spec_from_file_location("particle_draw", HERE / "draw.py")   # two projects have a draw.py
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


def batch(n=6):
    c, u = Encoder().encode_many(["owl"])
    return [tuple(v.expand(n, *v.shape[1:]) for v in z) for z in (c, u)], D.noise(range(n), torch.device("cpu"))


@pytest.mark.parametrize("feature", [None, "outline", "core", "core-inside"])
def test_no_push_is_the_ordinary_sampler(feature):
    backend, ((c, u), noise) = Backend(), batch()
    want = G.sample(backend, tuple(v[:1] for v in c), tuple(v[:1] for v in u), 4, 4.0, 0, "heun", 6)
    got, runs = P.sample(backend, c, u, noise, [P.Push(feature, 0.0)] if feature else [])
    assert torch.allclose(got, want, atol=1e-5) and runs >= 7


@pytest.mark.parametrize("feature", P.ON_X0)
def test_a_push_makes_sprites_less_alike(feature):
    torch.manual_seed(0)
    x0 = 0.3 * torch.randn(8, 4, 32, 32) + torch.randn(1, 4, 32, 32)
    f, channels = P.ON_X0[feature]
    push = P.push_x0(feature, x0)
    _, h = P.kernel(f(x0))

    def alike(x):            # at the old bandwidth: the median rule would rescale the change away
        return torch.exp(-torch.cdist(f(x), f(x)).pow(2) / h).sum()
    assert alike(x0 + 1e-2 * push) < alike(x0)
    assert push[:, channels].pow(2).mean().sqrt() == pytest.approx(1, abs=1e-4)


def test_the_push_keeps_off_the_edge():
    push = P.off_edge(torch.ones(2, 4, 32, 32), 2)
    assert not push[:, 3, :2].any() and not push[:, 3, :, -2:].any() and push[:, 3, 2:30, 2:30].all() and push[:, :3].all()
    assert torch.equal(P.off_edge(-torch.ones(2, 4, 32, 32), 2), -torch.ones(2, 4, 32, 32))   # taking away is allowed


def test_it_stops_after_its_steps():
    p = P.Push(steps=6)
    assert [p.acts(1 - i / 20) for i in range(8)] == [True] * 6 + [False] * 2


def test_eddy_matches_its_definition():
    """Equation 17 with A = v r^T - r v^T, the Hessian and the Laplacian of the kernel written out."""
    torch.manual_seed(1)
    n, t = 3, 0.8
    x, v = (torch.randn(n, 4, 32, 32, dtype=torch.float64) for _ in range(2))
    at = torch.arange(1024).view(32, 32)
    blocks = torch.zeros(64, 4096, dtype=torch.float64)
    for b in range(64):
        r, c = b // 8 * 4, b % 8 * 4
        blocks[b, 3072 + at[r:r + 4, c:c + 4].flatten()] = 0.25
    flat, drift = x.flatten(1), -v.flatten(1)
    score, p = -(flat + (1 - t) * v.flatten(1)) / t, flat @ blocks.T
    _, h = P.kernel(p)
    want = torch.zeros_like(flat)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = p[i] - p[j]
            k = torch.exp(-(d @ d) / h)
            hessian = k * (4 / h ** 2 * torch.outer(d, d) - 2 / h * torch.eye(64, dtype=torch.float64))
            r = blocks.T @ (2 / h * k * d)
            want[i] += drift[j] * (r @ score[i]) - r * (drift[j] @ score[i])
            want[i] += blocks.T @ (hessian @ (blocks @ drift[j])) - hessian.trace() * drift[j]
    assert torch.allclose(P.eddy(x, v, t).flatten(1), want, rtol=1e-9)


def test_coupled_noise():
    z = P.coupled(torch.randn(64, 4, 32, 32, generator=torch.Generator().manual_seed(0)))
    assert z.mean(0).abs().max() < 1e-5 and z.std().item() == pytest.approx(1, abs=0.01)


@pytest.mark.parametrize("feature", P.FEATURES)
def test_every_feature_draws(feature, tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(G.solstice_hub, "checkpoint", lambda name: name)
    rows = D.main(["owl", "--out", str(tmp_path / "a.png"), "--batch", "4", "--feature", feature, "--device", "cpu"])
    assert (tmp_path / "a.png").stat().st_size > 1000
    assert torch.isfinite(rows["pushed apart"]).all() and not torch.equal(rows["plain"], rows["pushed apart"])
