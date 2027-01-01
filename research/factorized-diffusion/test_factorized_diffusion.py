"""research/factorized-diffusion on the CPU with a toy model: the guides hold what they say, the two-prompt methods fall
back to the ordinary sampler when both prompts are the same, and the command draws a sheet. No downloads, no GPU.

    python -m pytest research/factorized-diffusion/test_factorized_diffusion.py -q
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "research/factorized-diffusion")]
import edit as E  # noqa: E402
import generate as G  # noqa: E402
import guides as H  # noqa: E402
from test_train_lora_slider import TOY, toy_model  # noqa: E402


def sprite(colour, box=(8, 24)):
    x = torch.zeros(1, 4, 32, 32)
    x[:, 3] = -1
    a, b = box
    x[:, 3, a:b, a:b] = 1
    x[:, :3, a:b, a:b] = -0.9   # a dark outline
    x[:, :3, a + 1:b - 1, a + 1:b - 1] = torch.tensor(colour).view(3, 1, 1)
    return x


class Backend:
    guided, self_cond, steps, sampler, device = False, True, 4, "heun", torch.device("cpu")

    def __init__(self, *_):
        self.model = toy_model()

    def call(self, x, t, condition, guidance, sc=None):
        tokens, mask, pool = condition
        return self.model(x, torch.full((len(x),), t), pool, tokens, mask, sc=sc)


class Encoder:
    def __init__(self, *_):
        pass

    def encode_many(self, prompts):
        c = TOY["constructor"]

        def rows(texts):
            g = [torch.Generator().manual_seed(sum(map(ord, t))) for t in texts]
            return (torch.stack([torch.randn(c["text_tokens"], c["text_dim"], generator=k) for k in g]),
                    torch.ones(len(texts), c["text_tokens"], dtype=torch.bool),
                    torch.stack([torch.randn(c["pool_dim"], generator=k) for k in g]))
        return rows(prompts), rows([""])


def test_recolour_holds_outline_and_shading():
    source, estimate = sprite((-0.6, -0.7, -0.8)), torch.rand(1, 4, 32, 32) * 2 - 1
    out = H.recolour(estimate, source, strength=1, match=False)
    inside = source[:, 3:] > 0
    assert torch.equal(out[:, 3:] > 0, inside) and not out[:, :3][~inside.expand(-1, 3, -1, -1)].any()
    assert torch.allclose(H.brightness(out)[inside], H.brightness(source)[inside], atol=0.2)
    # the colour, what is left after brightness, is the estimate's own
    def colour(x):
        return x[:, :3] - x[:, :3].mean(1, keepdim=True)
    assert torch.allclose(colour(out) * inside, colour(estimate) * inside, atol=1e-5)


def test_recolour_lets_a_dark_sprite_become_bright():
    source, yellow = sprite((-0.7, -0.7, -0.7)), sprite((0.9, 0.8, -0.6))
    inside = source[:, 3:] > 0
    bright = [H.brightness(H.recolour(yellow, source, match=m))[inside].mean() for m in (False, True)]
    assert bright[1] > bright[0] + 0.1


def test_retexture_holds_silhouette_and_dark_edge_only():
    source, estimate = sprite((0.5, 0.5, 0.5)), torch.rand(1, 4, 32, 32) * 2 - 1
    out = H.retexture(estimate, source)
    assert torch.equal(out[:, 3] > 0, source[:, 3] > 0)
    assert torch.equal(out[:, :3, 8, 8:24], source[:, :3, 8, 8:24])
    assert torch.equal(out[:, :3, 9:23, 9:23], estimate[:, :3, 9:23, 9:23])
    pale = source.clone()
    pale[:, :3, 8:24, 8:24] = 0.5   # no dark outline: nothing to keep
    assert torch.equal(H.retexture(estimate, pale)[:, :3, 8:24, 8:24], estimate[:, :3, 8:24, 8:24])


def test_hold_stops_at_t_end():
    hold = H.Hold(H.retexture, sprite((0.5, 0.5, 0.5)))
    x = torch.rand(1, 4, 32, 32)
    assert hold(x, 0.15) is x and not torch.equal(hold(x, 0.2), x)


@pytest.mark.parametrize("task", ["recolour", "retexture"])
def test_same_prompt_twice_is_the_ordinary_sampler(task):
    backend = Backend()
    c, u = Encoder().encode_many(["a", "a"])
    want = G.sample(backend, c, u, 4, 4.0, 0, "heun", 2)
    for other in (H.Split(backend, c, c, task), H.Switch(backend, c, c)):
        assert torch.allclose(G.sample(other, c, u, 4, 4.0, 0, "heun", 2), want, atol=1e-3)   # rounding differs between CPUs


def test_same_shape():
    a = sprite((0.5, 0.5, 0.5))
    overlap, shading = H.same_shape(a, a)
    assert overlap.item() == 1 and shading.item() == pytest.approx(1)
    assert H.same_shape(a, sprite((0.5, 0.5, 0.5), (12, 28)))[0].item() < 0.6


def test_command(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(E.G, "solstice_hub", SimpleNamespace(checkpoint=str, DEFAULT_CHECKPOINT="toy"))
    out = tmp_path / "sheet.png"
    rows = E.main(["recolour", "--old", "owl", "--new", "red owl", "--seeds", "2", "--out", str(out), "--device", "cpu"])
    assert out.is_file() and len(rows) == 5
    G.to_images(sprite((0.5, 0.2, 0.1)))[0].save(tmp_path / "source.png")
    rows = E.main(["retexture", "--source", str(tmp_path / "source.png"), "--new", "ice box", "--seeds", "2",
                   "--out", str(out), "--device", "cpu"])
    assert list(rows) == ["source", "hold the source"]
    for bad in (Image.new("RGBA", (64, 64)), Image.new("RGB", (32, 32))):   # too large; no transparency
        bad.save(tmp_path / "bad.png")
        with pytest.raises(SystemExit):
            E.main(["retexture", "--source", str(tmp_path / "bad.png"), "--new", "x", "--out", str(out),
                    "--device", "cpu"])
