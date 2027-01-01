"""research/diffedit on the CPU with a toy model: kept pixels come back exactly, a mask over everything is the ordinary
sampler, masks are cut and cleaned as described, and the command draws its sheets. No downloads, no GPU.

    python -m pytest research/diffedit/test_diffedit.py -q
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "research/diffedit")]
import generate as G  # noqa: E402
import diffedit as E  # noqa: E402
from test_train_lora_slider import TOY, toy_model  # noqa: E402

spec = importlib.util.spec_from_file_location("diffedit_draw", ROOT / "research/diffedit/draw.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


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


@pytest.fixture
def scene():
    (tokens, mask, pool), empty = Encoder().encode_many(["a", "b"])
    sprite = torch.zeros(1, 4, 32, 32)
    sprite[:, 3] = -1
    sprite[:, :, 8:24, 8:24] = torch.tensor([0.5, -0.25, 0.1, 1.0])[:, None, None]
    return Backend(), sprite, (tokens[:1], mask[:1], pool[:1]), (tokens[1:], mask[1:], pool[1:]), empty


def test_kept_pixels_come_back(scene):
    backend, sprite, _, new, empty = scene
    mask = torch.zeros(1, 1, 32, 32)
    mask[..., :12, :] = 1
    for settings in ({}, {"strength": 0.85, "keep_outline": True}):
        out = E.redraw(backend, sprite, mask, new, empty, [3], **settings)
        assert torch.equal(out[:, :, 12:], sprite[:, :, 12:]) and not torch.equal(out, sprite)
    assert torch.equal(out[:, 3], sprite[:, 3])    # keep_outline


def test_a_mask_over_everything_is_the_ordinary_sampler(scene):
    backend, sprite, _, new, empty = scene
    out = E.redraw(backend, sprite, torch.ones(1, 1, 32, 32), new, empty, [3], repeats=0)
    want = E.tidy(G.sample(backend, new, empty, 4, 4.0, 3, "heun"))
    assert torch.allclose(out, want, atol=1e-3)


def test_same_prompt_makes_no_difference(scene):
    backend, sprite, old, new, empty = scene
    assert E.difference(backend, sprite, old, old, empty, [0], draws=1).max() == 0
    found = E.difference(backend, sprite, old, new, empty, [0], draws=1)
    assert found.shape == (1, 1, 32, 32) and found.min() >= 0 and abs(float(found.max()) - 1) < 1e-5


def test_masks(scene):
    sprite = scene[1]
    found = torch.zeros(1, 1, 32, 32)
    found[..., 8:14, 8:14] = 1
    found[..., 20, 20] = 1                           # a speck, which the blur takes out
    tight, roomy = E.to_mask(found, sprite, room=0), E.to_mask(found, sprite, room=3)
    assert tight[0, 0, 7:15, 7:15].mean() == 1 and tight.sum() == 64
    assert roomy[0, 0, 4, 10] == 1 and roomy[0, 0, 10, 17] == 0     # room in clear pixels, not in the sprite
    ring = torch.zeros(1, 1, 32, 32)
    ring[..., 5:12, 5:12] = 1
    ring[..., 8, 8] = 0
    assert E.clean(ring).sum() == 49


def test_colours():
    rows = torch.tensor([[1.0, -1, -1, 1], [-1, -1, 1, 1], [1, 1, 1, 1], [-1, -1, -1, 1], [1, -1, -1, -1]])
    sprite = rows.T[None, :, :, None].repeat(1, 1, 1, 2)
    for name, row in (("red", 0), ("blue", 1), ("white", 2), ("black", 3)):
        assert E.of_colour(sprite, name)[0, 0, :, 0].tolist() == [float(i == row) for i in range(5)]


def test_command(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(D.G, "solstice_hub", SimpleNamespace(checkpoint=str, DEFAULT_CHECKPOINT="toy"))
    out = tmp_path / "sheet.png"
    common = ["--out", str(out), "--device", "cpu"]
    files = tmp_path / "swaps.txt", tmp_path / "items.txt"
    files[0].write_text("one | swap | a | b\ntwo | red | a | c\n")
    files[1].write_text("one | a | b | c\n")
    columns = D.main(["--swaps", str(files[0]), *common])
    assert out.is_file() and list(columns)[1:] == ["mask, room 0", "result, room 0", "mask, room 3", "result, room 3"]
    assert columns["result, room 0"][0] is not None and columns["result, room 0"][2] is None     # recolours have one mask
    assert len(D.main(["--items", str(files[1]), *common])) == 3
    D.G.to_image(columns["source"][:1]).save(tmp_path / "source.png")
    again = D.main(["--source", str(tmp_path / "source.png"), "--old", "a", "--new", "b", *common])
    assert torch.allclose(again["source"][0], columns["source"][0], atol=0.01)
    for name in ("swaps.txt", "items.txt"):
        assert all(len(t) == 4 for t in D.read(ROOT / "research/diffedit" / name))
    with pytest.raises(SystemExit):
        D.main(["--old", "a", *common])
