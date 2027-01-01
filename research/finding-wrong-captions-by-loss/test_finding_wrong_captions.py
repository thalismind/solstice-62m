"""research/finding-wrong-captions-by-loss on the CPU: the loss is the trainer's, the counts are right, and with a model
that knows the sprites the swapped captions come out on top. No downloads, no GPU.

    python -m pytest research/finding-wrong-captions-by-loss/test_finding_wrong_captions.py -q
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("loss", "check", "plant")
sys.path.insert(0, str(ROOT))


@pytest.fixture
def code(monkeypatch):
    """The page's modules. Their names are only importable during these tests."""
    for name in NAMES:
        sys.modules.pop(name, None)
    monkeypatch.syspath_prepend(str(ROOT / "research/finding-wrong-captions-by-loss"))
    import check
    import loss
    import plant
    yield dict(loss=loss, check=check, plant=plant)
    for name in NAMES:
        sys.modules.pop(name, None)


def picture(text):
    """The one sprite a caption stands for: a block of its own colour on a clear canvas."""
    x = torch.full((4, 32, 32), -1.0)
    g = torch.Generator().manual_seed(zlib.crc32(text.encode()))
    x[:3, 8:24, 8:24] = torch.rand(3, 1, 1, generator=g) * 2 - 1
    x[3, 8:24, 8:24] = 1
    return x


class Encoder:
    """A prompt's embedding is the sprite it stands for; the empty prompt gives a grey nothing."""
    def __init__(self, *_):
        pass

    def encode_many(self, prompts):
        rows = torch.stack([picture(p) if p else torch.zeros(4, 32, 32) for p in prompts])
        return (rows, torch.ones(len(rows), 1), rows), (torch.zeros(1, 4, 32, 32), torch.ones(1, 1), torch.zeros(1, 4, 32, 32))


class Backend:
    """A model that always answers with the sprite its prompt stands for."""
    guided, self_cond, sampler, steps = True, False, "euler", 2

    def __init__(self, *_, **__):
        self.device = torch.device("cpu")

    def call(self, x, t, condition, guidance, sc=None):
        return (x - condition[0]) / t


def test_loss_is_the_trainers(code):
    L = code["loss"]
    import train_lora
    x0, names = torch.stack([picture("a"), picture("b")]), ["a.png", "b.png"]

    class Text:
        def get(self, ids):
            return torch.zeros(len(ids), 1, 1), torch.ones(len(ids), 1), torch.zeros(len(ids), 1)

    def model(x, t, *_, **__):
        return 0.3 * x
    backend = type("B", (), dict(device=torch.device("cpu"), call=lambda self, x, t, c, g, sc: 0.3 * x))()
    got = L.losses(backend, x0, names, (torch.zeros(2, 1),))
    want = train_lora.score_images(model, Text(), torch.arange(2), x0, names, L.LEVELS, L.DRAWS, torch.device("cpu"))
    assert got.shape == (2, 4, 2) and np.allclose(got, want, atol=1e-5)


def test_counts(code):
    L = code["loss"]
    right = np.arange(20) / 100
    assert L.auc(right + 1, right) == 1 and L.auc(right - 1, right) == 0
    assert L.auc(right, right) == pytest.approx(0.5)
    some = np.where(np.arange(20) < 5, right + 1, np.nan)
    assert L.auc(some, right) == 1 and L.interval(some, right, 50) == (1, 1)
    assert L.found_in_worst(right + 1, right, 0.05) == 1 and L.found_in_worst(right - 1, right) == 0


def test_wrong_captions(code):
    P = code["plant"]
    captions = (code["loss"].HERE / "captions.txt").read_text().splitlines()
    assert len(captions) == len(set(captions)) == 48
    for kind in P.KINDS:
        new = P.wrong(captions, kind)
        assert all(n != c for n, c in zip(new, captions)) and sum(n is not None for n in new) >= 30
    views = [next(v for v in P.VIEWS if c.endswith(v)) for c in captions]
    assert all(n.endswith(v) for n, v in zip(P.wrong(captions, "near"), views))
    assert P.wrong(["brown horse, side view, facing right"], "side") == ["brown horse, side view, facing left"]


def test_pipeline(code, tmp_path, monkeypatch, capsys):
    C, P = code["check"], code["plant"]
    for module in (C, P):
        monkeypatch.setattr(module.G, "TextEncoder", Encoder)
        monkeypatch.setattr(module.G, "TorchBackend", Backend)
        monkeypatch.setattr(module.solstice_hub, "checkpoint", lambda p: p)
    table = P.main(["--out", str(tmp_path), "--seeds", "1", "--device", "cpu", "--settings"])
    by = json.loads((tmp_path / "settings.json").read_text())["base"]
    assert by["0.6 to 0.9, 2 draws"] == {k.split(", ")[1]: r["auc"] for k, r in table.items()} and len(by) == 6
    assert min(r["auc"] for r in table.values()) > 0.95 and (tmp_path / "sprites.png").exists()
    folder = tmp_path / "mine"
    folder.mkdir()
    names = ["red apple", "blue fish", "green frog", "white cat"]
    for n in names:
        rgba = ((picture(n) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
        Image.fromarray(rgba, "RGBA").save(folder / f"{n}.png")
        (folder / f"{n}.txt").write_text("yellow duck" if n == "green frog" else n)
    capsys.readouterr()
    C.main([str(folder), "--out", str(tmp_path / "list.jsonl"), "--device", "cpu"])
    assert "green frog.png  yellow duck" in capsys.readouterr().out.splitlines()[0]
    assert json.loads((tmp_path / "list.jsonl").read_text().splitlines()[0])["file"] == "green frog.png"
