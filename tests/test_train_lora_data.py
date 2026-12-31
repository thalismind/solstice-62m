"""train_lora.py data options, on the CPU with a toy model: --reduce-colours (the pack's colour preparation of a PNG
folder, cached) and a pack as --data (its stored pixels as they are, optionally a slice by id). No downloads, no GPU.

    python -m pytest tests/test_train_lora_data.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solstice_colours as C  # noqa: E402
import solstice_data as D  # noqa: E402
import train_lora as T  # noqa: E402
from test_train_lora_slider import FakeTexts, toy_model  # noqa: E402


def noisy_sprite(rng, pink_rim=False):
    """A square in two base colours, every pixel jittered by +-2 (hundreds of near-duplicate colours), with a black
    outline; pink_rim adds a light-pink line outside the outline (what a magenta key leaves)."""
    im = np.zeros((32, 32, 4), np.uint8)
    base = np.where(np.arange(32)[None, :, None] < 16, [200, 60, 40], [40, 90, 200]) * np.ones((32, 1, 1), int)
    im[6:26, 6:26, :3] = np.clip(base[6:26, 6:26] + rng.integers(-2, 3, (20, 20, 3)), 0, 255)
    im[6:26, 6:26, 3] = 255
    for sl in ((slice(6, 26), 6), (slice(6, 26), 25), (6, slice(6, 26)), (25, slice(6, 26))):
        im[sl] = (0, 0, 0, 255)
    if pink_rim:
        im[5, 8:24] = (223, 126, 196, 255)
    return im


def folder(path, n=6, pink_rim=False, extra=None):
    path.mkdir()
    rng = np.random.default_rng(1)
    with open(path / "captions.jsonl", "w") as f:
        for i in range(n):
            Image.fromarray(noisy_sprite(rng, pink_rim)).save(path / f"{i:03d}.png")
            f.write(json.dumps({"file": f"{i:03d}.png", "caption": f"two-tone square number {i % 3}",
                                **((extra or {}).get(i, {}))}) + "\n")


def colours(a):
    return len(np.unique(a[a[..., 3] > 127][:, :3], axis=0))


def test_default_read_is_unchanged(tmp_path):
    folder(tmp_path / "s")
    images, texts, files = T.read_folder(tmp_path / "s", names=True)
    raw = np.stack([np.asarray(Image.open(tmp_path / "s" / f).convert("RGBA")) for f in files])
    assert np.array_equal(images, raw) and not (tmp_path / "s" / ".reduced").exists()
    assert colours(images[0]) > 50


def test_merge_reduces_colours_and_caches(tmp_path, capsys):
    folder(tmp_path / "s")
    raw, texts, files = T.read_folder(tmp_path / "s", names=True)
    red, texts2, files2 = T.read_folder(tmp_path / "s", names=True, reduce="merge")
    assert (texts, files) == (texts2, files2) and red.shape == raw.shape
    assert "0 sprites from the cache, 6 prepared now" in capsys.readouterr().out
    for a, b in zip(raw, red):
        assert colours(b) <= 4 < colours(a)                           # two fills and the outline
        assert np.array_equal(a[..., 3] > 127, b[..., 3] > 127)        # alpha untouched
        assert np.abs(a[..., :3].astype(int) - b[..., :3]).max() <= C.RADIUS
        ref = C.to_rgba(*C.reduce(a, spill=False))
        assert np.array_equal(b, ref)
    again = T.read_folder(tmp_path / "s", names=True, reduce="merge")[0]
    assert np.array_equal(again, red) and "6 sprites from the cache, 0 prepared now" in capsys.readouterr().out
    # a changed file is prepared again; the others come from the cache
    Image.fromarray(noisy_sprite(np.random.default_rng(9))).save(tmp_path / "s" / "002.png")
    third = T.read_folder(tmp_path / "s", names=True, reduce="merge")[0]
    assert "5 sprites from the cache, 1 prepared now" in capsys.readouterr().out
    assert not np.array_equal(third[2], red[2]) and np.array_equal(third[[0, 1, 3, 4, 5]], red[[0, 1, 3, 4, 5]])
    # another mode has its own entries
    T.read_folder(tmp_path / "s", names=True, reduce="despill+merge")
    assert "0 sprites from the cache, 6 prepared now" in capsys.readouterr().out


def test_despill_clears_the_pink_rim(tmp_path):
    folder(tmp_path / "s", n=2, pink_rim=True)
    merged = T.read_folder(tmp_path / "s", reduce="merge")[0]
    both = T.read_folder(tmp_path / "s", reduce="despill+merge")[0]
    assert (merged[:, 5, 8:24, 3] == 255).all() and (both[:, 5, 8:24, 3] == 0).all()
    assert np.array_equal(merged[:, 6:], both[:, 6:])


def test_shimmer_captions_and_per_file_mode(tmp_path):
    folder(tmp_path / "s", n=3, extra={1: {"reduce": "off"}})
    lines = [json.loads(l) for l in open(tmp_path / "s" / "captions.jsonl")]
    lines[2]["caption"] = "iridescent two-tone square"
    (tmp_path / "s" / "captions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    raw = T.read_folder(tmp_path / "s")[0]
    red = T.read_folder(tmp_path / "s", reduce="merge")[0]
    assert colours(red[0]) <= 4
    assert np.array_equal(red[1], raw[1])                              # "reduce": "off"
    assert colours(red[2]) == colours(raw[2])                          # a shimmering surface keeps its colours


def make_pack(tmp_path, n=8):
    rng = np.random.default_rng(3)
    rgba = np.stack([noisy_sprite(rng) for _ in range(n)])
    rgba[:, 10, 10, 3] = 100                                           # a transparent hole with colour under it
    recs = [{"id": f"set/{i:02d}", "row": "square", "cell": f"two-tone square number {i % 3}", "design": f"d{i}",
             "split": "train", "flip": i != 1, "source": "", "native": 32} for i in range(n)]
    D.write_pack(tmp_path / "pack", recs, rgba)
    return tmp_path / "pack", rgba


def canonical(a):
    out = np.zeros_like(a)
    vis = a[..., 3] > 127
    out[vis, :3] = a[vis, :3]
    out[vis, 3] = 255
    return out


def test_pack_pixels_as_stored(tmp_path):
    pack, rgba = make_pack(tmp_path)
    images, texts, names, flips = T.read_pack(pack)
    assert np.array_equal(images, canonical(rgba))
    assert names == [f"set/{i:02d}" for i in range(8)] and texts[4] == "two-tone square number 1"
    assert flips == [True, False] + [True] * 6
    # the tensors the trainer builds equal the pack loader's (train_model.py)
    x_pack = D.Pack(pack).batch(torch.arange(8))
    assert torch.equal(T.to_x0(images, torch.device("cpu")), x_pack)


def test_pack_slice_by_id(tmp_path):
    pack, rgba = make_pack(tmp_path)
    ids = tmp_path / "ids.txt"
    ids.write_text('set/05\n# a comment\n{"id": "set/01", "caption": "my caption", "flip": true}\nset/02\n')
    images, texts, names, flips = T.read_pack(pack, ids)
    assert names == ["set/05", "set/01", "set/02"] and np.array_equal(images, canonical(rgba)[[5, 1, 2]])
    assert texts == ["two-tone square number 2", "my caption", "two-tone square number 2"] and flips == [True, True, True]
    ids.write_text("set/05\nset/99\n")
    with pytest.raises(SystemExit, match="1 of 2 ids are not in"):
        T.read_pack(pack, ids)


def test_option_errors(tmp_path):
    pack, _ = make_pack(tmp_path)
    folder(tmp_path / "s")
    ns = lambda **kw: type("A", (), {"data_ids": "", "reduce_colours": None, "reduce_cache": "", **kw})()  # noqa: E731
    with pytest.raises(SystemExit, match="a pack's pixels are used as they are stored"):
        T.read_data(ns(data=str(pack), reduce_colours="merge"))
    with pytest.raises(SystemExit, match="chooses rows of a pack"):
        T.read_data(ns(data=str(tmp_path / "s"), data_ids=str(tmp_path / "x")))


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher",
                        lambda device, lora=None, strength=1.0: toy_model().to(device).requires_grad_(False))


def run(tmp_path, name, *args):
    from safetensors.torch import load_file
    out = tmp_path / name
    T.main(["train", "--out", str(out), "--steps", "4", "--batch", "4", "--warmup", "1", "--prior-frac", "0",
            "--init-b", "0.3", "--lr", "1e-2", "--device", "cpu", "--model", "r80-1202", *args])
    return load_file(str(out / "lora.safetensors"))


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_runs_in_each_mode(tmp_path, toy):
    """A folder trained with --reduce-colours equals training on a pack built from the reduced sprites (the same
    pixels by either route), and differs from the raw folder; a second run reads the cache."""
    folder(tmp_path / "s", n=12)
    val = ("--val-frac", "0.25", "--eval-every", "2")
    raw = run(tmp_path, "raw", "--data", str(tmp_path / "s"), *val)
    red = run(tmp_path, "red", "--data", str(tmp_path / "s"), "--reduce-colours", "merge", *val)
    red2 = run(tmp_path, "red2", "--data", str(tmp_path / "s"), "--reduce-colours", "merge",
               "--reduce-cache", str(tmp_path / "s" / ".reduced"), *val)
    assert same(red, red2) and not same(raw, red)
    images, texts, files = T.read_folder(tmp_path / "s", names=True, reduce="merge")
    D.write_pack(tmp_path / "pack", [{"id": f, "cell": t, "flip": True} for f, t in zip(files, texts)], images)
    packed = run(tmp_path, "pack", "--data", str(tmp_path / "pack"), *val)
    assert same(red, packed)
    ids = tmp_path / "ids.txt"
    ids.write_text("".join(f + "\n" for f in files[:8]))
    part = run(tmp_path, "part", "--data", str(tmp_path / "pack"), "--data-ids", str(ids))
    assert not same(part, packed)
