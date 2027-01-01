"""train_head.py (64 px and 16 px heads) on the CPU with a toy model and fake encodings: the noise mapping to 32x32, a
fresh head, the anchor, short runs, the saved file, the pair folder and the sheet. No downloads, no GPU.

    python -m pytest tests/test_train_head.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import solstice_metadata as SM  # noqa: E402
import train_head as H  # noqa: E402
import train_lora as T  # noqa: E402
from test_train_lora_slider import FakeTexts, toy_inputs, toy_model  # noqa: E402

SIZES = pytest.mark.parametrize("size", [64, 16])


def pair_folder(folder, n, size, **extra):
    g = np.random.default_rng(0)
    rows = []
    for d, s in (("target", size), ("sprite", 32)):
        (folder / d).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        a = np.zeros((32, 32, 4), np.uint8)
        a[8:24, 8:24] = [*g.integers(0, 256, 3), 255]
        im = Image.fromarray(a, "RGBA")
        im.save(folder / f"sprite/{i}.png")
        im.resize((size, size), Image.NEAREST).save(folder / f"target/{i}.png")
        rows.append({"target": f"target/{i}.png", "sprite": f"sprite/{i}.png", "caption": f"square {i}, facing left", **extra})
    write(folder, rows)
    return rows


def write(folder, rows):
    (folder / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "ENCODERS", [("t5gemma", 1.0)])
    monkeypatch.setattr(T, "load_teacher", lambda device: toy_model().to(device).requires_grad_(False))

    def train(name, size=64, *extra):
        if not (tmp_path / f"data{size}").exists():
            pair_folder(tmp_path / f"data{size}", 12, size)
        H.main(["train", "--size", str(size), "--data", str(tmp_path / f"data{size}"), "--out", str(tmp_path / name),
                "--model", "r80-1202", "--device", "cpu", "--width", "16", "--blocks", "1", "--batch", "4", "--warmup", "2",
                "--lr", "1e-2", "--steps", "6", "--eval-every", "3", "--save-every", "3", "--log-every", "3",
                "--val-frac", "0.25", *extra])
        return tmp_path / name
    return train


def evals(out):
    return [json.loads(line) for line in open(out / "log.jsonl")]


def saved(path):
    with safe_open(str(path), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, f.metadata()


# --- the mapping to 32x32 ---------------------------------------------------------------------------
def test_64_px_noise_becomes_a_32_px_state():
    """(1 - t) up(y) + t eps maps to (1 - t') y + t' e, with e = 2 mean(eps) of unit variance."""
    g = torch.Generator().manual_seed(0)
    y, eps, t = torch.randn(3, 4, 32, 32, generator=g), torch.randn(3, 4, 64, 64, generator=g), torch.tensor([0.1, 0.5, 1.0])
    tt = t[:, None, None, None]
    x32, _, t32 = H.Head64.to_32(None, (1 - tt) * H.up2(y) + tt * eps, torch.zeros(3, 4, 64, 64), t, None)
    s = t32[:, None, None, None]
    torch.testing.assert_close(x32, (1 - s) * y + s * 2 * F.avg_pool2d(eps, 2), rtol=0, atol=1e-5)
    assert (2 * F.avg_pool2d(eps, 2)).std() == pytest.approx(1, abs=0.02)


def test_16_px_noise_becomes_a_32_px_state():
    g = torch.Generator().manual_seed(0)
    y, eps, t = torch.randn(3, 4, 16, 16, generator=g), torch.randn(3, 4, 16, 16, generator=g), torch.tensor([0.1, 0.5, 1.0])
    z, tt = H.block_noise(y.shape, generator=g), t[:, None, None, None]
    x32, _, t32 = H.Head16.to_32(None, (1 - tt) * y + tt * eps, torch.zeros_like(y), t, z)
    s, e = t32[:, None, None, None], H.up2(eps) / 2 + z
    torch.testing.assert_close(x32, (1 - s) * H.up2(y) + s * e, rtol=0, atol=1e-5)
    assert F.avg_pool2d(z, 2).abs().max() < 1e-5 and e.std() == pytest.approx(1, abs=0.03)


@SIZES
def test_a_fresh_head_is_the_resized_model(size):
    trunk = toy_model()
    head = H.HEADS[size](trunk, 16, 2).eval()
    _, t, pool, tok, mask, _ = toy_inputs()
    g = torch.Generator().manual_seed(3)
    x, sc = (torch.randn(3, 4, size, size, generator=g) for _ in range(2))
    z = H.block_noise(x.shape, generator=g) if size == 16 else None
    x32, sc32, t32 = head.to_32(x, sc, t, z)
    with torch.no_grad():
        v32 = trunk(x32, t32, pool, tok, mask, sc=sc32)
        x0_32 = x32 - t32.clamp(min=0.05)[:, None, None, None] * v32
        v = head(x, t, pool, tok, mask, sc=sc, z=z)
    x0 = x - t.clamp(min=0.05)[:, None, None, None] * v
    torch.testing.assert_close(x0, head.resize(x0_32), rtol=0, atol=1e-4)


def test_anchor_holds_the_averages_above_until():
    model = lambda x, t, *_, sc=None: x * 0.3   # noqa: E731
    g = torch.Generator().manual_seed(0)
    x, a = torch.randn(2, 4, 64, 64, generator=g), torch.randn(2, 4, 32, 32, generator=g)
    t = torch.tensor([0.5, 0.2])
    x0 = x - t[:, None, None, None] * H.anchored(model, a, 0.25)(x, t, None, None, None)
    free = x - t[:, None, None, None] * model(x, t)
    torch.testing.assert_close(F.avg_pool2d(x0[0], 2), a[0], rtol=0, atol=1e-5)
    torch.testing.assert_close(x0[0] - H.up2(F.avg_pool2d(x0[:1], 2))[0], free[0] - H.up2(F.avg_pool2d(free[:1], 2))[0],
                               rtol=0, atol=1e-5)   # only the averages moved
    torch.testing.assert_close(x0[1], free[1], rtol=0, atol=1e-5)


# --- runs -------------------------------------------------------------------------------------------
@SIZES
def test_a_run_learns_and_saves_only_the_head(run, tmp_path, size):
    out = run("a", size)
    log = evals(out)
    assert [r["step"] for r in log] == [0, 3, 6] and log[-1]["val"] < log[0]["val"]
    assert ("val_anchored" in log[0]) == (size == 64) and "ema2" in log[0]
    assert {p.name for p in out.glob("*.safetensors")} == {
        "head.safetensors", "head_000003.safetensors", "head_000006.safetensors", "head_ema2_000003.safetensors",
        "head_ema2_000006.safetensors"}
    state, meta = saved(out / "head.safetensors")
    head = H.HEADS[size](toy_model(), 16, 1)
    assert set(state) == {n for n, _ in head.head_items()} and not any(k.startswith("trunk") for k in state)
    assert meta["model_kind"] == f"head{size}" and meta["output_size"] == str(size) and meta["width"] == "16"
    assert meta["train_flow_shift"] == ("1" if size == 64 else "0.5") and meta["text_encoders"] == "t5gemma"
    assert str(tmp_path) not in json.dumps(meta) and not any("personal" in e for e in SM.check(meta, "head")[0])


def test_the_same_seed_gives_the_same_head(run):
    a, b, c = run("a"), run("b"), run("c", 64, "--seed", "1")
    a, b, c = (saved(d / "head.safetensors")[0] for d in (a, b, c))
    assert all(torch.equal(a[k], b[k]) for k in a) and any(not torch.equal(a[k], c[k]) for k in a)


@SIZES
def test_init_head_goes_on_from_the_file(run, size):
    first = run("a", size)
    second = run("b", size, "--init-head", str(first / "head.safetensors"), "--width", "99")
    a, b = evals(first)[-1], evals(second)[0]
    assert b["val"] == pytest.approx(a["val"], abs=2e-6) and json.loads((second / "args.json").read_text())["width"] == 16
    other = 16 if size == 64 else 64
    with pytest.raises(SystemExit, match=f"is a {size} px head"):
        run("c", other, "--init-head", str(first / "head.safetensors"))


def test_the_anchor_changes_the_training(run):
    a, b = (saved(run(n, 64, *x) / "head.safetensors") for n, x in (("a", []), ("b", ["--no-anchor"])))
    assert b[1]["train_anchor_until"] == "off" and any(not torch.equal(a[0][k], b[0][k]) for k in a[0])


def test_the_frozen_model_stays_as_it_is(run, monkeypatch):
    kept = []
    monkeypatch.setattr(T, "load_teacher", lambda device: kept.append(toy_model().requires_grad_(False)) or kept[-1])
    run("a")
    assert all(torch.equal(p, q) for p, q in zip(kept[0].parameters(), toy_model().parameters()))


def test_one_text_encoder(run):
    with pytest.raises(SystemExit, match="one text encoder"):
        run("a", 64, "--text-encoder", "mixed")


def test_learning_rate():
    class a:
        lr, warmup, floor, steps = 1.0, 10, 0.2, 100
    assert H.lr_at(5, a) < 0.5 and H.lr_at(50, a) == pytest.approx(0.6) and H.lr_at(100, a) == pytest.approx(0.2)


# --- the pair folder and the sheet ------------------------------------------------------------------
def test_pair_folder_problems(tmp_path):
    rows = pair_folder(tmp_path, 3, 64)
    bad = [({**rows[0], "caption": " "}, "no caption"), ({**rows[0], "sprite": "target/0.png"}, "expected 32x32"),
           ({**rows[0], "target": "sprite/0.png"}, "expected 64x64"), ({**rows[0], "sprite": "sprite/x.png"}, "missing"),
           (rows[1], "keys repeat")]
    for row, message in bad:
        write(tmp_path, [row, *rows[1:]])
        with pytest.raises(SystemExit, match=message):
            H.read_pairs(tmp_path, 64)
    with pytest.raises(SystemExit, match="no pairs.jsonl"):
        H.read_pairs(tmp_path / "target", 64)


def test_16_px_needs_no_sprite_and_writing_is_not_mirrored(tmp_path):
    rows = pair_folder(tmp_path, 3, 16)
    rows = [{k: v for k, v in r.items() if k != "sprite"} for r in rows]
    rows[1]["caption"] = "sign with the letter A"
    rows[2].update(caption="sign with the letter A", flip=True, key="third")
    write(tmp_path, rows)
    targets, sprites, _, keys, flips = H.read_pairs(tmp_path, 16)
    assert targets.shape == (3, 16, 16, 4) and sprites is None and keys == ["0", "1", "third"]
    assert flips == [True, False, True]


@SIZES
def test_sheet(run, tmp_path, size):
    out = run("a", size)
    H.main(["sheet", "--head", str(out / "head.safetensors"), "--data", str(tmp_path / f"data{size}"), "--val-frac", "0.25",
            "--n", "2", "--model", "r80-1202", "--device", "cpu", "--out", str(tmp_path / "sheet.png")])
    with Image.open(tmp_path / "sheet.png") as im:
        assert im.width == (3 if size == 64 else 2) * 198 + 6


def test_sampling_keeps_the_anchored_averages(run):
    head = H.Head64(toy_model(), 16, 1).eval()
    T.use_teacher(type("A", (), {"checkpoint": "", "model": "r80-1202", "config": "", "cmd": "train", "text_encoder": "t5gemma"}))
    text = T.Texts(["a"], torch.device("cpu"))
    a = torch.rand(1, 4, 32, 32) * 1.6 - 0.8
    x = H.sample(head, text, text.ids(["a"]), [0], torch.device("cpu"), 3.0, a, until=0.0)
    torch.testing.assert_close(F.avg_pool2d(x, 2), a, rtol=0, atol=1e-3)
