"""train_head.py (64 px and 16 px heads) on the CPU with a toy model and fake encodings: the noise mapping to 32x32, a
fresh head, the anchor, short runs, the saved file, the pair folder and the sheet. No downloads, no GPU.

    python -m pytest tests/test_train_head.py -q
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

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
from test_train_lora_slider import TOY, FakeTexts, toy_inputs, toy_model  # noqa: E402

REAL_TEXTS = T.Texts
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


@pytest.mark.parametrize("chunk", [1, 3, 7, 100])
def test_sprites_convert_the_same_in_parts(chunk):
    pics = np.random.default_rng(0).integers(0, 256, (7, 16, 16, 4), np.uint8)
    a, b = T.to_x0(pics, torch.device("cpu")), H.to_x0(pics, torch.device("cpu"), chunk)
    assert torch.equal(a, b) and a.dtype == b.dtype and b.is_contiguous()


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


class ToyEncoder:
    """Stands in for generate.TextEncoder: a small attention layer over the caption's letters, padding masked."""

    class Batch(dict):
        __getattr__ = dict.__getitem__

        def to(self, device):
            return self

    def __init__(self, name, device, dtype=None):
        self.prism = name.startswith("prism")
        g = torch.Generator().manual_seed(7)
        self.emb = torch.randn(128, 16, generator=g)
        self.out = torch.randn(16, TOY["constructor"]["text_dim"], generator=g)

    def tokenizer(self, strings, padding=None, max_length=64, truncation=True, return_tensors=None):
        if not padding:
            return self.Batch(input_ids=[[1, *s.encode("ascii")] for s in strings])
        ids = torch.zeros(len(strings), max_length, dtype=torch.long)
        for i, s in enumerate(strings):
            row = torch.tensor([1, *s.encode("ascii")][:max_length])
            ids[i, :len(row)] = row
        return self.Batch(input_ids=ids, attention_mask=(ids > 0).long())

    def encoder(self, input_ids, attention_mask):
        x = self.emb[input_ids]
        x = F.scaled_dot_product_attention(x, x, x, attn_mask=attention_mask.bool()[:, None]) + x
        tokens = x @ self.out
        return SimpleNamespace(tokens=tokens, last_hidden_state=tokens, pool=tokens[:, 0] * 2)


@pytest.mark.parametrize("encoder", ["t5gemma", "prism-60m"])
def test_live_text_gives_the_cached_features(monkeypatch, encoder):
    monkeypatch.setattr(T.G, "TextEncoder", ToyEncoder)
    monkeypatch.setattr(T, "ENCODERS", [(encoder, 1.0)])
    for k in ("TEXT_DEVICE", "TEXT_DTYPE", "TEXT_CACHE"):
        monkeypatch.setattr(T, k, None)
    caps = [f"square {i}, facing {'left' * (i % 20)}" for i in range(70)]   # (some are longer than 64 tokens)
    cached, live = (c(caps, torch.device("cpu")) for c in (T.Texts, H.LiveTexts))
    for some in ([caps[20], caps[1]], [caps[3], caps[69], caps[3], ""], [""]):
        ids = live.ids(some)
        assert torch.equal(ids, cached.ids(some))
        for a, b in zip(cached.get(ids), live.get(ids)):
            assert a.dtype == b.dtype and not b.is_inference()
            torch.testing.assert_close(b, a, rtol=1e-3, atol=1e-3)


@SIZES
def test_live_text_trains_like_cached_text(run, monkeypatch, size):
    monkeypatch.setattr(T, "Texts", REAL_TEXTS)
    monkeypatch.setattr(T.G, "TextEncoder", ToyEncoder)
    a, b = run("a", size), run("b", size, "--live-text")
    for x, y in zip(evals(a), evals(b)):
        assert x["val"] == pytest.approx(y["val"], rel=1e-3) and x["ema2"]["val"] == pytest.approx(y["ema2"]["val"], rel=1e-3)
    (a, meta_a), (b, meta_b) = (saved(d / "head.safetensors") for d in (a, b))
    assert meta_a["text_encoders"] == meta_b["text_encoders"]
    for k in a:
        torch.testing.assert_close(b[k], a[k], rtol=1e-3, atol=1e-3)


@SIZES
def test_resume_ends_where_the_whole_run_does(run, size):
    whole = run("a", size, "--steps", "12", "--floor", "1")   # (--floor 1: the same rate for both lengths)
    half = run("b", size, "--steps", "6", "--floor", "1", "--save-state")
    assert not (whole / "state.pt").exists()
    rest = run("b", size, "--steps", "12", "--floor", "1", "--resume", str(half / "state.pt"), "--width", "99")
    assert [r["step"] for r in evals(rest)] == [0, 3, 6, 9, 12] and evals(rest)[-1]["val"] == pytest.approx(
        evals(whole)[-1]["val"], rel=1e-3)
    for name in ("head.safetensors", "head_ema2_000012.safetensors"):
        a, b = saved(whole / name)[0], saved(rest / name)[0]
        for k in a:
            torch.testing.assert_close(b[k], a[k], rtol=1e-3, atol=1e-3)


def test_options_that_do_not_fit(run, tmp_path):
    with pytest.raises(SystemExit, match="leave out --text-cache"):
        run("a", 64, "--live-text", "--text-cache", str(tmp_path / "cache"))
    state = str(run("b", 64, "--save-state") / "state.pt")
    for extra, message in ((["--init-head", "x"], "not both"), (["--steps", "6"], "must be above"),
                           (["--steps", "9", "--batch", "2"], "that run had")):
        with pytest.raises(SystemExit, match=message):
            run("c", 64, "--resume", state, *extra)


def test_speed_options(run):
    a, b = (saved(run(n, 16, *x) / "head.safetensors")[0] for n, x in (("a", []), ("b", ["--fused-adam", "--tf32"])))
    for k in a:
        torch.testing.assert_close(b[k], a[k], rtol=1e-3, atol=1e-3)


@SIZES
@pytest.mark.parametrize("live", [(), ("--live-text",)])
def test_optimizations_train_like_plain(run, monkeypatch, capsys, size, live):
    monkeypatch.setattr(T, "Texts", REAL_TEXTS)
    monkeypatch.setattr(T.G, "TextEncoder", ToyEncoder)
    a, b = run("a", size), run("b", size, "--share-kv", "--trim-prompt", "--sparse-sc", *live)
    said = capsys.readouterr().out
    assert "training prompt width: 44 of 64" in said and "optimizations match plain training" in said
    a, b = (saved(d / "head.safetensors")[0] for d in (a, b))
    for k in a:
        torch.testing.assert_close(b[k], a[k], rtol=1e-3, atol=1e-3)


def test_no_anchor_with_picked_rows(run):
    a, b = (saved(run(n, 64, "--no-anchor", *x) / "head.safetensors")[0] for n, x in (("a", []), ("b", ["--sparse-sc"])))
    for k in a:
        torch.testing.assert_close(b[k], a[k], rtol=1e-3, atol=1e-3)


def test_prefetched_rows_resume_alike(run):
    extra = ("--floor", "1", "--sparse-sc", "--prefetch-sc")
    whole = run("a", 16, "--steps", "9", *extra)
    half = run("b", 16, "--steps", "6", "--save-state", *extra)
    rest = run("b", 16, "--steps", "9", "--resume", str(half / "state.pt"), *extra)
    a, b = (saved(d / "head.safetensors")[0] for d in (whole, rest))
    for k in a:
        torch.testing.assert_close(b[k], a[k], rtol=1e-3, atol=1e-3)


def test_a_wrong_optimization_stops_the_run(run, monkeypatch):
    plain = T._compact_sc
    monkeypatch.setattr(T, "_compact_sc", lambda *a, **k: plain(*a, **k) + 1)
    with pytest.raises(SystemExit, match="does not match plain training"):
        run("a", 16, "--sparse-sc")


def test_optimizations_that_do_not_fit(run):
    for extra, message in ((["--prefetch-sc"], "requires --sparse-sc"), (["--triton-train", "all"], "requires CUDA"),
                           (["--fast-bf16"], "requires CUDA"), (["--sparse-sc", "--compile", "default"], "reduce-overhead"),
                           (["--triton-qk", "--compile", "max-autotune-no-cudagraphs"], "reduce-overhead")):
        with pytest.raises(SystemExit, match=message):
            run("a", 16, *extra)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@SIZES
def test_gpu_optimizations(run, size):
    pytest.importorskip("triton")
    gpu = ("--device", "cuda", "--fused-adam")
    a = evals(run("a", size, *gpu))
    b = evals(run("b", size, *gpu, "--fast-bf16", "--triton-train", "all", "--share-kv", "--sparse-sc", "--prefetch-sc",
                  "--compile", "reduce-overhead"))
    assert a[0]["val"] == pytest.approx(b[0]["val"], rel=0.01) and b[-1]["val"] < b[0]["val"]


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
