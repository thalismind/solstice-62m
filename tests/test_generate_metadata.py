"""generate.py A1111 `parameters` PNG metadata, on the CPU: AutoV2 hashes (and their cache), the infotext layout
Civitai and A1111's PNG Info read, the PNG writer round trip, names without paths, and the CLI wiring
(--prompts-file, --batch, --no-metadata) with a stand-in backend and encoder.

    python -m pytest tests/test_generate_metadata.py -q
"""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate as G  # noqa: E402
from test_generate_many import FakeEncoder, RowBackend  # noqa: E402


@pytest.fixture(autouse=True)
def no_memo():
    G._HASH_MEMO.clear()
    yield
    G._HASH_MEMO.clear()


def test_autov2_known_file(tmp_path):
    f = tmp_path / "abc.bin"
    f.write_bytes(b"abc")
    # SHA-256("abc") from FIPS 180-2; AutoV2 is its first 10 hex characters
    assert G.file_sha256(f, cache=None) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert G.autov2(f, cache=None) == "ba7816bf8f"


def test_autov2_whole_file_not_safetensors_payload(tmp_path):
    """AutoV2 hashes every byte, header included (A1111's addnet / Civitai AutoV3 hash skips the header)."""
    header = json.dumps({"__metadata__": {"a": "b"}}).encode()
    body = (len(header)).to_bytes(8, "little") + header + b"\0" * 64
    f = tmp_path / "x.safetensors"
    f.write_bytes(body)
    assert G.autov2(f, cache=None) == hashlib.sha256(body).hexdigest()[:10]


def test_hash_cache_reused_and_invalidated(tmp_path, monkeypatch):
    f = tmp_path / "model.safetensors"
    f.write_bytes(b"one")
    cache = tmp_path / "cache" / "hashes.json"
    first = G.file_sha256(f, cache)
    assert json.loads(cache.read_text())[str(f.resolve())]["sha256"] == first
    G._HASH_MEMO.clear()
    opened = []
    real_open = open
    monkeypatch.setattr("builtins.open", lambda p, *a, **k: (opened.append(str(p)), real_open(p, *a, **k))[1])
    assert G.file_sha256(f, cache) == first
    assert str(f) not in opened   # served from the cache file, the model was not read
    monkeypatch.undo()
    G._HASH_MEMO.clear()
    f.write_bytes(b"two, longer")   # new size and mtime: re-hashed
    assert G.file_sha256(f, cache) == hashlib.sha256(b"two, longer").hexdigest()


def test_model_names_have_no_paths(tmp_path):
    assert G.model_name("pytorch/d62-1224/teacher.safetensors") == "d62-1224-teacher"
    assert G.model_name("/home/someone/x/pytorch/d62-1224/bf16/student-20-step.safetensors") == \
        "d62-1224-bf16-student-20-step"
    assert G.model_name("onnx/d62-1224/student-20-step/bf16w.onnx") == "d62-1224-student-20-step-bf16w"
    assert G.model_name("/home/someone/runs/my lora/lora.safetensors") == "lora"
    assert G.text_encoder_name("/home/someone/encoders/prism-local/") == "prism-local"
    assert G.text_encoder_name("prism-60m") == "prism-60m"
    assert G.text_encoder_name(None) == "t5gemma"


def fake_files(tmp_path):
    ckpt = tmp_path / "pytorch" / "d62-1224" / "student-20-step.safetensors"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"checkpoint bytes")
    lora = tmp_path / "loras" / "gold.safetensors"
    lora.parent.mkdir()
    lora.write_bytes(b"lora bytes")
    return ckpt, lora


def test_infotext_layout_and_round_trip(tmp_path):
    ckpt, lora = fake_files(tmp_path)
    text = G.a1111_parameters("golden crown, front view", steps=20, sampler="euler", guidance=4.0, seed=7,
                              checkpoint=ckpt, loras=[(lora, 0.8)], text_encoder="prism-60m", hash_cache=None)
    print("\n" + text)
    mh, lh = G.autov2(ckpt, None), G.autov2(lora, None)
    assert text == (
        "golden crown, front view <lora:gold:0.8>\n"
        f'Steps: 20, Sampler: Euler, CFG scale: 4.0, Seed: 7, Size: 32x32, Model hash: {mh}, '
        f'Model: d62-1224-student-20-step, Lora hashes: "gold: {lh}", Text encoder: prism-60m, '
        "Version: solstice-62m d62-1224")
    p = G.parse_a1111_parameters(text)
    assert p["prompt"] == "golden crown, front view <lora:gold:0.8>"
    assert p["Steps"] == "20" and p["Sampler"] == "Euler" and p["Seed"] == "7" and p["Size"] == "32x32"
    assert p["Model hash"] == mh and p["Model"] == "d62-1224-student-20-step"
    assert p["Lora hashes"] == {"gold": lh}
    assert str(tmp_path) not in text and "/" not in text.split("\n")[-1]


def test_infotext_heun_img2img_and_quoting(tmp_path):
    ckpt, lora = fake_files(tmp_path)
    text = G.a1111_parameters("red potion", steps=30, sampler="heun", guidance=4, seed=1, checkpoint=ckpt,
                              loras=[(lora, -0.5)], denoise=0.7, negative="blurry",
                              extra=[("Palette", "#000000,#ffffff (lock)")], hash_cache=None)
    p = G.parse_a1111_parameters(text)
    assert p["Sampler"] == "Heun" and p["Denoising strength"] == "0.7"
    assert p["negative_prompt"] == "blurry"
    assert p["prompt"] == "red potion"   # a negative strength gets no <lora:> tag
    assert p["Palette"] == "#000000,#ffffff (lock)"
    assert "Lora hashes" in p


def test_png_round_trip_keeps_pixels_and_text(tmp_path):
    ckpt, _ = fake_files(tmp_path)
    image = Image.new("RGBA", (32, 32), (10, 20, 30, 255))
    text = G.a1111_parameters("caf\u00e9 sign, \u732b", steps=5, sampler="euler", guidance=4, seed=3,
                              checkpoint=ckpt, hash_cache=None)
    out = tmp_path / "s.png"
    G.save_image(image, out, text)
    back = Image.open(out)
    assert back.text["parameters"] == text   # non-Latin-1 text goes in as iTXt
    assert back.convert("RGBA").tobytes() == image.tobytes()
    plain = tmp_path / "plain.png"
    G.save_image(image, plain, None)
    assert "parameters" not in Image.open(plain).text


def args_for(tmp_path, ckpt, out, **kw):
    a = dict(checkpoint=ckpt, prompt=None, prompts_file=None, output=out, seed=0, steps=None, sampler=None,
             guidance=4.0, device="cpu", text_encoder="prism-60m", text_encoder_dtype=None, batch=1, pack=32,
             cuda_graph=False, engine=None, compile=None, lora=None, lora_strength=1.0, init_image=None,
             strength=0.7, reference_image=None, reference_until=0.5, palette=None, no_metadata=False)
    a.update(kw)
    return SimpleNamespace(**a)


def test_prompts_file_writes_metadata(tmp_path, monkeypatch):
    ckpt, _ = fake_files(tmp_path)
    monkeypatch.setattr(G, "make_backend", lambda *a, **k: RowBackend())
    monkeypatch.setattr(G, "TextEncoder", FakeEncoder)
    monkeypatch.setattr(G, "HASH_CACHE", None)
    pf = tmp_path / "prompts.txt"
    pf.write_text("red potion\ngreen dragon\n")
    out = tmp_path / "out"
    G.main_many(args_for(tmp_path, ckpt, out, prompts_file=pf, batch=2), parser=None)
    rows = [json.loads(x) for x in (out / "prompts.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    for row in rows:
        p = G.parse_a1111_parameters(Image.open(out / row["file"]).text["parameters"])
        assert p["prompt"] == row["prompt"] and p["Seed"] == str(row["seed"])
        assert p["Steps"] == "5" and p["Sampler"] == "Euler"   # the backend's own defaults, filled in
        assert p["Model hash"] == G.autov2(ckpt, None)
    out2 = tmp_path / "out2"
    G.main_many(args_for(tmp_path, ckpt, out2, prompts_file=pf, no_metadata=True), parser=None)
    assert all("parameters" not in Image.open(f).text for f in out2.glob("*.png"))


def test_cli_batch_writes_per_seed_metadata(tmp_path, monkeypatch):
    ckpt, lora = fake_files(tmp_path)
    monkeypatch.setattr(G, "make_backend", lambda *a, **k: RowBackend())
    monkeypatch.setattr(G, "TextEncoder", FakeEncoder)
    monkeypatch.setattr(G, "HASH_CACHE", None)
    monkeypatch.setattr(G, "pick_engine", lambda *a, **k: "torch")
    out = tmp_path / "knight.png"
    monkeypatch.setattr(sys, "argv", ["generate.py", str(ckpt), "--prompt", "a knight", "--output", str(out),
                                      "--batch", "2", "--seed", "4", "--lora", str(lora), "--lora-strength", "0.6",
                                      "--device", "cpu"])
    G.main()
    for seed in (4, 5):
        p = G.parse_a1111_parameters(Image.open(tmp_path / f"knight-{seed}.png").text["parameters"])
        assert p["Seed"] == str(seed) and p["prompt"] == "a knight <lora:gold:0.6>"
        assert p["Lora hashes"] == {"gold": G.autov2(lora, None)}
        assert p["Text encoder"] == "prism-60m"   # the command-line default


def test_unreadable_file_still_saves(tmp_path):
    """A checkpoint path that cannot be read (a stand-in in tests) leaves out its hash instead of failing the save."""
    text = G.a1111_parameters("a cat", steps=5, sampler="euler", guidance=4, seed=0,
                              checkpoint=tmp_path / "missing.safetensors", hash_cache=None)
    p = G.parse_a1111_parameters(text)
    assert "Model hash" not in p and p["Model"] == "missing"
