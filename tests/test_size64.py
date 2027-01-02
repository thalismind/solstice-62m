"""generate.py --size64 (solstice_64.py) on the CPU with a toy model: both methods against the sampler written out, the
options it refuses, and that nothing changes without it. No downloads, no GPU.

    python -m pytest tests/test_size64.py -q
"""
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import generate as G  # noqa: E402
import solstice_64 as S  # noqa: E402
import solstice_hub  # noqa: E402
import solstice_metadata as SM  # noqa: E402
from test_head import toy_text  # noqa: E402
from test_train_lora_slider import toy_model  # noqa: E402

Backend = G.TorchBackend


def backend(size):
    """A TorchBackend around the toy model, without a file."""
    b = Backend.__new__(Backend)
    b.model, b.size, b.device = toy_model().resize(size).eval(), size, torch.device("cpu")
    b.guided, b.self_cond, b.sc_input, b.steps, b.sampler = False, True, True, 4, "heun"
    b.cuda_graph, b.compiled, b.engine, b.profile_checkpoint = False, False, None, None
    return b


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """The 64 px file and the Regular model on a fake hub."""
    calls = []
    for name, size in (("large", "64"), ("own", "64"), ("regular", "32"), ("plain", None)):
        SM.save_safetensors({"x": torch.zeros(1)}, tmp_path / f"{name}.safetensors", {"image_size": size} if size else {})

    def hf_hub_download(repo, file, revision=None):
        calls.append((repo, file, revision))
        return str(tmp_path / "large.safetensors")

    def checkpoint(name=None):
        return tmp_path / "regular.safetensors" if str(name) == S.REGULAR else Path(name)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    monkeypatch.setattr(solstice_hub, "checkpoint", checkpoint)
    made = {32: backend(32), 64: backend(64)}
    monkeypatch.setattr(G, "TorchBackend", lambda path, *a: made[32 if "regular" in str(path) else 64])
    monkeypatch.setattr(G, "TextEncoder", lambda *a: SimpleNamespace(encode=lambda p: toy_text()))
    return SimpleNamespace(calls=calls, path=tmp_path)


def integrate(model, x, times):
    """Heun with guidance 3 below t = 0.75, written out."""
    cond, unc = toy_text()
    sc = torch.zeros_like(x)

    def vel(x, t):
        nonlocal sc
        tt = torch.full((1,), t)
        v = model(x, tt, cond[2], cond[0], cond[1], sc=sc)
        if t <= 0.75 + 1e-5:
            u = model(x, tt, unc[2], unc[0], unc[1], sc=sc)
            v = u + 3.0 * (v - u)
        sc = (x - t * v).clamp(-1, 1)
        return v

    with torch.inference_mode():
        for i, (t0, t1) in enumerate(zip(times, times[1:])):
            v = vel(x, t0)
            if i < len(times) - 2:
                v = 0.5 * (v + vel(x + (t1 - t0) * v, t1))
            x = x + (t1 - t0) * v
    return x


def noise(seed, size):
    return torch.randn((1, 4, size, size), generator=torch.Generator().manual_seed(seed))


def close(image, x):
    a, b = np.array(image).astype(int), np.array(G.to_image(x)).astype(int)
    return a.shape == b.shape and np.abs(a - b).max() <= 1


def test_pinned():
    assert len(S.REVISION) == 40 and S.METHODS[0] == "direct"   # a commit, not a branch


def test_direct(toy):
    settings = {}
    images = G.generate("apple", size64="direct", seed=3, guidance=3.0, batch=2, device="cpu", settings=settings)
    assert toy.calls == [(S.REPO, S.FILE, S.REVISION)]
    for i, image in enumerate(images):
        assert image.size == (64, 64)
        assert close(image, integrate(backend(64).model, noise(3 + i, 64), torch.linspace(1, 0, 5).tolist()))
    assert settings == {"steps": 4, "sampler": "heun", "scheduler": "uniform", "size": (64, 64)}


def test_hires(toy):
    image = G.generate("apple", size64="hires", seed=3, guidance=3.0, steps=5, device="cpu")
    small = G.to_image(integrate(backend(32).model, noise(3, 32), torch.linspace(1, 0, 6).tolist()))
    start = S.to_model_space(S.scale2x(S.merge_colours(np.array(small))))
    assert start.shape == (1, 4, 64, 64)
    x = 0.4 * start + 0.6 * noise(3, 64)
    assert close(image, integrate(backend(64).model, x, torch.linspace(0.6, 0, 4).tolist()))


def test_scale2x_and_merge():
    a = np.zeros((4, 4, 4), np.uint8)
    a[1:3, 1:3] = (200, 10, 10, 255)
    a[1, 1] = (203, 12, 10, 255)   # a near copy of the commoner red
    m = S.merge_colours(a)
    assert {tuple(c) for c in m.reshape(-1, 4)} == {(0, 0, 0, 0), (200, 10, 10, 255)}
    big = S.scale2x(m)
    assert big.shape == (8, 8, 4) and big[2, 2, 3] == 0 and big[2, 3, 3] == 255   # the corner is rounded, nothing blended
    assert not S.merge_colours(np.zeros((4, 4, 4), np.uint8)).any()


def test_own_model_and_many(toy):
    kw = dict(seed=1, steps=3, device="cpu")
    named = G.generate("apple", size64="direct", **kw)
    assert np.array_equal(named, G.generate("apple", toy.path / "own.safetensors", size64="direct", **kw))
    many = G.generate_many(["apple", "pear"], size64="direct", per_prompt=2, pack=3, **kw)
    assert [(i, p, s) for i, p, s, _ in many] == [(0, "apple", 1), (0, "apple", 2), (1, "pear", 1), (1, "pear", 2)]
    assert np.array_equal(many[0][3], named)


def test_refuses(toy):
    for kw, message in ((dict(size64="twice"), "direct or hires"), (dict(sampler="euler"), "sampler"), (dict(engine="flare"), "torch"),
                        (dict(cuda_graph=True), "--cuda-graph"), (dict(lora="x.safetensors"), "--lora"),
                        (dict(init_image=Image.new("RGBA", (32, 32))), "--init-image"),
                        (dict(checkpoint=toy.path / "plain.safetensors"), "not a 64 px model")):
        with pytest.raises(ValueError, match=message):
            G.generate("apple", device="cpu", **{"size64": "direct", **kw})


def run_cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["generate.py", "--device", "cpu", "--prompt", "apple", "--steps", "3", *argv])
    G.main()


def test_command_line(toy, monkeypatch, tmp_path):
    run_cli(monkeypatch, "--size64", "--output", str(tmp_path / "a.png"))   # no method: direct
    run_cli(monkeypatch, "--size64", "hires", "--output", str(tmp_path / "b.png"))
    a, b = Image.open(tmp_path / "a.png"), Image.open(tmp_path / "b.png")
    assert a.size == b.size == (64, 64) and not np.array_equal(a, b)
    assert np.array_equal(a, G.generate("apple", size64="direct", steps=3, device="cpu"))
    for image, method in ((a, "direct"), (b, "hires")):
        meta = G.parse_a1111_parameters(image.text["parameters"])
        assert (meta["64 px"], meta["Size"], meta["Sampler"]) == (method, "64x64", "Heun")
    for extra in (["--palette", "pico8"], ["--head"]):
        with pytest.raises(SystemExit):
            run_cli(monkeypatch, "--size64", *extra)


def test_without_it_nothing_changes(toy, monkeypatch, tmp_path):
    """No --size64: the plain path, its default checkpoint and a 32x32 size in the metadata."""
    seen = {}

    def fake(prompt, checkpoint, *a, settings, size64, **kw):
        seen.update(checkpoint=checkpoint, size64=size64)
        settings.update(steps=20, sampler="euler", scheduler="uniform")
        return Image.new("RGBA", (32, 32))

    monkeypatch.setattr(G, "generate", fake)
    run_cli(monkeypatch, "--output", str(tmp_path / "c.png"))
    assert seen == {"checkpoint": Path(solstice_hub.DEFAULT_CHECKPOINT), "size64": None} and toy.calls == []
    text = Image.open(tmp_path / "c.png").text["parameters"]
    assert "Size: 32x32" in text and "64 px" not in text
