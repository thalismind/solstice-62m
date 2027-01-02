"""generate.py --head (solstice_head.py) on the CPU with a toy model and a toy head: the choice by name, the sampler against
the loop of the head repository's sample16.py, and the options it refuses. No downloads, no GPU.

    python -m pytest tests/test_head.py -q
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
import solstice_head as S  # noqa: E402
import solstice_hub  # noqa: E402
import solstice_metadata as SM  # noqa: E402
import train_head as H  # noqa: E402
from test_train_lora_slider import toy_inputs, toy_model  # noqa: E402


def toy_text():
    _, _, pool, tok, mask, _ = toy_inputs(2)
    return tuple(v[:1] for v in (tok, mask, pool)), tuple(v[1:] for v in (tok, mask, pool))


def head_weights(seed):
    g = torch.Generator().manual_seed(seed)
    w = {k: p.detach() + 0.05 * torch.randn(p.shape, generator=g) for k, p in H.Head16(toy_model(), 16, 1).head_items()}
    w["out.weight"] = 0.5 * torch.randn(w["out.weight"].shape, generator=g)
    w["out.bias"] = torch.tensor([0.0, 0.0, 0.0, 0.5])   # some opaque pixels, or every picture would be empty
    return w


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """Toy files for both heads on a fake hub, and a toy Regular and Turbo checkpoint."""
    calls = []
    for i, (file, _) in enumerate(S.HEADS.values()):
        SM.save_safetensors(head_weights(i), tmp_path / file, {
            "model_kind": "head16", "output_size": "16", "modelspec.architecture": "solstice-d62-1224/head16"})
    for name, meta in (("teacher", {"checkpoint": "d62-1224"}), ("old", {"checkpoint": "d62-1211"}),
                       ("turbo", {"checkpoint": "d62-1224", "guidance_distilled": "true"})):
        SM.save_safetensors({"x": torch.zeros(1)}, tmp_path / f"{name}.safetensors", meta)

    def hf_hub_download(repo, file, revision=None):
        calls.append((repo, file, revision))
        return str(tmp_path / file)

    def checkpoint(name=None):
        return tmp_path / "teacher.safetensors" if str(name) == S.TEACHER else Path(name)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    monkeypatch.setattr(solstice_hub, "checkpoint", checkpoint)
    monkeypatch.setattr(G, "TorchBackend", lambda *a: SimpleNamespace(model=toy_model()))
    monkeypatch.setattr(G, "TextEncoder", lambda *a: SimpleNamespace(encode=lambda p: toy_text()))
    return SimpleNamespace(calls=calls, path=tmp_path)


def reference(weights, seed, guidance, steps):
    """sample16.py: its noise, its Heun loop, its conversion."""
    model = H.Head16(toy_model(), 16, 1)
    model.load_state_dict(weights, strict=False)
    model.eval()
    cond, unc = toy_text()
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((1, 4, 16, 16), generator=g)
    z, sc = H.block_noise((1, 4, 16, 16), None, g), torch.zeros_like(x)

    def vel(x, t):
        nonlocal sc
        tt = torch.full((1,), t)
        if t > 0.75 + 1e-5:
            v = model(x, tt, cond[2], cond[0], cond[1], sc=sc, z=z)
        else:
            c, u = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([cond[2], unc[2]]), torch.cat([cond[0], unc[0]]),
                         torch.cat([cond[1], unc[1]]), sc=torch.cat([sc] * 2), z=torch.cat([z] * 2)).chunk(2)
            v = u + guidance * (c - u)
        sc = (x - t * v).clamp(-1, 1)
        return v

    ts = torch.linspace(1, 0, steps + 1).tolist()
    with torch.inference_mode():
        for i, (t0, t1) in enumerate(zip(ts, ts[1:])):
            v = vel(x, t0)
            if i < steps - 1:
                v = 0.5 * (v + vel(x + (t1 - t0) * v, t1))
            x = x + (t1 - t0) * v
    return H.merge_colours(H.to_rgba(x)[0])


def test_names_and_pins():
    assert S.DEFAULT == "16px" and list(S.HEADS) == ["16px", "16px-atlas"]
    assert S.HEADS["16px"] == ("head16.safetensors", "c14cfc088acf090a55c8e6d2a2c740857e0dbede")
    assert all(len(revision) == 40 for _, revision in S.HEADS.values())   # commits, not branches


@pytest.mark.parametrize("name", list(S.HEADS))
def test_draws_what_sample16_draws(toy, name):
    settings = {}
    images = G.generate("apple", head=name, seed=3, steps=4, guidance=3.0, batch=2, device="cpu", settings=settings)
    assert toy.calls == [(S.REPO, *S.HEADS[name])]
    weights = H.read_head(toy.path / S.HEADS[name][0])[0]
    for i, image in enumerate(images):
        assert image.size == (16, 16)
        assert len(np.unique(np.array(image).reshape(-1, 4), axis=0)) > 8   # not an empty or flat picture
        assert np.array_equal(np.array(image), reference(weights, 3 + i, 3.0, 4))
    assert settings == {"steps": 4, "sampler": "heun", "scheduler": "uniform"}


def test_own_file_equals_the_name(toy):
    kw = dict(seed=1, steps=3, device="cpu")
    named, own = G.generate("apple", head="16px", **kw), G.generate("apple", head=toy.path / "head16.safetensors", **kw)
    assert np.array_equal(named, own)
    assert not np.array_equal(named, G.generate("apple", head="16px-atlas", **kw))
    many = G.generate_many(["apple", "pear"], head="16px", per_prompt=2, pack=3, **kw)
    assert [(i, p, s) for i, p, s, _ in many] == [(0, "apple", 1), (0, "apple", 2), (1, "pear", 1), (1, "pear", 2)]
    assert np.array_equal(many[0][3], named)


def test_refuses(toy):
    for kw, text in ((dict(head="17px"), "16px or 16px-atlas"), (dict(head="16px", checkpoint=toy.path / "turbo.safetensors"), "Regular"),
                     (dict(head="16px", checkpoint=toy.path / "old.safetensors"), "d62-1211"),
                     (dict(head="16px", sampler="euler"), "sampler"), (dict(head="16px", engine="flare"), "torch"),
                     (dict(head="16px", cuda_graph=True), "--cuda-graph"),
                     (dict(head="16px", init_image=Image.new("RGBA", (32, 32))), "--init-image")):
        with pytest.raises((ValueError, FileNotFoundError), match=text):
            G.generate("apple", device="cpu", steps=2, **kw)


def run_cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["generate.py", "--device", "cpu", "--prompt", "apple", "--steps", "3", *argv])
    G.main()


def test_command_line(toy, monkeypatch, tmp_path):
    run_cli(monkeypatch, "--head", "--output", str(tmp_path / "a.png"))            # no name: the downscale head
    run_cli(monkeypatch, "--head", "16px-atlas", "--output", str(tmp_path / "b.png"))
    a, b = Image.open(tmp_path / "a.png"), Image.open(tmp_path / "b.png")
    assert a.size == b.size == (16, 16) and not np.array_equal(a, b)
    assert np.array_equal(a, G.generate("apple", head="16px", steps=3, device="cpu"))
    for image, name in ((a, "16px"), (b, "16px-atlas")):
        meta = G.parse_a1111_parameters(image.text["parameters"])
        assert (meta["Head"], meta["Size"], meta["Sampler"]) == (name, "16x16", "Heun")
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "--head", "--palette", "pico8")


def test_without_a_head_nothing_changes(toy, monkeypatch, tmp_path):
    """No --head: the plain path, its default checkpoint and a 32x32 size in the metadata."""
    seen = {}

    def fake(prompt, checkpoint, *a, settings, head, **kw):
        seen.update(checkpoint=checkpoint, head=head)
        settings.update(steps=20, sampler="euler", scheduler="uniform")
        return Image.new("RGBA", (32, 32))

    monkeypatch.setattr(G, "generate", fake)
    run_cli(monkeypatch, "--output", str(tmp_path / "c.png"))
    assert seen == {"checkpoint": Path(solstice_hub.DEFAULT_CHECKPOINT), "head": None} and toy.calls == []
    text = Image.open(tmp_path / "c.png").text["parameters"]
    assert "Size: 32x32" in text and "Head" not in text
