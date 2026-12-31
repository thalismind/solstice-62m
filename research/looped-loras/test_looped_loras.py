"""research/looped-loras on the CPU with a toy model: --variant plain trains exactly what train_lora.py trains, each
pass reads its own gate, the per-pass strengths and saved files do what they say, and a short run of each variant
works. No downloads, no GPU.

    python -m pytest research/looped-loras/test_looped_loras.py -q
"""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "research/looped-loras")]
import evaluate as E  # noqa: E402
import looped as L  # noqa: E402
import train as R  # noqa: E402
from test_train_lora_slider import FakeTexts, sprite_folder, toy_inputs, toy_model  # noqa: E402

T = L.T
ORIGINAL = {"train": T.train, "scan": T.scan}


def fill(adapters):
    with torch.no_grad():
        for i, m in enumerate(adapters.values()):
            m.B.normal_(0, 0.05, generator=torch.Generator().manual_seed(i))


def run(model, inputs):
    with torch.no_grad():
        return model(*inputs[:5], sc=inputs[5])


@pytest.fixture
def toys(tmp_path, monkeypatch):
    sprite_folder(tmp_path / "data", 12, 1.0)
    sprite_folder(tmp_path / "prior", 10, 0.8)
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher", lambda device, *_: toy_model().to(device).requires_grad_(False))
    for name, function in ORIGINAL.items():
        monkeypatch.setattr(T, name, function)
    return tmp_path


def options(toys, out):
    return ["--data", str(toys / "data"), "--prior-dir", str(toys / "prior"), "--out", str(toys / out), "--steps", "6",
            "--batch", "4", "--warmup", "2", "--val-frac", "0.25", "--eval-every", "3", "--lr", "1e-2", "--device", "cpu",
            "--model", "d62-1224", "--blocks", "all+pix", "--rank", "4"]


def test_plain_is_the_release_trainer(toys):
    from safetensors.torch import load_file
    T.main(["train", *options(toys, "release")])
    R.main(["--variant", "plain", *options(toys, "plain")])
    a, b = (load_file(str(toys / d / "lora.safetensors")) for d in ("release", "plain"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert any(v.abs().max() > 0 for k, v in a.items() if k.endswith(".B"))
    val = [[r["val"] for r in map(json.loads, open(toys / d / "log.jsonl")) if "val" in r] for d in ("release", "plain")]
    assert val[0] == val[1] and len(val[0]) == 3


@pytest.mark.parametrize("variant", ["gates", "embeddings"])
def test_variants_train_and_reload(toys, variant):
    R.main(["--variant", variant, "--loop-lr", "5", *options(toys, variant)])
    model = toy_model()
    before = L.embeddings_of(model)
    adapters, meta = L.load(model, toys / variant / "lora.safetensors")
    assert meta["variant"] == variant
    gates = [m.gate for m in adapters.values() if m.gate is not None]
    if variant == "gates":
        assert len(gates) == sum(L.passes(model, n) > 1 for n in adapters)
        assert any(not torch.equal(g[0], g[1]) for g in gates)
    else:
        assert not gates and all((getattr(model, n).weight != w).any() for n, w in before.items())
    looped = run(model, toy_inputs())
    L.average_passes(model, adapters, before)
    assert not torch.equal(run(model, toy_inputs()), looped)


def test_each_pass_has_its_own_gate():
    """Gates all at 1 are the ordinary LoRA; a gate of 0 in one pass is the LoRA switched off in that pass."""
    outputs = {}
    for kind in ("plain", "ones", "zero", "off"):
        model = toy_model()
        torch.manual_seed(3)
        adapters = L.attach(model, 4, 4, gates=kind in ("ones", "zero"))
        fill(adapters)
        with torch.no_grad():
            for m in adapters.values():
                if m.stack == "bottleneck" and kind == "zero":
                    m.gate[1] = 0
                if m.stack == "bottleneck" and kind == "off":
                    m.strength[1] = 0.0
        outputs[kind] = run(model, toy_inputs())
    assert torch.equal(outputs["plain"], outputs["ones"])
    torch.testing.assert_close(outputs["zero"], outputs["off"])
    assert (outputs["zero"] - outputs["plain"]).abs().max() > 1e-4


def test_ordinary_file_loads_the_same_as_generate(tmp_path):
    """An ordinary LoRA attached here gives what generate.py's merged weights give."""
    model = toy_model()
    torch.manual_seed(3)
    adapters = L.attach(model, 4, 8)
    fill(adapters)
    L.save(tmp_path / "x.safetensors", adapters, dict(rank=4, alpha=8, blocks="all+pix", layers="attn+mlp"))
    merged = toy_model()
    T.G.merge_lora(merged, tmp_path / "x.safetensors")
    torch.testing.assert_close(run(model, toy_inputs()), run(merged, toy_inputs()), rtol=1e-4, atol=1e-5)


def test_evaluate(toys, tmp_path):
    R.main(["--variant", "gates", *options(toys, "gates")])
    R.main(["--variant", "plain", *options(toys, "plain")])
    gates, plain = (str(toys / d / "lora.safetensors") for d in ("gates", "plain"))
    data = ["--data", str(toys / "data"), "--val-frac", "0.25", "--device", "cpu", "--model", "d62-1224"]
    passes = E.main(["passes", "--lora", gates, *data])["loras"][gates]
    assert "core pass 2" in passes and "decoder, every pass" in passes and "encoder and pixel blocks" in passes
    compared = E.main(["compare", "--drift-data", str(toys / "prior"), "--lora", gates, *data])["loras"][gates]
    assert {"loss", "drift", "passes averaged"} <= compared.keys()
    # an ordinary LoRA scores what train_lora.py's own scan gives it
    ours = E.main(["compare", "--lora", plain, *data])["loras"][plain]
    assert "passes averaged" not in ours
    T.scan = ORIGINAL["scan"]
    T.main(["scan", "--lora", plain, "--strengths", "1", "--out", str(tmp_path / "scan.jsonl"), *data])
    assert ours["loss"] == pytest.approx(json.loads((tmp_path / "scan.jsonl").read_text())["val"]["1"], abs=1e-6)


def test_unsupported_options_are_refused(toys):
    with pytest.raises(SystemExit, match="--compile"):
        R.main(["--variant", "gates", *options(toys, "x"), "--compile", "default"])
