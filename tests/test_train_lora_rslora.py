"""train_lora.py --rslora (rank-stabilised scale alpha / sqrt(rank), Kalajdzievski 2023) on the CPU with a toy
Solstice model: the adapter scale with and without the flag at several ranks and alphas, the forward it gives, and
that a trained rsLoRA file (saved as alpha * sqrt(rank)) gives the same output through generate.merge_lora, the
unmerged-adapter path of scan / sheet / leak, and a warm start. No downloads, no GPU.

    python -m pytest tests/test_train_lora_rslora.py -q
"""
import argparse
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G  # noqa: E402
import train_lora as T  # noqa: E402
from test_train_lora_slider import FakeTexts, sprite_folder, toy_inputs, toy_model  # noqa: E402


def ns(rank, alpha, rslora):
    return argparse.Namespace(rank=rank, alpha=alpha, rslora=rslora)


@pytest.mark.parametrize("rank", [4, 16, 128])
@pytest.mark.parametrize("alpha", [1.5, 4.0, 16.0])
def test_scale_with_and_without_flag(rank, alpha):
    for rslora, want in ((True, alpha / math.sqrt(rank)), (False, alpha / rank)):
        ad = T.add_adapters(toy_model(), rank, T.lora_alpha(ns(rank, alpha, rslora)), "all+pix", "attn+mlp")
        assert all(m.scale == pytest.approx(want, rel=1e-12) for m in ad.values())


def test_default_unchanged_and_rslora_needs_alpha():
    assert T.lora_alpha(ns(128, 0, False)) == 128          # default alpha = rank: scale 1, as before
    assert T.lora_alpha(ns(16, 8, False)) == 8
    with pytest.raises(SystemExit, match="--rslora needs an explicit --alpha"):
        T.lora_alpha(ns(128, 0, True))


@pytest.mark.parametrize("alpha", [1.5, 16.0])
def test_forward_is_alpha_over_sqrt_rank(alpha):
    torch.manual_seed(0)
    rank = 128
    base = nn.Linear(24, 20)
    m = T.LoRALinear(base, rank, T.lora_alpha(ns(rank, alpha, True)))
    with torch.no_grad():
        m.B.normal_(0, 0.1)
        x = torch.randn(5, 24)
        got = m(x) - base(x)
        want = (alpha / math.sqrt(rank)) * (x @ m.A.T @ m.B.T)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def train(tmp_path, monkeypatch, out, extra):
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher",
                        lambda device, lora=None, strength=1.0: toy_model().to(device).requires_grad_(False))
    T.main(["train", "--data", str(tmp_path / "data"), "--prior-dir", str(tmp_path / "prior"), "--out", str(out),
            "--batch", "4", "--warmup", "1", "--lr", "1e-2", "--device", "cpu", "--model", "r80-1202",
            "--rank", "8", "--save", "3", *extra])
    with safe_open(str(out / "lora.safetensors"), framework="pt") as f:
        return f.metadata()


@pytest.mark.parametrize("alpha", [1.5, 16.0])
def test_rslora_file_loads_everywhere(alpha, tmp_path, monkeypatch, capsys):
    sprite_folder(tmp_path / "data", 12, 1.0)
    sprite_folder(tmp_path / "prior", 10, 0.8)
    out = tmp_path / "run"
    meta = train(tmp_path, monkeypatch, out, ["--steps", "4", "--rslora", "--alpha", f"{alpha:g}"])
    assert f"rsLoRA: alpha {alpha:g} / sqrt(8) = scale {alpha / math.sqrt(8):.4g}" in capsys.readouterr().out
    assert float(meta["alpha"]) == alpha * math.sqrt(8) and meta["rank"] == "8"
    assert float(meta["ss_network_alpha"]) == float(meta["alpha"])
    assert (meta["rslora"], meta["rslora_alpha"]) == ("true", f"{alpha:g}")
    assert float(meta["alpha"]) / float(meta["rank"]) == pytest.approx(alpha / math.sqrt(8), rel=1e-12)

    # the training forward: fresh adapters at alpha / sqrt(rank) with the file's A and B
    sd = load_file(str(out / "lora.safetensors"))
    ref = toy_model()
    ad = T.add_adapters(ref, 8, T.lora_alpha(ns(8, alpha, True)), "all", "attn+mlp")
    with torch.no_grad():
        for n, m in ad.items():
            m.A.copy_(sd[f"{n}.A"]); m.B.copy_(sd[f"{n}.B"])
    inp = toy_inputs()
    with torch.no_grad():
        want = ref(*inp[:5], sc=inp[5])
        base = toy_model()(*inp[:5], sc=inp[5])
        assert (want - base).abs().max() > 1e-4               # the trained adapter changes the output
        merged = toy_model()                                    # generate.py --lora (and every alpha / rank loader)
        G.merge_lora(merged, out / "lora.safetensors")
        torch.testing.assert_close(merged(*inp[:5], sc=inp[5]), want, rtol=1e-4, atol=1e-5)
        model, set_strength = T.teacher_with_adapters("cpu", out / "lora.safetensors")   # scan / sheet / leak
        torch.testing.assert_close(model(*inp[:5], sc=inp[5]), want, rtol=0, atol=1e-6)
        set_strength(0.5)
        half = toy_model()
        G.merge_lora(half, out / "lora.safetensors", 0.5)
        torch.testing.assert_close(model(*inp[:5], sc=inp[5]), half(*inp[:5], sc=inp[5]), rtol=1e-4, atol=1e-5)

    # numbered --save file has the same alpha; a warm start continues it with --rslora and the same --alpha
    with safe_open(str(out / "lora_000003.safetensors"), framework="pt") as f:
        assert f.metadata()["alpha"] == meta["alpha"]
    meta2 = train(tmp_path, monkeypatch, tmp_path / "cont",
                  ["--steps", "6", "--rslora", "--alpha", f"{alpha:g}", "--init-lora", str(out / "lora_000003.safetensors")])
    assert meta2["alpha"] == meta["alpha"] and meta2["rslora"] == "true"
    with pytest.raises(SystemExit, match="an rsLoRA file: continue it with --rslora --rank 8"):
        train(tmp_path, monkeypatch, tmp_path / "bad",
              ["--steps", "6", "--alpha", f"{alpha:g}", "--init-lora", str(out / "lora_000003.safetensors")])


def test_plain_run_metadata_unchanged(tmp_path, monkeypatch):
    sprite_folder(tmp_path / "data", 12, 1.0)
    sprite_folder(tmp_path / "prior", 10, 0.8)
    meta = train(tmp_path, monkeypatch, tmp_path / "run", ["--steps", "2"])
    assert (meta["rank"], meta["alpha"]) == ("8", "8") and "rslora" not in meta and "rslora_alpha" not in meta
