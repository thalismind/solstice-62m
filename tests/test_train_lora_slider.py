"""Double-ended slider LoRAs (train_lora.py --neg-dir): the per-sample sign on the adapters, on the CPU with a toy
Solstice model. sign = None is the plain forward bit for bit, sign = -1 equals merging the saved LoRA at strength
-1 (and +1 / 0 likewise, per sample in one batch), and a short slider run trains and writes the slider metadata.
No downloads, no GPU.

    python -m pytest tests/test_train_lora_slider.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate as G  # noqa: E402
import train_lora as T  # noqa: E402
from model import SolsticeGenerator  # noqa: E402

TOY = json.loads((Path(__file__).parent / "toy_distill_config.json").read_text())


def toy_model(seed=0):
    """A toy model whose zero-initialised gates and head are filled in, so every adapter changes the output."""
    torch.manual_seed(seed)
    model = SolsticeGenerator(**TOY["constructor"]).eval()
    with torch.no_grad():
        for p in model.parameters():
            if not p.abs().max():
                p.normal_(0, 0.1)
    return model


def toy_inputs(b=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    c = TOY["constructor"]
    x = torch.randn(b, 4, 32, 32, generator=g)
    t = torch.rand(b, generator=g)
    tok = torch.randn(b, c["text_tokens"], c["text_dim"], generator=g)
    mask = torch.ones(b, c["text_tokens"], dtype=torch.bool)
    mask[0, 5:] = False
    pool = torch.randn(b, c["pool_dim"], generator=g)
    sc = torch.randn(b, 4, 32, 32, generator=g)
    return x, t, pool, tok, mask, sc


def old_forward(self, x):
    """LoRALinear.forward before sliders (train_lora.py at the img2img merge), copied verbatim."""
    y = self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale
    if self.compensate:
        y = y - F.linear(F.linear(x, self.A0.to(x.dtype)), self.B0.to(x.dtype)) * self.scale
    return y


def with_adapters(seed=0, compensate=False):
    model = toy_model(seed)
    ad = T.add_adapters(model, 4, 4, "all+pix", "attn+mlp", init_b=0.5, compensate=compensate, seed=seed)
    with torch.no_grad():   # a trained-looking adapter: B and (for compensate) B - B0 non-zero
        for m in ad.values():
            m.B.add_(torch.randn_like(m.B) * 0.05)
    return model, ad


@pytest.mark.parametrize("compensate", [False, True])
def test_sign_none_is_the_old_forward(compensate, monkeypatch):
    model, _ = with_adapters(compensate=compensate)
    inp = toy_inputs()
    with torch.no_grad():
        new = model(*inp[:5], sc=inp[5])
        monkeypatch.setattr(T.LoRALinear, "forward", old_forward)
        old = model(*inp[:5], sc=inp[5])
    assert torch.equal(new, old)


def test_sign_one_is_the_plain_forward():
    model, _ = with_adapters()
    inp = toy_inputs()
    with torch.no_grad():
        plain = model(*inp[:5], sc=inp[5])
        T.set_sign(model, torch.ones(3))
        signed = model(*inp[:5], sc=inp[5])
    torch.testing.assert_close(signed, plain, rtol=0, atol=1e-6)


@pytest.mark.parametrize("compensate", [False, True])
def test_sign_matches_merging_at_that_strength(compensate, tmp_path):
    """One batch with signs (+1, -1, 0) equals three merged models at strengths +1, -1 and 0 (the base)."""
    model, ad = with_adapters(compensate=compensate)
    path = tmp_path / "lora.safetensors"
    T.save_lora(ad, path, dict(base="toy teacher", rank=4, alpha=4, blocks="all+pix", layers="attn+mlp", trigger="",
                               train_steps=1, train_sprites=1))
    inp = toy_inputs()
    with torch.no_grad():
        T.set_sign(model, torch.tensor([1.0, -1.0, 0.0]))
        signed = model(*inp[:5], sc=inp[5])
        T.set_sign(model, torch.tensor([-1.0, 1.0, 1.0]))
        flipped = model(*inp[:5], sc=inp[5])
    assert (signed - flipped).abs().amax(dim=(1, 2, 3)).min() > 1e-3   # the adapter matters for every sample
    with torch.no_grad():
        for i, s in enumerate((1.0, -1.0, 0.0)):
            merged = toy_model()
            G.merge_lora(merged, path, s)
            ref = merged(*(z[i:i + 1] for z in inp[:5]), sc=inp[5][i:i + 1])
            torch.testing.assert_close(signed[i:i + 1], ref, rtol=1e-4, atol=1e-5)


class FakeTexts(T.Texts):
    """Texts with a fixed random encoding per caption and encoder instead of running text encoders."""

    @staticmethod
    def check(names):
        pass

    def encode(self, name, dtype):
        c = TOY["constructor"]
        seed = 5 + (list(T.G.TEXT_ENCODERS).index(name) if name in T.G.TEXT_ENCODERS else 100)
        g = torch.Generator().manual_seed(seed)
        return (torch.randn(len(self.strings), c["text_tokens"], c["text_dim"], generator=g),
                torch.ones(len(self.strings), c["text_tokens"], dtype=torch.bool),
                torch.randn(len(self.strings), c["pool_dim"], generator=g))


def sprite_folder(path, n, shade):
    path.mkdir()
    rng = np.random.default_rng(0)
    with open(path / "captions.jsonl", "w") as f:
        for i in range(n):
            im = np.zeros((32, 32, 4), np.uint8)
            im[8:24, 8:24, :3] = np.clip(rng.integers(60, 200, 3) * shade, 0, 255)
            im[8:24, 8:24, 3] = 255
            Image.fromarray(im).save(path / f"{i:03d}.png")
            f.write(json.dumps({"file": f"{i:03d}.png", "caption": f"square number {i % 4}"}) + "\n")


def test_slider_run_trains_both_ends(tmp_path, monkeypatch):
    sprite_folder(tmp_path / "light", 12, 1.25)
    sprite_folder(tmp_path / "dark", 12, 0.6)
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher", lambda device, lora=None, strength=1.0: toy_model().to(device).requires_grad_(False))
    out = tmp_path / "run"
    T.main(["train", "--data", str(tmp_path / "light"), "--neg-dir", str(tmp_path / "dark"), "--out", str(out),
            "--steps", "4", "--batch", "4", "--warmup", "1", "--val-frac", "0.25", "--eval-every", "2",
            "--slider-names", "dark,light", "--lr", "1e-2", "--device", "cpu", "--model", "r80-1202"])
    log = [json.loads(line) for line in open(out / "log.jsonl")]
    evals = [r for r in log if "val_plus" in r]
    assert [r["step"] for r in evals] == [0, 2, 4]
    assert evals[0]["val_plus"] == evals[0]["base_plus"] and evals[0]["val_minus"] == evals[0]["base_minus"]
    assert evals[-1]["val_plus"] != evals[0]["val_plus"] and evals[-1]["val_minus"] != evals[0]["val_minus"]
    from safetensors import safe_open
    with safe_open(str(out / "lora.safetensors"), framework="pt") as f:
        meta = f.metadata()
    assert (meta["slider"], meta["slider_minus"], meta["slider_plus"], meta["slider_range"]) == ("true", "dark", "light",
                                                                                                 "-1,1")
    assert meta["prior_preservation"] == "false"


def test_neg_dir_must_match(tmp_path):
    sprite_folder(tmp_path / "a", 4, 1.0)
    sprite_folder(tmp_path / "b", 5, 1.0)
    _, texts, files = T.read_folder(tmp_path / "a", names=True)
    with pytest.raises(SystemExit, match="file names differ"):
        T.read_neg(tmp_path / "b", files, texts)


def test_default_run_unchanged_by_sliders(tmp_path, monkeypatch):
    """A run without --neg-dir writes the same LoRA bit for bit with the pre-slider adapter forward."""
    sprite_folder(tmp_path / "data", 12, 1.0)
    sprite_folder(tmp_path / "prior", 10, 0.8)
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher",
                        lambda device, lora=None, strength=1.0: toy_model().to(device).requires_grad_(False))
    from safetensors.torch import load_file
    runs = []
    for k in range(2):
        if k:
            monkeypatch.setattr(T.LoRALinear, "forward", old_forward)
        out = tmp_path / f"run{k}"
        T.main(["train", "--data", str(tmp_path / "data"), "--prior-dir", str(tmp_path / "prior"), "--out", str(out),
                "--steps", "6", "--batch", "4", "--warmup", "2", "--val-frac", "0.25", "--eval-every", "3",
                "--init-b", "0.3", "--lr", "1e-2", "--device", "cpu", "--model", "r80-1202"])
        runs.append(load_file(str(out / "lora.safetensors")))
    assert runs[0].keys() == runs[1].keys() and all(torch.equal(runs[0][n], runs[1][n]) for n in runs[0])
