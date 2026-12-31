"""Sliders from Hugging Face slider dataset repos (data/plus/ and data/minus/, each with train/ and validation/) and
`train_lora.py flip-slider`, on the CPU with a toy model. snapshot_download is faked: no downloads, no GPU.

    python -m pytest tests/test_train_lora_slider_repo.py -q
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as G  # noqa: E402
import train_lora as T  # noqa: E402
from test_train_lora_hf_dataset import SHA, hub, ns, split  # noqa: E402,F401
from test_train_lora_slider import FakeTexts, toy_inputs, toy_model, with_adapters  # noqa: E402


def slider_repo(root, validation=True, plain=True):
    """The slider dataset repo layout: one config per end (plus, minus, optional plain), same file names and
    captions in each, dataset_info.json slider_names."""
    for side in ("plus", "minus") + (("plain",) if plain else ()):
        split(root / "data" / side / "train", 8, "s")
        if validation:
            split(root / "data" / side / "validation", 3, "v")
    (root / "dataset_info.json").write_text(json.dumps({"kind": "sliders", "trigger": "", "layout": "imagefolder-v1",
                                                        "slider_names": {"minus": "dark", "plus": "light"}}))
    return root


def test_open_data_finds_both_ends(hub):  # noqa: F811
    slider_repo(hub.root)
    a = ns(data="hf:Owner/solstice-light-slider-dataset", prior_frac=0.0, slider_names="")
    T.open_data(a)
    d = hub.root / "data"
    assert a.data == str(d / "plus" / "train") and a.neg_dir == str(d / "minus" / "train")
    assert a.data_val == str(d / "plus" / "validation") and a.neg_val == str(d / "minus" / "validation")
    assert a.slider_names == "dark,light" and a.trigger == ""
    images, texts, files, _ = T.read_data(a)
    neg = T.read_neg_data(a, files, texts)
    assert len(neg) == len(images) == 11 and files[8:] == ["v000.png", "v001.png", "v002.png"]
    keep, val = T.split_val(files, a)
    assert list(val) == [8, 9, 10]


def test_given_names_and_neg_dir_win(hub, tmp_path):  # noqa: F811
    slider_repo(hub.root)
    a = ns(data="hf:Owner/x", prior_frac=0.0, slider_names="cool,warm")
    T.open_data(a)
    assert a.slider_names == "cool,warm"
    split(tmp_path / "mine", 8, "s")   # an explicit --neg-dir with the repo's validation split: refused as before
    a = ns(data="hf:Owner/x", prior_frac=0.0, slider_names="", neg_dir=str(tmp_path / "mine"))
    T.open_data(a)
    assert a.neg_dir == str(tmp_path / "mine") and a.neg_val == ""
    with pytest.raises(SystemExit, match="matching file names"):
        T.read_data(a)


def test_val_frac_uses_train_folders_only(hub):  # noqa: F811
    slider_repo(hub.root)
    a = ns(data="hf:Owner/x", prior_frac=0.0, slider_names="", val_frac=0.25)
    T.open_data(a)
    assert a.data_val == "" and a.neg_val == ""
    images, texts, files, _ = T.read_data(a)
    assert len(T.read_neg_data(a, files, texts)) == len(images) == 8


def test_slider_repo_run(hub, tmp_path, monkeypatch):  # noqa: F811
    slider_repo(hub.root)
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher",
                        lambda device, lora=None, strength=1.0: toy_model().to(device).requires_grad_(False))
    out = tmp_path / "run"
    T.main(["train", "--data", "hf:Owner/solstice-light-slider-dataset", "--out", str(out), "--steps", "4",
            "--batch", "4", "--warmup", "1", "--eval-every", "2", "--lr", "1e-2", "--device", "cpu",
            "--model", "r80-1202"])
    evals = [json.loads(line) for line in open(out / "log.jsonl") if '"val_plus"' in line]
    assert [r["step"] for r in evals] == [0, 2, 4]
    from safetensors import safe_open
    with safe_open(str(out / "lora.safetensors"), framework="pt") as f:
        meta = f.metadata()
    assert (meta["slider"], meta["slider_minus"], meta["slider_plus"]) == ("true", "dark", "light")
    assert meta["dataset_repo"] == "Owner/solstice-light-slider-dataset" and meta["dataset_revision"] == SHA
    assert meta["train_sprites"] == "8" and meta["prior_preservation"] == "false"


def test_flip_slider(tmp_path):
    """+1 of the flipped file is exactly -1 of the original; names swap and the range mirrors."""
    model, ad = with_adapters()
    src, dst = tmp_path / "shade.safetensors", tmp_path / "flatten.safetensors"
    T.save_lora(ad, src, dict(base="toy teacher", rank=4, alpha=4, blocks="all+pix", layers="attn+mlp", trigger="",
                              train_steps=1, train_sprites=1, slider="true", slider_minus="flat",
                              slider_plus="shaded", slider_range="-1,1.5"))
    T.main(["flip-slider", "--lora", str(src), "--out", str(dst), "--name", "flatten"])
    from safetensors import safe_open
    with safe_open(str(dst), framework="pt") as f:
        meta = f.metadata()
    assert (meta["slider_minus"], meta["slider_plus"], meta["slider_range"]) == ("shaded", "flat", "-1.5,1")
    assert meta["slider_flipped"] == "true" and meta["ss_output_name"] == "flatten"
    inp = toy_inputs()
    with torch.no_grad():
        a, b = toy_model(), toy_model()
        G.merge_lora(a, dst, 1.0)
        G.merge_lora(b, src, -1.0)
        torch.testing.assert_close(a(*inp[:5], sc=inp[5]), b(*inp[:5], sc=inp[5]), rtol=0, atol=1e-6)
    T.main(["flip-slider", "--lora", str(src), "--out", str(dst), "--range", "0,1.25"])
    with safe_open(str(dst), framework="pt") as f:
        assert f.metadata()["slider_range"] == "0,1.25"
    T.save_lora(ad, src, dict(base="toy teacher", rank=4, alpha=4, blocks="all+pix", layers="attn+mlp", trigger="",
                              train_steps=1, train_sprites=1))
    with pytest.raises(SystemExit, match="not a slider"):
        T.main(["flip-slider", "--lora", str(src), "--out", str(dst)])
