"""Paired image-to-image LoRA training (train_lora.py with a pair folder as --data, e.g. doodle -> sprite), on the CPU
with a toy model: both pair layouts (pairs.jsonl and an imagefolder metadata.jsonl with doodle_file_name), the row
sampler against a reference copy of the recipe the published doodle LoRA was trained with (bit for bit, every
--pair-mode), a short run's log and metadata, and a Hugging Face pair dataset. No downloads, no GPU.

    python -m pytest tests/test_train_lora_pairs.py -q
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_lora as T  # noqa: E402
from test_train_lora_hf_dataset import SHA, hub  # noqa: E402,F401  (hub: the fake snapshot_download fixture)
from test_train_lora_slider import FakeTexts, sprite_folder, toy_model  # noqa: E402


def square(rng, filled):
    im = np.zeros((32, 32, 4), np.uint8)
    if filled:
        im[8:24, 8:24, :3] = rng.integers(60, 200, 3)
    else:   # a doodle: the outline only
        im[8:24, 8, :3] = im[8:24, 23, :3] = im[8, 8:24, :3] = im[23, 8:24, :3] = rng.integers(1, 80, 3)
    im[..., 3] = (im[..., :3].astype(int).sum(-1) > 0) * 255
    return im


def pairs_jsonl(path, n, prefix="p"):
    """A pair folder: doodle/ and sprite/ with pairs.jsonl."""
    (path / "doodle").mkdir(parents=True)
    (path / "sprite").mkdir()
    rng = np.random.default_rng(n)
    with open(path / "pairs.jsonl", "w") as f:
        for i in range(n):
            key = f"{prefix}{i:03d}"
            Image.fromarray(square(rng, False)).save(path / "doodle" / f"{key}.png")
            Image.fromarray(square(rng, True)).save(path / "sprite" / f"{key}.png")
            f.write(json.dumps({"key": key, "doodle": f"doodle/{key}.png", "sprite": f"sprite/{key}.png",
                                "caption": f"square number {i % 3}", "style": "lines"}) + "\n")
    return path


def pairs_imagefolder(path, n, prefix="p"):
    """The pair dataset-repo layout: sprite/ and doodle/ subfolders, metadata.jsonl with file_name (the sprite),
    doodle_file_name and text."""
    (path / "doodle").mkdir(parents=True)
    (path / "sprite").mkdir()
    rng = np.random.default_rng(n)
    with open(path / "metadata.jsonl", "w") as f:
        for i in range(n):
            key = f"{prefix}{i:03d}"
            Image.fromarray(square(rng, False)).save(path / "doodle" / f"{key}.png")
            Image.fromarray(square(rng, True)).save(path / "sprite" / f"{key}.png")
            f.write(json.dumps({"file_name": f"sprite/{key}.png", "doodle_file_name": f"doodle/{key}.png",
                                "text": f"square number {i % 3}", "key": key}) + "\n")
    return path


def test_both_layouts_read_the_same(tmp_path):
    a = pairs_jsonl(tmp_path / "a", 5)
    b = pairs_imagefolder(tmp_path / "b", 5)
    assert T.is_pair_folder(a) and T.is_pair_folder(b)
    sprite_folder(tmp_path / "plain", 3, 1.0)
    assert not T.is_pair_folder(tmp_path / "plain")
    ra, rb = T.read_pairs(a), T.read_pairs(b)
    assert np.array_equal(ra[0], rb[0]) and np.array_equal(ra[1], rb[1])
    assert ra[2] == rb[2] == ["square number 0", "square number 1", "square number 2", "square number 0",
                              "square number 1"]
    assert ra[3] == rb[3] == [f"p{i:03d}" for i in range(5)] and all(ra[4])
    assert ra[0].shape == ra[1].shape == (5, 32, 32, 4)


def test_bad_pairs_are_clear_errors(tmp_path):
    d = pairs_jsonl(tmp_path / "d", 2)
    Image.new("RGBA", (64, 64)).save(d / "doodle" / "p001.png")
    with pytest.raises(SystemExit, match="32x32"):
        T.read_pairs(d)
    (d / "sprite" / "p000.png").unlink()
    with pytest.raises(SystemExit, match="missing"):
        T.read_pairs(d)


def reference_pair_inputs(a, D, S, sid, sid_m, idx, gen, eval_mode=False):
    """The row sampler the published doodle LoRA was trained with (modes sc / sde / both = ref / img2img / both),
    kept here verbatim apart from the names of its free variables, so the trainer's version is checked against it."""
    mode = {"ref": "sc", "img2img": "sde", "both": "both"}[a.pair_mode]
    dev = S.device
    b = len(idx)
    dd, ss = D[idx.to(dev)], S[idx.to(dev)]
    if eval_mode:
        flip = torch.zeros(b, dtype=torch.bool)
    else:
        flip = torch.rand(b, generator=gen) < 0.5
    f = flip.to(dev)[:, None, None, None]
    dd = torch.where(f, dd.flip(-1), dd); ss = torch.where(f, ss.flip(-1), ss)
    ids = torch.where(flip, sid_m[idx], sid[idx])
    ref = torch.rand(b, generator=gen) < (1.0 if eval_mode else a.p_ref)
    bridge = torch.zeros(b, dtype=torch.bool)
    if mode in ("sde", "both"):
        bridge = ref & (torch.rand(b, generator=gen) < 0.5) if not eval_mode else torch.ones(b, dtype=torch.bool)
    if not eval_mode:
        ids = torch.where(torch.rand(b, generator=gen) < a.p_empty, torch.zeros_like(ids), ids)
    t = torch.sigmoid(torch.randn(b, generator=gen)).clamp(1e-4, 1 - 1e-4)
    tb = a.t_lo + (a.t_hi - a.t_lo) * torch.rand(b, generator=gen)
    t = torch.where(bridge, tb, t).to(dev)
    eps = torch.randn(ss.shape, generator=gen).to(dev)
    tt = t[:, None, None, None]
    start = torch.where(bridge.to(dev)[:, None, None, None], dd, ss)
    xt = (1 - tt) * start + tt * eps
    target = (xt - ss) / tt
    use_sc = ref.to(dev) if mode in ("sc", "both") else torch.zeros(b, dtype=torch.bool, device=dev)
    return xt, t, ids, target, ss, dd, use_sc


@pytest.mark.parametrize("mode", T.PAIR_MODES)
@pytest.mark.parametrize("eval_mode", [False, True])
def test_rows_match_the_published_recipe(tmp_path, mode, eval_mode):
    sprites, doodles, _, _, _ = T.read_pairs(pairs_jsonl(tmp_path / "d", 12))
    S, D = T.to_x0(sprites, torch.device("cpu")), T.to_x0(doodles, torch.device("cpu"))
    sid, sid_m = torch.arange(1, 13), torch.arange(13, 25)
    a = argparse.Namespace(pair_mode=mode, p_ref=0.9, p_empty=0.1, t_lo=0.3, t_hi=0.9, flow_shift=1.0)
    flip_ok = torch.ones(12, dtype=torch.bool)
    for k in range(5):
        idx = torch.randint(12, (8,), generator=torch.Generator().manual_seed(k))
        ours = T.pair_rows(idx, torch.Generator().manual_seed(100 + k), D, S, sid, sid_m, flip_ok, a, eval_mode)
        ref = reference_pair_inputs(a, D, S, sid, sid_m, idx, torch.Generator().manual_seed(100 + k), eval_mode)
        for x, y in zip(ours, ref):
            assert torch.equal(x, y)
    xt, t, ids, target, ss, dd, use_ref = ours
    if eval_mode:
        assert bool(use_ref.all()) == (mode != "img2img")
        if mode != "ref":   # every eval row starts from the doodle inside [t_lo, t_hi]
            assert bool(((t >= 0.3) & (t <= 0.9)).all())


def test_no_flip_rows_stay_unmirrored(tmp_path):
    sprites, doodles, _, _, _ = T.read_pairs(pairs_jsonl(tmp_path / "d", 6))
    S, D = T.to_x0(sprites, torch.device("cpu")), T.to_x0(doodles, torch.device("cpu"))
    a = argparse.Namespace(pair_mode="both", p_ref=1.0, p_empty=0.0, t_lo=0.3, t_hi=0.9, flow_shift=1.0)
    idx = torch.arange(6).repeat(4)
    _, _, ids, _, ss, _, _ = T.pair_rows(idx, torch.Generator().manual_seed(0), D, S, torch.arange(6),
                                         torch.arange(6) + 100, torch.zeros(6, dtype=torch.bool), a)
    assert torch.equal(ids, idx) and torch.equal(ss, S[idx])


def patch_model(monkeypatch):
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher",
                        lambda device, lora=None, strength=1.0: toy_model().to(device).requires_grad_(False))


def meta_of(path):
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as f:
        return f.metadata()


def test_pair_run_trains_and_records_the_mode(tmp_path, monkeypatch):
    """A few steps of the published doodle recipe (mode both, prior half the batch, keys held out by --val-list)."""
    pairs_jsonl(tmp_path / "pairs", 12)
    sprite_folder(tmp_path / "prior", 6, 0.8)
    (tmp_path / "val.txt").write_text("p002\np007\np011\n")
    patch_model(monkeypatch)
    out = tmp_path / "run"
    T.main(["train", "--data", str(tmp_path / "pairs"), "--prior-dir", str(tmp_path / "prior"), "--out", str(out),
            "--val-list", str(tmp_path / "val.txt"), "--steps", "4", "--batch", "4", "--warmup", "1",
            "--eval-every", "2", "--lr", "1e-2", "--blocks", "all+pix", "--device", "cpu", "--model", "r80-1202"])
    log = [json.loads(line) for line in open(out / "log.jsonl")]
    evals = [r for r in log if "val" in r]
    assert [r["step"] for r in evals] == [0, 2, 4]
    assert all(set(r) == {"step", "val", "train_fixed", "val_by_encoder", "rel_delta"} for r in evals)
    assert evals[0]["rel_delta"] == 0 and evals[-1]["rel_delta"] > 0 and evals[-1]["val"] != evals[0]["val"]
    meta = meta_of(out / "lora.safetensors")
    assert (meta["pair_mode"], meta["pair_t_lo"], meta["pair_t_hi"], meta["pair_p_ref"]) == ("both", "0.3", "0.9", "0.9")
    assert meta["train_sprites"] == "9" and meta["prior_preservation"] == "true"
    assert meta_of(out / "lora_000002.safetensors")["pair_mode"] == "both"
    assert "slider" not in meta and not any(str(tmp_path) in v for v in meta.values())


@pytest.mark.parametrize("mode", ["img2img", "ref"])
def test_pair_modes_without_prior(tmp_path, monkeypatch, mode):
    pairs_imagefolder(tmp_path / "pairs", 8)
    patch_model(monkeypatch)
    out = tmp_path / "run"
    T.main(["train", "--data", str(tmp_path / "pairs"), "--out", str(out), "--pair-mode", mode, "--t-lo", "0.4",
            "--t-hi", "0.8", "--p-ref", "1", "--prior-frac", "0", "--steps", "2", "--batch", "4", "--warmup", "1",
            "--device", "cpu", "--model", "r80-1202"])
    meta = meta_of(out / "lora.safetensors")
    assert (meta["pair_mode"], meta["pair_t_lo"], meta["pair_t_hi"], meta["pair_p_ref"]) == (mode, "0.4", "0.8", "1")
    assert meta["prior_preservation"] == "false" and meta["train_sprites"] == "8"


def test_pairs_refuse_slider_and_bad_t(tmp_path, monkeypatch):
    pairs_jsonl(tmp_path / "pairs", 4)
    sprite_folder(tmp_path / "neg", 4, 1.0)
    patch_model(monkeypatch)
    base = ["train", "--data", str(tmp_path / "pairs"), "--out", str(tmp_path / "run"), "--steps", "1",
            "--device", "cpu", "--model", "r80-1202"]
    with pytest.raises(SystemExit, match="does not combine"):
        T.main(base + ["--neg-dir", str(tmp_path / "neg")])
    with pytest.raises(SystemExit, match="t-lo"):
        T.main(base + ["--t-lo", "0.9", "--t-hi", "0.3"])


def pair_repo(root):
    """The pair dataset repo: data/train and data/validation, each sprite/ + doodle/ + metadata.jsonl."""
    pairs_imagefolder(root / "data" / "train", 10, "t")
    pairs_imagefolder(root / "data" / "validation", 3, "v")
    (root / "dataset_info.json").write_text(json.dumps({"kind": "pairs", "trigger": "", "pair_mode": "both",
                                                        "layout": "imagefolder-pairs-v1"}))
    return root


def test_hf_pair_dataset(hub, tmp_path, monkeypatch):  # noqa: F811
    pair_repo(hub.root)
    patch_model(monkeypatch)
    out = tmp_path / "run"
    T.main(["train", "--data", "hf:Owner/solstice-doodle-dataset", "--out", str(out), "--steps", "2", "--batch", "4",
            "--warmup", "1", "--eval-every", "2", "--prior-frac", "0", "--device", "cpu", "--model", "r80-1202"])
    meta = meta_of(out / "lora.safetensors")
    assert meta["dataset_repo"] == "Owner/solstice-doodle-dataset" and meta["dataset_revision"] == SHA
    assert meta["pair_mode"] == "both" and meta["train_sprites"] == "10"
    evals = [json.loads(line) for line in open(out / "log.jsonl") if '"val"' in line]
    assert [r["step"] for r in evals] == [0, 2]
