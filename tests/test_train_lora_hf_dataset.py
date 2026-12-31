"""train_lora.py --data hf:OWNER/NAME[@REVISION] (a Hugging Face imagefolder dataset repo), on the CPU with a toy
model: the download call, the layout (data/train, data/validation, data/prior, or a plain imagefolder at the root),
per-row flip, the dataset_info.json trigger as the default --trigger, `sheet --prompts hf:...`, and the repo id and
commit in the LoRA's metadata. snapshot_download is replaced by a fake that returns a folder in a temp dir: no
downloads, no network, no GPU.

    python -m pytest tests/test_train_lora_hf_dataset.py -q
"""
import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_lora as T  # noqa: E402
from test_train_lora_slider import FakeTexts, toy_model  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"


def split(path, n, prefix, flips=None, caption="square number"):
    """An imagefolder split: n 32x32 PNGs and a metadata.jsonl ({"file_name", "text"}, optional "flip")."""
    path.mkdir(parents=True)
    rng = np.random.default_rng(len(prefix) + n)
    with open(path / "metadata.jsonl", "w") as f:
        for i in range(n):
            im = np.zeros((32, 32, 4), np.uint8)
            im[8:24, 8:24, :3] = rng.integers(60, 200, 3)
            im[8:24, 8:24, 3] = 255
            name = f"{prefix}{i:03d}.png"
            Image.fromarray(im).save(path / name)
            rec = {"file_name": name, "text": f"{caption} {i % 3}"}
            if flips and i in flips:
                rec["flip"] = flips[i]
            f.write(json.dumps(rec) + "\n")


def solstice_repo(root, trigger="yor style", validation=True, prior=False):
    """The layout of the published LoRA dataset repos (imagefolder-v1)."""
    root.mkdir(parents=True)
    split(root / "data" / "train", 10, "t", flips={1: False, 2: True})
    if validation:
        split(root / "data" / "validation", 3, "v", flips={0: False})
    if prior:
        split(root / "data" / "prior", 5, "p", caption="ordinary sprite")
    (root / "prompts.txt").write_text("yor style, red apple\n# comment\nblue sword\n")
    (root / "dataset_info.json").write_text(json.dumps({"solstice_lora": "yor", "trigger": trigger,
                                                        "steps_published": 1500, "layout": "imagefolder-v1"}))
    (root / "README.md").write_text("# test\n")
    return root


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake huggingface_hub: snapshot_download returns <tmp>/snapshots/<SHA> and records its arguments."""
    snap = tmp_path / "hub" / "snapshots" / SHA
    calls = []

    def snapshot_download(**kw):
        calls.append(kw)
        return str(snap)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    return types.SimpleNamespace(root=snap, calls=calls)


def ns(**kw):
    d = dict(data="hf:Owner/solstice-yor-lora-dataset", trigger=None, val_list="", val_frac=0.0, prior_dir="",
             prior_frac=0.5, neg_dir="", seed=0)
    d.update(kw)
    return argparse.Namespace(**d)


def test_snapshot_call_and_revision(hub):
    hub.root.mkdir(parents=True)
    root, repo, sha = T.hf_snapshot("hf:Owner/name@v1")
    assert (root, repo, sha) == (hub.root, "Owner/name", SHA)
    assert hub.calls[-1] == {"repo_id": "Owner/name", "repo_type": "dataset", "revision": "v1"}
    T.hf_snapshot("hf:Owner/name")
    assert hub.calls[-1]["revision"] is None
    for bad in ("hf:name", "hf:", "hf:a/b/c"):
        with pytest.raises(SystemExit, match="OWNER/NAME"):
            T.hf_snapshot(bad)


def test_train_and_validation_splits(hub, capsys):
    solstice_repo(hub.root, prior=True)
    a = ns()
    T.open_data(a)
    assert a.data == str(hub.root / "data" / "train") and a.trigger == "yor style"
    assert a.prior_dir == str(hub.root / "data" / "prior")
    assert a.dataset_meta == {"dataset_repo": "Owner/solstice-yor-lora-dataset", "dataset_revision": SHA}
    assert "from the dataset's dataset_info.json" in capsys.readouterr().out
    images, texts, files, flips = T.read_data(a)
    assert images.shape == (13, 32, 32, 4) and len(texts) == len(files) == len(flips) == 13
    assert files[:2] == ["t000.png", "t001.png"] and files[10:] == ["v000.png", "v001.png", "v002.png"]
    assert flips[1] is False and flips[2] is True and flips[0] is True and flips[10] is False
    keep, val = T.split_val(files, a)
    assert list(val) == [10, 11, 12] and list(keep) == list(range(10))


def test_trigger_given_wins(hub, capsys):
    solstice_repo(hub.root)
    a = ns(trigger="other words")
    T.open_data(a)
    assert a.trigger == "other words" and "(--trigger)" in capsys.readouterr().out
    a = ns(trigger="")   # explicit trigger-free
    T.open_data(a)
    assert a.trigger == ""


def test_val_list_or_frac_replace_the_validation_split(hub, tmp_path):
    solstice_repo(hub.root)
    for kw in (dict(val_frac=0.2), dict(val_list=str(tmp_path / "v.txt"))):
        (tmp_path / "v.txt").write_text("t003.png\n")
        a = ns(**kw)
        T.open_data(a)
        _, _, files, _ = T.read_data(a)
        assert len(files) == 10 and not getattr(a, "val_names", None)
    _, val = T.split_val(files, a)
    assert [files[i] for i in val] == ["t003.png"]


def test_plain_imagefolder_at_the_root(hub):
    split(hub.root, 4, "x")
    with open(hub.root / "metadata.jsonl", "a") as f:   # a file name in a subfolder
        sub = hub.root / "images"
        sub.mkdir()
        Image.fromarray(np.zeros((32, 32, 4), np.uint8)).save(sub / "deep.png")
        f.write(json.dumps({"file_name": "images/deep.png", "text": "deep square"}) + "\n")
    a = ns()
    T.open_data(a)
    assert a.data == str(hub.root) and a.trigger == "" and a.data_val == ""
    images, texts, files, flips = T.read_data(a)
    assert files == ["images/deep.png", "x000.png", "x001.png", "x002.png", "x003.png"]
    assert texts[0] == "deep square" and all(flips)


def test_no_layout_is_a_clear_error(hub):
    hub.root.mkdir(parents=True)
    (hub.root / "data.parquet").write_bytes(b"")
    with pytest.raises(SystemExit, match="imagefolder"):
        T.open_data(ns())


def test_local_folder_unchanged(tmp_path):
    split(tmp_path / "s", 3, "s")
    a = ns(data=str(tmp_path / "s"))
    T.open_data(a)
    assert a.data == str(tmp_path / "s") and a.trigger == "" and a.dataset_meta == {}


def test_sheet_prompts_from_repo(hub, tmp_path):
    solstice_repo(hub.root)
    assert T.hf_prompts("hf:Owner/solstice-yor-lora-dataset") == hub.root / "prompts.txt"
    assert T.hf_prompts(str(tmp_path / "p.txt")) == str(tmp_path / "p.txt")


def test_train_run_records_repo_and_commit(hub, tmp_path, monkeypatch):
    solstice_repo(hub.root)
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher",
                        lambda device, lora=None, strength=1.0: toy_model().to(device).requires_grad_(False))
    out = tmp_path / "run"
    T.main(["train", "--data", "hf:Owner/solstice-yor-lora-dataset@main", "--out", str(out), "--steps", "2",
            "--batch", "4", "--warmup", "1", "--eval-every", "2", "--prior-frac", "0", "--lr", "1e-2",
            "--device", "cpu", "--model", "r80-1202"])
    assert hub.calls[-1]["revision"] == "main"
    from safetensors import safe_open
    with safe_open(str(out / "lora.safetensors"), framework="pt") as f:
        meta = f.metadata()
    assert meta["dataset_repo"] == "Owner/solstice-yor-lora-dataset" and meta["dataset_revision"] == SHA
    assert meta["trigger"] == "yor style" and meta["train_sprites"] == "10"
    assert not any(str(tmp_path) in v for v in meta.values())   # no local paths
    evals = [json.loads(line) for line in open(out / "log.jsonl") if '"val"' in line]
    assert [r["step"] for r in evals] == [0, 2]
