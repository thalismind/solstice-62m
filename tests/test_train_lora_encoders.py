"""train_lora.py --text-encoder (training on several text encoders at once), on the CPU with a toy model and fake
encodings: the option's parsing and defaults, the encoder drawn for each row, a single-encoder run against the code
before the option, sliders, tile sets, pairs, continued runs and the metadata. No downloads, no GPU.

    python -m pytest tests/test_train_lora_encoders.py -q
"""

import argparse
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import train_lora as T  # noqa: E402
from test_train_lora_pairs import pairs_jsonl  # noqa: E402
from test_train_lora_slider import FakeTexts, sprite_folder, toy_model  # noqa: E402

NAMES = ["t5gemma-fp8", "prism-60m", "prism-140m"]


class OldTexts:
    """Texts.ids / get before --text-encoder, verbatim, on FakeTexts' t5gemma encodings. It takes no encoder rows: a
    run that asks for them fails."""

    def __init__(self, captions, device, encoders=None):
        assert encoders in (None, ["t5gemma"])
        t = FakeTexts(captions, device, ["t5gemma"])
        self.where, self.device = t.where, device
        self.tok, self.mask, self.pool = t.sets[0]

    def ids(self, strings):
        return torch.tensor([self.where[s] for s in strings])

    def get(self, ids):
        return (T.to_device(self.tok[ids], self.device).float(), T.to_device(self.mask[ids], self.device),
                T.to_device(self.pool[ids], self.device).float())


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "ENCODERS", [("t5gemma", 1.0)])
    monkeypatch.setattr(T, "load_teacher",
                        lambda device, lora=None, strength=1.0: toy_model().to(device).requires_grad_(False))
    sprite_folder(tmp_path / "data", 12, 1.0)
    sprite_folder(tmp_path / "prior", 10, 0.8)

    def train(name, *extra, data="data", prior=True):
        out = tmp_path / name
        T.main(["train", "--data", str(tmp_path / data), "--out", str(out), "--batch", "4", "--warmup", "2",
                "--lr", "1e-2", "--device", "cpu", "--model", "r80-1202", "--val-frac", "0.25", "--eval-every", "3",
                "--steps", "6", *(["--prior-dir", str(tmp_path / "prior")] if prior else []), *extra])
        return out
    return train


def lora(path):
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, f.metadata()


def evals(out):
    return [r for r in map(json.loads, open(out / "log.jsonl")) if "val" in r]


def recorded_batches(monkeypatch):
    """Every training batch's (ids, enc, tokens, mask, pool)."""
    seen, get = [], FakeTexts.get

    def spy(self, ids, enc=None):
        out = get(self, ids, enc)
        if enc is not None:
            seen.append((ids, enc, *out, self))
        return out
    monkeypatch.setattr(FakeTexts, "get", spy)
    return seen


# --- the option -------------------------------------------------------------------------------------
def test_parse():
    assert T.parse_encoders("mixed") == [("t5gemma-fp8", 0.5), ("prism-60m", 0.25), ("prism-140m", 0.25)]
    assert T.parse_encoders("prism-60m") == [("prism-60m", 1.0)]
    assert T.parse_encoders("t5gemma, prism-60m") == [("t5gemma", 0.5), ("prism-60m", 0.5)]
    assert T.parse_encoders("ThalisAI/some-encoder=0.8,prism-60m=0.2")[0] == ("ThalisAI/some-encoder", 0.8)
    third = T.parse_encoders("t5gemma-fp8=0.33,prism-60m=0.33,prism-140m=0.33")
    assert sum(x for _, x in third) == pytest.approx(1)
    for spec in ("mixed", "prism-60m", "t5gemma=0.7,prism-60m=0.3"):   # what a file records reads back the same
        assert T.parse_encoders(T.format_encoders(T.parse_encoders(spec))) == T.parse_encoders(spec)


@pytest.mark.parametrize("spec, message", [
    ("t5gema", "unknown encoder 't5gema'"), ("fp8", "unknown encoder"), (",", "no encoder"),
    ("t5gemma=0.5,prism-60m", "every encoder a share"), ("t5gemma=0.5,prism-60m=0.4", "add up to 1"),
    ("t5gemma=1.5,prism-60m=-0.5", "above 0"), ("t5gemma=0,prism-60m=1", "above 0"), ("t5gemma=nan", "above 0"),
    ("t5gemma=half,prism-60m=0.5", "not a number"), ("prism-60m,prism-60m", "listed twice")])
def test_bad_specs(spec, message):
    with pytest.raises(SystemExit, match=message):
        T.parse_encoders(spec)


def test_metadata_never_holds_a_path(tmp_path):
    (tmp_path / "my-encoder").mkdir()
    text = T.format_encoders(T.parse_encoders(f"{tmp_path}/my-encoder=0.5,prism-60m=0.5"))
    assert text == "my-encoder=0.5,prism-60m=0.5"


def test_defaults(tmp_path):
    def chosen(cmd, **kw):
        return T.format_encoders(T.choose_encoders(argparse.Namespace(cmd=cmd, **kw)))
    assert chosen("train") == T.MIXED
    assert chosen("train", text_encoder="t5gemma") == "t5gemma"
    assert chosen("train", text_encoder_dtype="fp8") == "t5gemma"   # commands written before --text-encoder
    meta = dict(base="d62-1224 teacher", rank=1, alpha=1, blocks="all", layers="attn+mlp")
    for name, extra in (("old", {}), ("new", {"text_encoders": T.MIXED})):
        T.SM.save_safetensors({"x.A": torch.zeros(1, 2), "x.B": torch.zeros(2, 1)}, tmp_path / f"{name}.safetensors",
                              {**meta, **extra})
    old, new = tmp_path / "old.safetensors", tmp_path / "new.safetensors"
    assert chosen("train", init_lora=str(old)) == "t5gemma" and chosen("train", init_lora=str(new)) == T.MIXED
    for cmd in ("scan", "sheet", "leak", "reduce"):
        assert chosen(cmd, lora=[old]) == "t5gemma" and chosen(cmd, lora=[new, old]) == "t5gemma-fp8"
        assert chosen(cmd, lora=new, text_encoder="prism-60m") == "prism-60m"
        assert chosen(cmd, lora=new, text_encoder_dtype="bf16") == "t5gemma"
        with pytest.raises(SystemExit, match="one text encoder"):
            chosen(cmd, lora=[new], text_encoder="mixed")
    with pytest.raises(SystemExit, match="text-encoder-dtype"):
        chosen("train", text_encoder="mixed", text_encoder_dtype="bf16")


def test_encoder_that_does_not_load(monkeypatch):
    def gone(name, revision=None):
        raise OSError("404 Client Error")
    monkeypatch.setattr(T.G, "_is_prism", gone)
    with pytest.raises(SystemExit, match=r"could not load t5gemma-fp8 \(OSError: 404"):
        T.Texts(["a"], torch.device("cpu"), NAMES)   # before any encoder is loaded
    assert "gated" in T.encoder_error("t5gemma", OSError("401"))


# --- rows -------------------------------------------------------------------------------------------
def test_row_shares():
    enc = T.parse_encoders("mixed")
    k = T.draw_encoders(enc, 200_000, torch.Generator().manual_seed(0))
    share = torch.bincount(k, minlength=3) / len(k)
    assert share.tolist() == pytest.approx([0.5, 0.25, 0.25], abs=0.005)
    tiles = T.draw_encoders(enc, 64, torch.Generator().manual_seed(0), group=16).reshape(4, 16)
    assert (tiles == tiles[:, :1]).all() and len(tiles.unique()) > 1


def test_rows_come_whole_from_their_encoder():
    text = FakeTexts(["a", "b", "c"], torch.device("cpu"), NAMES)
    for k in range(3):   # masks that differ by encoder, so a row with another encoder's mask shows
        text.sets[k][1][:, k + 1:] = False
    before = [[x.clone() for x in s] for s in text.sets]
    ids, enc = torch.tensor([1, 2, 3, 0, 1, 1]), torch.tensor([0, 1, 2, 2, 1, 0])
    got = text.get(ids, enc)
    for i, (j, k) in enumerate(zip(ids, enc)):
        for x, y in zip(got, before[k]):
            assert torch.equal(x[i], y[j])
    assert all(torch.equal(x, y) for s, b in zip(text.sets, before) for x, y in zip(s, b))   # the cache is untouched
    for x, y in zip(text.get(ids), before[0]):
        assert torch.equal(x, y[ids])
    for x, y in zip(text.only(2).get(ids), before[2]):
        assert torch.equal(x, y[ids])


# --- runs -------------------------------------------------------------------------------------------
def test_single_encoder_run_is_unchanged(toy, monkeypatch):
    """--text-encoder t5gemma writes the LoRA, losses and validation of the code before the option, bit for bit."""
    new = toy("new", "--text-encoder", "t5gemma")
    monkeypatch.setattr(T, "Texts", OldTexts)
    old = toy("old", "--text-encoder", "t5gemma")
    (a, ma), (b, _) = lora(new / "lora.safetensors"), lora(old / "lora.safetensors")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert evals(new) == evals(old) and "val_by_encoder" not in evals(new)[0]
    assert ma["text_encoders"] == "t5gemma"


def test_mixed_is_the_default(toy, monkeypatch):
    seen = recorded_batches(monkeypatch)
    out = toy("run", "--p-empty", "0.3")
    (_, meta), rows = lora(out / "lora.safetensors"), evals(out)
    assert meta["text_encoders"] == T.MIXED == lora(out / "lora_000003.safetensors")[1]["text_encoders"]
    for r in rows:
        assert list(r["val_by_encoder"]) == NAMES and r["val_by_encoder"]["t5gemma-fp8"] == r["val"]
        assert len(set(r["val_by_encoder"].values())) == 3
    assert len(seen) == 6 and {int(k) for s in seen for k in s[1]} == {0, 1, 2}
    # the sprites, captions and dropout are those of a single-encoder run with the same seed
    mixed_ids, single_ids, spied = [s[0] for s in seen], [], FakeTexts.get

    def spy(self, ids, enc=None):
        if torch.is_grad_enabled():
            single_ids.append(ids)
        return spied(self, ids, enc)
    monkeypatch.setattr(FakeTexts, "get", spy)
    toy("single", "--text-encoder", "t5gemma", "--p-empty", "0.3")
    assert len(single_ids) == 6 and all(torch.equal(x, y) for x, y in zip(mixed_ids, single_ids))
    again = toy("again", "--p-empty", "0.3")
    a, b = lora(out / "lora.safetensors")[0], lora(again / "lora.safetensors")[0]
    assert all(torch.equal(a[k], b[k]) for k in a)   # the encoder draws follow the seed


def test_slider_pairs_share_an_encoder(toy, tmp_path, monkeypatch):
    sprite_folder(tmp_path / "dark", 12, 0.6)
    seen = recorded_batches(monkeypatch)
    out = toy("run", "--neg-dir", str(tmp_path / "dark"), "--batch", "8", prior=False)
    assert len(seen) == 6
    for ids, enc, tok, *_ in seen:
        assert torch.equal(enc[:4], enc[4:]) and torch.equal(tok[:4], tok[4:])
    assert all(list(r["val_by_encoder"]) == NAMES for r in evals(out))


def test_pairs_and_drawn_priors(toy, tmp_path, monkeypatch):
    pairs_jsonl(tmp_path / "pairs", 12)
    seen = recorded_batches(monkeypatch)
    out = toy("run", data="pairs")
    assert len(seen) == 6 and all(len(enc) == 4 for _, enc, *_ in seen)
    r = evals(out)[-1]
    assert r["val_by_encoder"]["t5gemma-fp8"] == r["val"] != r["val_by_encoder"]["prism-60m"]
    used = []
    encode = FakeTexts.encode
    monkeypatch.setattr(FakeTexts, "encode", lambda self, name, dtype: (used.append(name), encode(self, name, dtype))[1])
    monkeypatch.setattr(T, "sample_batch", lambda model, text, ids, seeds, device: torch.ones(len(ids), 4, 32, 32))
    toy("matched", "--prior-dataset", "matched", prior=False)
    assert used == ["t5gemma-fp8"] + NAMES   # the teacher draws the prior with the first encoder


def test_continued_run_keeps_its_encoders(toy):
    first = toy("first", "--text-encoder", "t5gemma=0.6,prism-60m=0.4")
    more = toy("more", "--init-lora", str(first / "lora.safetensors"), "--steps", "9")
    assert lora(more / "lora.safetensors")[1]["text_encoders"] == "t5gemma=0.6,prism-60m=0.4"
    changed = toy("changed", "--init-lora", str(first / "lora.safetensors"), "--steps", "9", "--text-encoder", "mixed")
    assert lora(changed / "lora.safetensors")[1]["text_encoders"] == T.MIXED
