"""train_prism.py end to end on the CPU with a toy teacher, a toy tokenizer and a tiny T5Gemma body: build the
strings, fill the text cache, train a few steps, save, reload with the saved model code (as generate.py does), resume,
continue from a saved encoder with new words, dry run, and the error paths. No downloads, no GPU.

    python -m pytest tests/test_train_prism.py -q
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solstice_textcache as TC  # noqa: E402
import train_prism as P  # noqa: E402

VOCAB, L, D = 600, 64, 24
SUBJECTS = ["knight", "wizard", "red potion bottle", "green slime", "wooden chest", "iron sword", "blue bird", "old tree",
            "stone tower", "small frog", "golden crown", "silver key"]
EXTRAS = ["with a blue helmet, a red cape and brown boots", "holding an iron sword", "wearing a green cloak", "with two black eyes"]
VIEWS = ["front view", "side view, facing left", "three-quarter view", "side view, facing right"]


def captions(n=72, subjects=SUBJECTS):
    out = []
    for k in range(n):
        out.append(f"{subjects[k % len(subjects)]} {EXTRAS[(k // len(subjects)) % len(EXTRAS)]}, {VIEWS[k % len(VIEWS)]}, variant {k}")
    return out


class ToyTokenizer:
    """Words and punctuation hashed into a 600-id vocabulary; pad 0, unk 3."""
    unk_token_id, all_special_ids, padding_side = 3, [0, 1, 2, 3], "right"

    def __len__(self):
        return VOCAB

    @staticmethod
    def _id(piece):
        return 4 + sum((i + 1) * ord(c) for i, c in enumerate(piece)) % (VOCAB - 4)

    def __call__(self, strings, padding=None, max_length=L, truncation=True, return_tensors="np"):
        strings = [strings] if isinstance(strings, str) else strings
        ids = np.zeros((len(strings), max_length), np.int64)
        for k, s in enumerate(strings):
            row = [self._id(p) for p in re.findall(r"\w+|[^\w\s]", s)][:max_length]
            ids[k, :len(row)] = row
        mask = (ids != 0).astype(np.int64)
        if return_tensors == "pt":
            return _Batch({"input_ids": torch.from_numpy(ids), "attention_mask": torch.from_numpy(mask)})
        return {"input_ids": ids, "attention_mask": mask}

    def save_pretrained(self, folder):
        (Path(folder) / "tokenizer_config.json").write_text(json.dumps({"toy": True}))


class _Batch(dict):
    def to(self, device):
        return self

    __getattr__ = dict.__getitem__


class ToyTeacher:
    """States that depend on the token and on its left neighbours, so order matters as it does for the real teacher."""
    length, dim = L, D

    def __init__(self, device="cpu"):
        g = torch.Generator().manual_seed(7)
        self.table = torch.randn(VOCAB, D, generator=g) * 2
        self.tok = ToyTokenizer()

    def __call__(self, strings):
        ids = torch.from_numpy(self.tok(strings)["input_ids"])
        mask = ids != 0
        e = self.table[ids] * mask[..., None]
        h = e + 0.5 * torch.cumsum(e, 1) / torch.arange(1, L + 1)[None, :, None]
        h = torch.where(mask[..., None], h, 0.0)
        length = mask.sum(1)
        return h, length, (h.sum(1) / length.clamp(min=1)[:, None]).half()


def tiny_config():
    part = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                head_dim=16, vocab_size=VOCAB, layer_types=["sliding_attention", "full_attention"])
    return {"encoder": dict(part), "decoder": dict(part), "is_encoder_decoder": True}


def tiny_body(repo=None):
    torch.manual_seed(3)
    return P.body_from_config(tiny_config())


@pytest.fixture
def toy(monkeypatch, tmp_path):
    monkeypatch.setattr(TC, "load_encoder", ToyTeacher)
    monkeypatch.setattr(P, "load_tokenizer", ToyTokenizer)
    monkeypatch.setattr(P, "load_body", tiny_body)
    monkeypatch.setattr(P, "HEAD_HIDDEN", 48)
    f = tmp_path / "captions.txt"
    f.write_text("\n".join(captions()) + "\n")
    return tmp_path, f


def run(caps, out, *extra, steps=6, log=None):
    lines = []
    argv = ["--captions", str(caps), "--out", str(out), "--steps", str(steps), "--eval-every", "3", "--log-every", "2",
            "--batch", "8", "--holdout", "4", "--workers", "0", "--device", "cpu", "--warmup", "2", "--hold", "2", *extra]
    ev = P.main(argv, log=lines.append if log is None else log)
    return ev, lines


def weights(folder):
    from safetensors.torch import load_file
    return load_file(str(Path(folder) / "model.safetensors"))


def test_train_save_and_load_like_generate(toy):
    tmp, caps = toy
    out = tmp / "run"
    ev, lines = run(caps, out)
    folder = out / "prism"
    for f in ("config.json", "model.safetensors", "configuration_solstice_prism.py", "modeling_solstice_prism.py", "NOTICE"):
        assert (folder / f).exists(), f
    cfg = json.loads((folder / "config.json").read_text())
    assert cfg["model_type"] == "solstice_prism" and cfg["out_dim"] == D and cfg["max_tokens"] == L and cfg["head_hidden"] == 48
    assert cfg["auto_map"]["AutoModel"] == "modeling_solstice_prism.SolsticePrism"
    assert cfg["train_step"] == 6 and cfg["teacher"].startswith("google/t5gemma-2b") and cfg["prompt_template"] == "pixel art, 32px, {caption}"
    sd = weights(folder)
    assert sd["remap"].shape == (VOCAB,) and cfg["table_rows"] == sd["body.encoder.embed_tokens.weight"].shape[0] < VOCAB
    assert {k.split(".")[0] for k in sd} == {"body", "head", "remap"}
    assert "Gemma Terms of Use" in (folder / "NOTICE").read_text()

    # the saved model code (what generate.py runs through AutoModel) and this script's own loader agree
    from transformers import AutoModel
    auto = AutoModel.from_pretrained(str(folder), trust_remote_code=True).eval()
    student, _, keep = P.load_prism(folder)
    assert len(keep) == cfg["table_rows"]
    ids = torch.from_numpy(ToyTokenizer()(["pixel art, 32px, " + c for c in captions()[:5]] + [""])["input_ids"])
    mask = ids != 0
    with torch.no_grad():
        o = auto(ids, mask.long())
        s, pool = P.encode(student.eval(), ids, mask)
    assert torch.equal(o.tokens, s) and torch.allclose(o.pool, pool, atol=1e-6)
    assert o.tokens[-1].abs().max() == 0 and o.pool[-1].abs().max() == 0       # the empty prompt
    assert o.tokens.shape == (6, L, D) and (o.tokens[~mask] == 0).all()
    # a token outside the table reads <unk>
    outside = next(i for i in range(4, VOCAB) if i not in set(keep))
    a, b = ids[:1].clone(), ids[:1].clone()
    a[0, 0], b[0, 0] = outside, 3
    with torch.no_grad():
        assert torch.equal(auto(a, torch.ones_like(a)).tokens, auto(b, torch.ones_like(b)).tokens)

    # logs: metrics.jsonl has the step rows and the evals; the loss fell; held-out groups are scored
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["step"] == 0 and "eval" in rows[0] and rows[-1]["step"] == 6 and "eval" in rows[-1]
    assert all(math.isfinite(r["loss"]) for r in rows[1:])
    assert rows[-1]["loss"] < rows[1]["loss"]
    assert {"token_cos", "pool_cos", "state_err", "n"} <= set(ev["holdout"]) and ev["holdout"]["n"] == 4
    assert any(k.startswith("order/") for k in ev) and any(k.startswith("composed/") for k in ev)
    assert any("left" in x and "it/s" in x for x in lines)
    plan = json.loads((out / "strings.json").read_text())
    train = set(plan["variety"]) | set(plan["variants"])
    assert plan["variety"] and plan["variants"] and not train & set(plan["captions"])
    assert not train & {t["text"] for t in plan["tests"]} and not set(plan["holdout"]) - set(plan["captions"])
    assert {"composed", "short_synth", "shuffle_head_moved", "list_perm"} <= set(plan["kinds"])


def test_resume_matches_straight_run(toy):
    tmp, caps = toy
    run(caps, tmp / "a")
    run(caps, tmp / "b", steps=3)
    assert (tmp / "b/state.pt").exists()
    _, lines = run(caps, tmp / "b", "--resume")
    assert any("resumed at step 3" in x for x in lines)
    wa, wb = weights(tmp / "a/prism"), weights(tmp / "b/prism")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


def test_same_seed_same_weights_and_cache_reuse(toy):
    tmp, caps = toy
    run(caps, tmp / "a", "--cache", str(tmp / "cache"))
    _, lines = run(caps, tmp / "b", "--cache", str(tmp / "cache"))
    assert not any("text cache" in x and "building" in x for x in lines)      # nothing to encode the second time
    wa, wb = weights(tmp / "a/prism"), weights(tmp / "b/prism")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    _, lines = run(caps, tmp / "c", "--cache", str(tmp / "cache"), "--seed", "5")
    assert any("adding" in x for x in lines)                                    # other variants: only those are encoded


def test_init_from_a_saved_encoder_grows_the_table(toy):
    tmp, caps = toy
    run(caps, tmp / "a")
    old = json.loads((tmp / "a/prism/config.json").read_text())["table_rows"]
    more = tmp / "more.txt"
    more.write_text("\n".join(captions(40, ["zebra", "quokka", "xylophone", "obelisk", "yurt", "walrus"])) + "\n")
    ev, lines = run(more, tmp / "b", "--init", str(tmp / "a/prism"))
    new = json.loads((tmp / "b/prism/config.json").read_text())
    assert new["table_rows"] > old and any("embedding table grown" in x for x in lines)
    wa, wb = weights(tmp / "a/prism"), weights(tmp / "b/prism")
    assert wb["body.encoder.embed_tokens.weight"].shape[0] == new["table_rows"] and wa["head.lin.weight"].shape == wb["head.lin.weight"].shape
    # the same continued run, stopped and resumed, ends at the same weights
    run(more, tmp / "c", "--init", str(tmp / "a/prism"), steps=3)
    run(more, tmp / "c", "--init", str(tmp / "a/prism"), "--resume")
    wc = weights(tmp / "c/prism")
    assert all(torch.equal(wb[k], wc[k]) for k in wb)


def test_dry_run_writes_nothing_and_loads_nothing(toy, monkeypatch):
    tmp, caps = toy
    for name in ("load_tokenizer", "load_body"):
        monkeypatch.setattr(P, name, lambda *a: (_ for _ in ()).throw(AssertionError("a model was loaded")))
    monkeypatch.setattr(TC, "load_encoder", lambda *a: (_ for _ in ()).throw(AssertionError("the teacher was loaded")))
    lines = []
    assert P.main(["--captions", str(caps), "--out", str(tmp / "dry"), "--dry-run"], log=lines.append) is None
    assert not (tmp / "dry").exists()
    text = "\n".join(lines)
    assert "GB" in text and "RTX A6000" in text and "60000 steps" in text and "strings to encode" in text


def test_input_errors(toy):
    tmp, caps = toy
    with pytest.raises(P.PrismError, match="--data FOLDER or with --captions FILE"):
        P.main(["--out", str(tmp / "x"), "--dry-run"])
    with pytest.raises(P.PrismError, match="no such file"):
        P.main(["--captions", str(tmp / "missing.txt"), "--out", str(tmp / "x"), "--dry-run"])
    bad = tmp / "prefixed.txt"
    bad.write_text("\n".join("pixel art, 32px, " + c for c in captions()) + "\n")
    with pytest.raises(P.PrismError, match="without the"):
        P.main(["--captions", str(bad), "--out", str(tmp / "x"), "--dry-run"])
    few = tmp / "few.txt"
    few.write_text("red apple\n")
    with pytest.raises(P.PrismError, match="too few"):
        P.main(["--captions", str(few), "--out", str(tmp / "x"), "--dry-run"])
    with pytest.raises(P.PrismError, match="leave room"):
        P.main(["--captions", str(caps), "--out", str(tmp / "x"), "--dry-run", "--variety-frac", "0.6", "--variants-frac", "0.5"])
    with pytest.raises(P.PrismError, match="state.pt does not exist"):
        run(caps, tmp / "y", "--resume")
    jl = tmp / "c.jsonl"
    jl.write_text('{"caption": "red apple"}\n{"text": "no caption"}\n')
    with pytest.raises(P.PrismError, match="line 2"):
        P.main(["--captions", str(jl), "--out", str(tmp / "x"), "--dry-run"])


def test_nan_guard_keeps_the_last_good_state(toy, monkeypatch):
    tmp, caps = toy
    run(caps, tmp / "a", steps=3)
    before = torch.load(tmp / "a/state.pt", weights_only=False)["step"]
    real = P.train_loss

    def broken(*x, **k):
        out = real(*x, **k)
        return (out[0] * float("nan"),) + out[1:]
    monkeypatch.setattr(P, "train_loss", broken)
    with pytest.raises(P.PrismError, match="NaN"):
        run(caps, tmp / "a", "--resume", steps=9)
    assert torch.load(tmp / "a/state.pt", weights_only=False)["step"] == before == 3


def test_schedule_split_and_loss():
    a = P.validate(P.get_args(["--captions", "x", "--out", "y"]))
    assert (a.steps, a.warmup, a.hold, a.decay_end, a.floor) == (60000, 1000, 6000, 0.85, 0.2)
    assert (a.lr, a.body_lr, a.emb_lr, a.seed) == (5e-4, 2e-4, 4e-4, 1211)
    assert P.lr_factor(0, a) == 1 / 1000 and P.lr_factor(999, a) == 1.0 and P.lr_factor(5999, a) == 1.0
    assert abs(P.lr_factor(28500, a) - 0.6) < 1e-9 and P.lr_factor(51000, a) == pytest.approx(0.2) and P.lr_factor(59999, a) == pytest.approx(0.2)
    assert P.validate(P.get_args(["--captions", "x", "--out", "y", "--size", "140m"])).steps == 70000
    short = P.validate(P.get_args(["--captions", "x", "--out", "y", "--steps", "2000"]))
    assert (short.warmup, short.hold) == (200, 200)
    assert P.batch_split(256, [0.2, 0.35]) == [115, 51, 90]                     # the released batch mix

    g = torch.Generator().manual_seed(0)
    s, t = torch.randn(3, 9, D, generator=g), torch.randn(3, 9, D, generator=g) * 3
    mask = torch.ones(3, 9, dtype=torch.bool)
    mask[1, 5:] = False
    sp, tp, sigma = torch.randn(3, D, generator=g), torch.randn(3, D, generator=g), torch.rand(D, generator=g) + 0.5
    rs, rt = s.pow(2).mean(-1, keepdim=True).add(1e-8).sqrt(), t.pow(2).mean(-1, keepdim=True).add(1e-8).sqrt()
    cos = (1 - F.cosine_similarity(s, t, dim=-1))[mask].mean()
    mse = ((((s / rs) - (t / rt)) / sigma).pow(2).mean(-1))[mask].mean()
    mag = (rs.log() - rt.log()).pow(2).squeeze(-1)[mask].mean()
    pool = (1 - F.cosine_similarity(sp, tp, dim=-1)).mean()
    for dense in (False, True):
        loss, *parts = P.losses(s, sp, t, tp, mask, sigma, dense)
        assert torch.allclose(loss, cos + 0.5 * mse + 0.5 * mag + pool, atol=1e-6)
        assert all(torch.allclose(x, y, atol=1e-6) for x, y in zip(parts, (cos, mse, mag, pool)))


def test_batches_are_fixed_by_step():
    class R:
        def read(self, r):
            r = torch.as_tensor(np.asarray(r))
            return r, r, r, r
    src = [(np.arange(100), 5), (np.arange(100, 130), 2), (np.arange(200, 260), 3)]
    full = P.Batches(R(), src, 10, seed=4)
    late = P.Batches(R(), src, 10, seed=4, first=6)
    assert len(late) == 4 and torch.equal(full[7][0], late[1][0])
    b = full[0][0]
    assert len(b) == 10 and (b[:5] < 100).all() and (b[5:7] >= 100).all() and (b[5:7] < 130).all() and (b[7:] >= 200).all()
    assert not torch.equal(full[0][0], full[1][0])


def test_sprite_folder_input_and_shared_cache(toy):
    """--data reads the folder train_model.py reads, and the cache it shares holds every caption form."""
    from PIL import Image
    import solstice_data as SD
    tmp, _ = toy
    folder = tmp / "sprites"
    folder.mkdir()
    im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    im.putpixel((5, 5), (255, 0, 0, 255))
    for k, c in enumerate(captions(48)):
        im.save(folder / f"s{k:03d}.png")
        (folder / f"s{k:03d}.txt").write_text(c)
    lines = []
    P.main(["--data", str(folder), "--out", str(tmp / "run"), "--steps", "2", "--eval-every", "2", "--batch", "8",
            "--holdout", "4", "--workers", "0", "--device", "cpu"], log=lines.append)
    have = set(json.loads((folder / "text_cache/strings.json").read_text()))     # the default cache of train_model.py
    assert set(SD.all_strings(SD.read_sprite_folder(folder)[0])) <= have      # what train_model.py looks up is all there
    assert (tmp / "run/prism/model.safetensors").exists()


def test_batch_fits_free_memory(monkeypatch):
    lines = []
    a = P.validate(P.get_args(["--captions", "x", "--out", "y"]))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (3e9, 48e9))
    assert P.pick_batch(a, torch.device("cuda"), "60m", lines.append) == 64 and "batch 64" in lines[0] and "not measured" in lines[0]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (40e9, 48e9))
    assert P.pick_batch(a, torch.device("cuda"), "140m", lines.append) == 256 and len(lines) == 1
    a.batch = 512                                                               # an explicit --batch is never changed
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (3e9, 48e9))
    assert P.pick_batch(a, torch.device("cuda"), "60m", lines.append) == 512 and "expected to need" in lines[1]
    assert P.pick_batch(a, torch.device("cpu"), "60m", lines.append) == 512


def test_onnx_export_matches_pytorch(toy):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    tmp, caps = toy
    _, lines = run(caps, tmp / "run", "--onnx", steps=2)
    assert (tmp / "run/prism/onnx/model.onnx").exists() and (tmp / "run/prism/onnx/model_fp16.onnx").exists()
    assert sum("worst pooled cosine" in x for x in lines) == 2
