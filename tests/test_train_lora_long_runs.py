"""train_lora.py --epoch-shuffle, --caption-mix, --text-cache and --extend-to, on the CPU with a toy model and fake
encodings. No downloads, no GPU.

    python -m pytest tests/test_train_lora_long_runs.py -q
"""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import train_lora as T  # noqa: E402
from test_train_lora_encoders import lora, toy  # noqa: E402,F401
from test_train_lora_slider import FakeTexts  # noqa: E402

MIX = "short=0.15,shuffled=0.1,caption=0.75"


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def write_forms(folder, skip=()):
    rows = [json.loads(line) for line in open(folder / "captions.jsonl")]
    path = folder.parent / "forms.jsonl"
    path.write_text("".join(json.dumps({"file": r["file"], "short": "square", "shuffled": f"front view, {r['caption']}"}) + "\n"
                            for r in rows if r["file"] not in skip))
    return str(path)


def batches(monkeypatch):
    """The caption texts of every training batch (evaluations read them without encoder rows, so spy on one encoder)."""
    seen, get = [], FakeTexts.get

    def spy(self, ids, enc=None):
        if len(ids) == 4:
            seen.append([self.strings[i] for i in ids])
        return get(self, ids, enc)
    monkeypatch.setattr(FakeTexts, "get", spy)
    return seen


# --- shuffled passes and the mix --------------------------------------------------------------------
@pytest.mark.parametrize("n, steps, rows", [(10, 7, 4), (97, 50, 16), (5, 3, 16)])
def test_every_sprite_once_per_pass(n, steps, rows):
    idx, form = T.epoch_plan(n, steps, rows, gen())
    assert idx.shape == form.shape == (steps, rows) and not form.any()
    for upto in range(1, steps + 1):   # at any step, no sprite is more than one view ahead of another
        seen = torch.bincount(idx[:upto].reshape(-1), minlength=n)
        assert seen.max() - seen.min() <= 1


def test_wordings_rotate_and_keep_the_shares():
    shares = [x for _, x in T.parse_mix(MIX)]
    idx, form = T.epoch_plan(200, 1000, 4, gen(1), shares)   # 20 passes: every sprite goes through all the slots
    assert torch.bincount(form.reshape(-1)).tolist() == [600, 400, 3000]
    for sprite in range(0, 200, 37):
        assert torch.bincount(form[idx == sprite], minlength=3).tolist() == [3, 2, 15]
    first = torch.bincount(form.reshape(-1)[:200], minlength=3).tolist()   # and one pass alone has them too
    assert first == [30, 20, 150]


def test_a_longer_plan_starts_the_same():
    short, long = (T.epoch_plan(50, steps, 8, gen(3), [0.5, 0.5]) for steps in (10, 40))
    assert all(torch.equal(a, b[:10]) for a, b in zip(short, long))


@pytest.mark.parametrize("spec, message", [("caption", "NAME=SHARE"), ("caption=0.5,short=0.4", "add up to 1"),
                                           ("caption=0.97,short=0.03", "steps of 0.05"), ("a=0.5,a=0.5", "listed twice"),
                                           ("caption=1.5,short=-0.5", "above 0"), ("=1", "needs a name")])
def test_bad_mix(spec, message):
    with pytest.raises(SystemExit, match=message):
        T.parse_mix(spec)


@pytest.mark.parametrize("shuffle", [True, False])
def test_mix_reaches_the_batches(toy, tmp_path, monkeypatch, shuffle):   # noqa: F811
    seen = batches(monkeypatch)
    out = toy("mix", "--prior-frac", "0", "--p-empty", "0", "--steps", "60", "--eval-every", "30", "--caption-mix", MIX,
              "--caption-forms", write_forms(tmp_path / "data"), *(["--epoch-shuffle"] if shuffle else []), prior=False)
    rows = [s.removeprefix("pixel art, 32px, ") for b in seen for s in b]
    kinds = [("short" if s == "square" else "shuffled" if s.startswith("front view") else "caption") for s in rows]
    assert len(rows) >= 240 and set(kinds) == {"short", "shuffled", "caption"}
    assert 0.6 < kinds.count("caption") / len(kinds) < 0.9
    meta = lora(out / "lora.safetensors")[1]
    assert meta["caption_mix"] == "short=0.15,shuffled=0.1,caption=0.75" and ("epoch_shuffle" in meta) == shuffle


def test_with_a_prior(toy, tmp_path):   # noqa: F811
    toy("prior", "--caption-mix", MIX, "--caption-forms", write_forms(tmp_path / "data"), "--epoch-shuffle")


def test_missing_wording(toy, tmp_path):   # noqa: F811
    forms = write_forms(tmp_path / "data", skip={f"{i:03d}.png" for i in range(12)})
    with pytest.raises(SystemExit, match="lack short or shuffled"):
        toy("x", "--caption-mix", MIX, "--caption-forms", forms)
    with pytest.raises(SystemExit, match="go together"):
        toy("x", "--caption-mix", MIX)


# --- text cache -------------------------------------------------------------------------------------
def test_text_cache(tmp_path, monkeypatch):
    calls, encode = [], FakeTexts.encode
    monkeypatch.setattr(FakeTexts, "encode", lambda self, n, d: calls.append(n) or encode(self, n, d))
    monkeypatch.setattr(T, "TEXT_CACHE", str(tmp_path / "cache"))
    cpu, names = torch.device("cpu"), ["prism-60m", "prism-140m"]
    a, b = (FakeTexts(["red apple", "blue key"], cpu, names) for _ in range(2))
    assert calls == names   # the second set of texts read both files
    assert all(torch.equal(x, y) for s, t in zip(a.sets, b.sets) for x, y in zip(s, t))
    FakeTexts(["red apple", "green key"], cpu, names[:1])
    assert calls == names + names[:1] and len(list((tmp_path / "cache").iterdir())) == 3


# --- extension --------------------------------------------------------------------------------------
@pytest.mark.parametrize("curve, more", [([9, 8, 7, 6, 5, 4, 3], True), ([9, 5, 5, 5, 5, 5, 5], False),
                                         ([9, 3, 4, 5, 6, 7, 8], False), ([9, 1, 6, 6, 5, 5, 5], False)])
def test_still_learning(curve, more):
    assert T.still_learning([{"val": v} for v in curve])["extend"] is more


@pytest.mark.parametrize("more", [True, False])
def test_extension(toy, monkeypatch, more):   # noqa: F811
    monkeypatch.setattr(T, "still_learning", lambda evals: dict(extend=more))
    out = toy("ext", "--steps", "6", "--eval-every", "1", "--extend-to", "9", "--epoch-shuffle")
    steps = [r["step"] for r in map(json.loads, open(out / "log.jsonl")) if "val" in r]
    meta = lora(out / "lora.safetensors")[1]
    assert steps[-1] == int(meta["train_steps"]) == (9 if more else 6)
    assert meta.get("extended_from") == ("6" if more else None)


@pytest.mark.parametrize("extra, message", [(["--extend-to", "5"], "must be above"),
                                            (["--extend-to", "12"], "at least 6 evaluations"),
                                            (["--extend-to", "12", "--eval-every", "1", "--cosine"], "constant lr"),
                                            (["--extend-to", "12", "--eval-every", "1", "--val-frac", "0"], "validation set")])
def test_extension_needs(toy, extra, message):   # noqa: F811
    with pytest.raises(SystemExit, match=message):
        toy("x", *extra)
