"""The checks that keep a training optimization from being used on data it does not suit. CPU, toy model."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import train_lora as T  # noqa: E402
from lora_checks import check_rows, check_trim, compare_batch  # noqa: E402
from test_train_lora_pairs import pairs_jsonl  # noqa: E402
from test_train_lora_slider import FakeTexts, sprite_folder, toy_model  # noqa: E402

FAST = ["--sparse-sc", "--trim-prompt", "--share-kv"]


class ShortTexts(FakeTexts):
    """Captions of different lengths, so trimming really removes positions. Each encoder counts its own tokens."""

    def encode(self, name, dtype):
        tok, mask, pool = super().encode(name, dtype)
        for i in range(len(mask)):
            mask[i, 1 + (i + len(name)) % 3:] = False
        return tok * mask[..., None], mask, pool


def text(*lengths, width=16):
    """One list of caption lengths per encoder."""
    sets = []
    for n in lengths:
        mask = torch.arange(width)[None] < torch.tensor(n)[:, None]
        sets.append((torch.randn(len(n), width, 4) * mask[..., None], mask, torch.zeros(len(n), 4)))
    out = T.Texts.__new__(T.Texts)
    out.sets, out.strings = sets, [f"caption {i}" for i in range(len(lengths[0]))]
    return out


def trimmed(full, width=None):
    return full.trimmed(width or T.trim_width(*(mask for _, mask, _ in full.sets)))


def test_trim_keeps_every_caption():
    for lengths in ([1, 3, 9], [1, 16], [1], [2, 4, 8]):
        full = text(lengths)
        check_trim(full, trimmed(full), torch.arange(len(lengths)))


def test_trim_that_cuts_a_caption_stops():
    full = text([1, 3, 9])
    with pytest.raises(SystemExit, match="1 captions do not fit in 8 tokens.*caption 2"):
        check_trim(full, trimmed(full, 8), torch.arange(3))
    check_trim(full, trimmed(full, 8), torch.tensor([0, 1]))   # nothing draws the long one
    changed = trimmed(full)
    changed.sets = [(tok + 1, mask, pool) for tok, mask, pool in changed.sets]
    with pytest.raises(SystemExit, match="changed the caption embeddings"):
        check_trim(full, changed, torch.arange(3))


def test_trim_fits_every_encoder():
    full = text([1, 3, 4], [1, 3, 9])   # the second encoder needs more tokens for the same caption
    assert T.trim_width(*(mask for _, mask, _ in full.sets)) == 12
    check_trim(full, trimmed(full), torch.arange(3))
    with pytest.raises(SystemExit, match="1 captions do not fit in 4 tokens.*caption 2"):
        check_trim(full, trimmed(full, 4), torch.arange(3))
    assert check_rows(text([1, 3, 4], [1, 9, 2]), torch.arange(3), 2).tolist() == [1, 2]


def test_rows_are_the_longest_captions():
    full = text([1, 5, 9, 3])
    assert check_rows(full, torch.tensor([3, 2, 1, 1]), 2).tolist() == [1, 2]
    assert len(check_rows(full, torch.tensor([3]), 4)) == 4


def test_compare_names_the_bad_optimization():
    good = (torch.tensor(1.0), torch.tensor([1.0, 2.0]))
    wrong = (torch.tensor(1.0), torch.tensor([2.0, -1.0]))
    assert "0.000%" in compare_batch(lambda on: good, ("a", "b"))
    with pytest.raises(SystemExit) as e:
        compare_batch(lambda on: wrong if "b" in on else good, ("a", "b"))
    assert "\n  b: " in str(e.value) and "\n  a: " not in str(e.value)
    with pytest.raises(SystemExit, match="each one passes alone"):
        compare_batch(lambda on: wrong if len(on) == 2 else good, ("a", "b"))
    nan = (torch.tensor(float("nan")), good[1])
    with pytest.raises(SystemExit, match="not finite"):
        compare_batch(lambda on: nan if on else good, ("a",))
    with pytest.raises(SystemExit, match="every optimization off"):
        compare_batch(lambda on: nan, ("a",))


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "Texts", ShortTexts)
    monkeypatch.setattr(T, "load_teacher", lambda device: toy_model().requires_grad_(False))

    def go(name, *flags, kind="plain"):
        data = tmp_path / kind
        if not data.exists():
            if kind == "pairs":
                pairs_jsonl(data, 10)
            else:
                sprite_folder(data, 10, 1.0)
                if kind == "slider":
                    sprite_folder(tmp_path / "minus", 10, 0.7)
        if kind == "slider":
            flags += ("--neg-dir", str(tmp_path / "minus"))
        out = tmp_path / name
        T.main(["train", "--data", str(data), "--out", str(out), "--steps", "6", "--batch", "4", "--device", "cpu",
                "--rank", "4", "--warmup", "1", "--prior-frac", "0", "--init-b", "0.25", "--log-step-losses", *flags])
        rows = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
        return [x for r in rows for x in r.get("losses", [])], torch.get_rng_state()
    return go


@pytest.mark.parametrize("kind", ["plain", "slider", "pairs"])
def test_check_leaves_the_run_unchanged(run, kind, capsys):
    on, rng = run("on", *FAST, kind=kind)
    assert "optimizations match plain training" in capsys.readouterr().out
    off, rng_off = run("off", *FAST, "--no-check-optimizations", kind=kind)
    assert "optimizations match" not in capsys.readouterr().out
    assert on == off and torch.equal(rng, rng_off)


def test_broken_optimization_stops_before_training(run, monkeypatch):
    monkeypatch.setattr(T, "_compact_sc", lambda model, inputs, *a, **k: torch.ones_like(inputs[0]))
    with pytest.raises(SystemExit) as e:
        run("broken", *FAST)
    message = str(e.value)
    assert "\n  sparse_sc: " in message and "trim_prompt:" not in message and "share_kv:" not in message


def test_too_narrow_trim_stops_before_training(run, monkeypatch):
    monkeypatch.setattr(T, "trim_width", lambda *masks: 1)
    with pytest.raises(SystemExit, match="do not fit in 1 tokens"):
        run("narrow", *FAST)


MIXED = ("--text-encoder", "t5gemma-fp8=0.5,prism-60m=0.25,prism-140m=0.25")


def test_check_covers_every_text_encoder(run, monkeypatch, capsys):
    """The comparison reads rows from all encoders, without moving the run's own encoder draws."""
    get, seen = T.Texts.get, []
    monkeypatch.setattr(T.Texts, "get", lambda self, ids, enc=None: seen.append(enc) or get(self, ids, enc))
    on, rng = run("on", *FAST, *MIXED)
    assert "optimizations match plain training" in capsys.readouterr().out
    assert set(seen[0].tolist()) == {0, 1, 2}
    off, rng_off = run("off", *FAST, *MIXED, "--no-check-optimizations")
    assert on == off and torch.equal(rng, rng_off)
    plain, _ = run("plain", *MIXED)
    assert on == pytest.approx(plain, rel=1e-4)


def test_trim_covers_every_wording(run, tmp_path, monkeypatch):
    """A wording from --caption-mix that only a mix can draw is checked too."""
    forms = tmp_path / "forms.jsonl"
    forms.write_text("".join(json.dumps({"file": f"{i:03d}.png", "long": f"a longer wording {i}"}) + "\n" for i in range(10)))
    drawn = []
    monkeypatch.setattr(T, "check_trim", lambda full, cut, ids: drawn.extend(full.strings[i] for i in ids))
    run("mix", *FAST, "--caption-mix", "caption=0.5,long=0.5", "--caption-forms", str(forms))
    assert sum("a longer wording" in s for s in drawn) >= 10 and "" in drawn


def test_prefetch_goes_on_after_an_extension(run, monkeypatch):
    """--extend-to past --steps: the prefetched draws cover the longer run, with the same losses as without them."""
    monkeypatch.setattr(T, "still_learning", lambda evals: {"extend": True})
    extend = ("--val-frac", "0.2", "--eval-every", "1", "--extend-to", "9")
    got, _ = run("long", *FAST, "--prefetch-sc", *extend)
    plain, _ = run("direct", *FAST, *extend)
    assert len(got) == 9 and got == pytest.approx(plain, rel=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need CUDA")
@pytest.mark.parametrize("compile", ["off", "blocks"])
def test_scores_and_validation_run_on_the_plain_model(run, monkeypatch, compile):
    """No kernel or compiled block is active while images are scored or validated, and training has them on again."""
    calls = {"score_images": 0, "fixed_eval": 0}

    def watch(name):
        real = getattr(T, name)

        def call(model, *args, **kwargs):
            calls[name] += 1
            assert not any(getattr(m, flag, False) for m in model.modules()
                           for flag in ("fuse_ab", "triton_qk", "triton_norm", "triton_gate"))
            assert all(b._compiled_call_impl is None for b in model.dit_blocks())
            return real(model, *args, **kwargs)
        monkeypatch.setattr(T, name, call)
    for name in calls:
        watch(name)
    import fused_adapter
    used, forward = [], fused_adapter.install
    monkeypatch.setattr(fused_adapter, "install", lambda layers, on=True, **k: used.append(on) or forward(layers, on, **k))
    run("scored", *FAST, "--fuse-ab", "--rank", "8", "--compile", compile, "--device", "cuda", "--score-images",
        "--score-every", "2", "--val-frac", "0.2", "--eval-every", "3", "--no-check-optimizations")
    assert calls["score_images"] >= 8 and calls["fixed_eval"] >= 6
    assert used[:3] == [True, False, True] and used[-1] is True


def test_fast_prompt_and_share_kv_conflict(run):
    with pytest.raises(SystemExit, match="drop --share-kv"):
        run("both", "--fast-prompt", "--share-kv")


def test_nonfinite_loss_stops(run, monkeypatch):
    weights, calls = T.loss_weights, [0]

    def bad(x0):
        calls[0] += 1
        return weights(x0) * (float("nan") if calls[0] == 3 else 1.0)
    monkeypatch.setattr(T, "loss_weights", bad)
    with pytest.raises(SystemExit, match="stopped being finite at step 3"):
        run("nan")


def test_long_captions_are_reported(monkeypatch, capsys):
    class Tokens(dict):
        __getattr__ = dict.__getitem__

        def to(self, device):
            return self

    class Encoder:
        prism = False

        def __init__(self, *a):
            self.encoder = lambda input_ids, attention_mask: SimpleNamespace(
                last_hidden_state=torch.ones(*input_ids.shape, 4))

        def tokenizer(self, strings, truncation, padding=None, max_length=None, return_tensors=None):
            rows = [[1] * (len(s.split()) + 1) for s in strings]
            if not truncation:
                return SimpleNamespace(input_ids=rows)
            mask = torch.tensor([([1] * len(r) + [0] * 64)[:64] for r in rows])
            return Tokens(input_ids=mask, attention_mask=mask)

    monkeypatch.setattr(T.G, "TextEncoder", Encoder)
    exact, long = " ".join(["w"] * 63), " ".join(["w"] * 80)
    texts = T.Texts(["short one", exact, long], torch.device("cpu"))
    assert texts.long == {long: 81}
    assert "1 of 4 captions are longer than 64 tokens" in capsys.readouterr().out
