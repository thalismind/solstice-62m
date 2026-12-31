"""train_lora.py --score-images and --adaptive-repeats, on the CPU with a toy model and fake encodings: training without
them (and with the report alone) stays bit-identical, the flags and repeats on hand-written losses, the plan of the views,
a continued run and the option checks. No downloads, no GPU.

    python -m pytest tests/test_train_lora_scores.py -q
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import train_lora as T  # noqa: E402
from test_train_lora_encoders import lora, toy  # noqa: E402,F401
from test_train_lora_long_runs import MIX, batches, write_forms  # noqa: E402
from test_train_lora_slider import FakeTexts, toy_model  # noqa: E402

REPEATS = ("--adaptive-repeats", "--score-every", "10", "--eval-every", "10", "--steps", "40")


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def same_weights(a, b):
    a, b = (lora(x / "lora.safetensors")[0] for x in (a, b))
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def rows(out):
    return [json.loads(x) for x in open(out / "image_scores.jsonl")]


# --- the training itself ----------------------------------------------------------------------------
@pytest.mark.parametrize("extra", [(), ("--epoch-shuffle",), ("--text-encoder", "mixed")])
def test_the_report_changes_nothing(toy, extra):   # noqa: F811
    assert same_weights(toy("plain", *extra), toy("scored", "--score-images", *extra))


def test_even_until_the_first_scoring(toy, monkeypatch):   # noqa: F811
    """The first stretch is that of an --epoch-shuffle run; the steps after it are not."""
    seen = batches(monkeypatch)
    even = toy("even", "--epoch-shuffle", "--eval-every", "10", "--steps", "20")
    first, _ = list(seen), seen.clear()
    adaptive = toy("ada", "--adaptive-repeats", "--score-every", "10", "--eval-every", "10", "--steps", "20")
    a, b = (lora(x / "lora_000010.safetensors")[0] for x in (even, adaptive))
    assert all(torch.equal(a[k], b[k]) for k in a) and not same_weights(even, adaptive)
    assert len(first) >= 20 and len(seen) >= 20


def test_views_are_counted_and_follow_the_repeats(toy):   # noqa: F811
    out = toy("run", *REPEATS, "--prior-frac", "0.5")
    rs = rows(out)
    by = {s: {r["file"]: r for r in rs if r["step"] == s} for s in (0, 10, 20, 30, 40)}
    assert [sum(r["views"] for r in by[s].values()) for s in by] == [0, 20, 40, 60, 80]   # 2 of each batch of 4
    assert not any("repeats" in r for r in by[0].values())
    for s in (10, 20, 30):
        reps = np.array([r["repeats"] for r in by[s].values()])
        got = np.array([by[s + 10][f]["views"] - by[s][f]["views"] for f in by[s]])
        assert set(reps) <= {1, 2, 3} and np.abs(got - reps / reps.sum() * 20).max() < 2
    meta = lora(out / "lora.safetensors")[1]
    assert meta["adaptive_repeats"] == "1-3" and meta["repeat_by"] == "detail" and meta["epoch_shuffle"] == "true"
    assert not any("00" in str(v) and ".png" in str(v) for v in meta.values())   # no file names in the LoRA
    text = (out / "image_flags.md").read_text()
    assert "## Histogram" in text and "## wrong-caption" in text


def test_validation_images_are_never_scored(toy):   # noqa: F811
    out = toy("val", "--score-images")
    assert len({r["file"] for r in rows(out)}) == 12 - 8   # (--val-frac holds out at least 8)


def test_with_a_caption_mix(toy, tmp_path):   # noqa: F811
    toy("mix", *REPEATS, "--caption-mix", MIX, "--caption-forms", write_forms(tmp_path / "data"))


def test_the_last_step_is_scored(toy):   # noqa: F811
    out = toy("odd", "--score-images", "--score-every", "4", "--steps", "6")
    assert sorted({r["step"] for r in rows(out)}) == [0, 4, 6]


# --- continuing -------------------------------------------------------------------------------------
@pytest.mark.parametrize("folder", ["more", "run"])   # a new folder, and the parent's own
def test_continue(toy, tmp_path, folder):   # noqa: F811
    out = toy("run", *REPEATS)
    before = [r for r in rows(out) if r["step"] <= 20]
    more = toy(folder, *REPEATS, "--init-lora", str(out / "lora_000020.safetensors"))
    after = rows(more)
    assert after[:len(before)] == before and {r["step"] for r in after} == {0, 10, 20, 30, 40}
    at = {s: {r["file"]: r for r in after if r["step"] == s} for s in (0, 20, 30, 40)}
    assert sum(r["views"] for r in at[40].values()) == 80
    reps = np.array([r["repeats"] for r in at[20].values()])   # the repeats of step 20 decide the views up to 30
    got = np.array([at[30][f]["views"] - at[20][f]["views"] for f in at[20]])
    assert np.abs(got - reps / reps.sum() * 20).max() < 2
    for f in at[0]:   # the base model's loss is still the base model's, not the parent's
        assert at[40][f]["base"] == pytest.approx(at[0][f]["base"], abs=2e-6)
        assert abs(int(at[30][f]["band"]) - int(at[20][f]["band"])) <= 2


def test_continue_without_scores(toy, capsys):   # noqa: F811
    out = toy("plain", "--steps", "6")
    toy("more", *REPEATS, "--init-lora", str(out / "lora_000006.safetensors"))
    assert "start from zero" in capsys.readouterr().out


# --- one image's loss -------------------------------------------------------------------------------
def test_a_score_depends_on_the_image_only():
    cpu = torch.device("cpu")
    model, text = toy_model(), FakeTexts([f"c{i}" for i in range(6)], cpu)
    x0, names, ids = torch.randn(6, 4, 32, 32, generator=gen()), [f"{i}.png" for i in range(6)], text.ids([f"c{i}" for i in range(6)])
    state = torch.get_rng_state()
    full = T.score_images(model, text, ids, x0, names, [0.3, 0.8], 2, cpu)
    pick = torch.tensor([4, 1])
    part = T.score_images(model, text, ids[pick], x0[pick], [names[i] for i in pick], [0.3, 0.8], 2, cpu)
    assert full.shape == (6, 2, 2) and np.allclose(full[pick], part, rtol=1e-4)
    assert torch.equal(state, torch.get_rng_state()) and len(np.unique(full)) == full.size


# --- flags ------------------------------------------------------------------------------------------
def losses(n=40):
    rng = np.random.default_rng(0)
    detail = np.stack([np.ones(n), rng.uniform(2, 4, n), rng.uniform(1, 3, n), rng.uniform(0.2, 0.8, n)], 1)
    base = np.exp(-3 + 0.5 * detail[:, 1] + rng.normal(0, 0.01, n))
    return detail, base


def test_flags():
    detail, base = losses()
    now, ref = base * 0.7, base * 0.9
    now[3] = ref[3] = base[3] * 0.7    # its caption does no more than the trigger alone
    now[5], ref[5] = base[5], base[5] * 1.4   # helped by its caption, but not learned
    base[7], now[7], ref[7] = base[7] * 0.4, base[7] * 0.4 * 0.95, base[7] * 0.4 * 1.4   # drawn already by the base
    base[9] *= 2
    now[9], ref[9] = base[9] * 0.7, base[9] * 0.9   # far harder than its detail says
    f = T.image_flags(now, ref, base, detail, share=0.05)
    assert f["wrong-caption"][3] and f["stuck-image"][5] and f["already-known"][7] and f["odd-one-out"][9]
    assert not f["stuck-image"][3] and not f["stuck-image"][7] and f["wrong-caption"].sum() == 2
    assert set(T.image_flags(base, ref, base, detail, trained=False)) == {"wrong-caption", "odd-one-out"}


def test_detail_is_taken_out():
    detail, base = losses()
    assert abs(np.corrcoef(T.beyond_detail(base, detail), detail[:, 1])[0, 1]) < 0.01
    flat, busy = np.zeros((2, 32, 32, 4), np.uint8)
    flat[8:24, 8:24] = 255
    busy[8:24, 8:24] = np.random.default_rng(0).integers(0, 255, (16, 16, 4))
    busy[8:24, 8:24, 3] = 255
    d = T.image_detail(np.stack([flat, busy]))
    assert d[1, 1] > d[0, 1] and d[1, 2] > d[0, 2] and d[0, 3] == d[1, 3] == 0.25


def test_exact_copies():
    x = np.random.default_rng(0).integers(0, 255, (4, 32, 32, 4)).astype(np.uint8)
    x[..., 3] = 255
    x[2] = x[0][:, ::-1]
    assert T.exact_copies(x) == {0: [2], 2: [0]}


@pytest.mark.parametrize("trigger, texts, ref", [
    ("my style", ["a", "b"], "my style"), ("", ["Ann, red coat, front view", "Ann, blue coat, front view"], "Ann"),
    ("", ["red apple", "blue key"], ""), ("", ["Ann, hat"] * 3, "Ann"), (None, ["red apple, large", "red apple"], "")])
def test_what_a_caption_is_compared_with(trigger, texts, ref):
    assert T.caption_reference(trigger, texts) == ref


# --- repeats ----------------------------------------------------------------------------------------
def test_bands_move_one_at_a_time_and_hold_flagged_images():
    x, held = np.arange(9.0), np.zeros(9, bool)
    one = T.next_bands(x, 3, np.zeros(9, int), held)
    assert one.tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 1]
    assert T.next_bands(x, 3, one, held).tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    held[8] = True
    two = T.next_bands(x, 3, np.full(9, 2), held)
    assert two[8] == 0 and two.min() == 0 and (two[:8] >= 1).all()


@pytest.mark.parametrize("n, steps, per", [(30, 50, 8), (97, 25, 8), (12, 100, 3), (4, 5, 8)])
def test_plan(n, steps, per):
    reps = np.arange(n) % 3 + 1.0
    owed, total = np.zeros(n), np.zeros(n)
    for k in range(6):
        plan, owed = T.repeat_plan(reps, owed, steps, per, gen(k))
        assert plan.shape == (steps, per)
        total += np.bincount(plan.reshape(-1).numpy(), minlength=n)
        if n >= 3 * per:   # no sprite twice in a batch
            assert all(len(set(b.tolist())) == per for b in plan)
    assert total.sum() == 6 * steps * per and np.abs(total - reps / reps.sum() * total.sum()).max() <= 1.01


def test_views_are_spread_out():
    reps = np.ones(20)
    reps[0] = 3
    plan, _ = T.repeat_plan(reps, np.zeros(20), 55, 2, gen())
    at = np.flatnonzero(plan.reshape(-1).numpy() == 0)
    assert len(at) == 15 and np.diff(at).max() <= 12 and np.diff(at).min() >= 3


@pytest.mark.parametrize("spec, out", [("3", (1, 3)), ("1-3", (1, 3)), ("2-5", (2, 5))])
def test_range(spec, out):
    assert T.repeat_range(spec) == out


@pytest.mark.parametrize("spec", ["0-3", "3-1", "1", "x", "1.5-3", "2-2"])
def test_bad_range(spec):
    with pytest.raises(SystemExit, match="LOW-HIGH"):
        T.repeat_range(spec)


@pytest.mark.parametrize("extra, message", [
    (["--adaptive-repeats", "--eval-every", "0", "--val-frac", "0"], "needs --score-every"),
    (["--adaptive-repeats", "--set-batch"], "do not combine"), (["--score-images", "--score-levels", "1.2"], "between 0 and 1"),
    (["--adaptive-repeats", "--repeat-bands", "1"], "at least 2"), (["--adaptive-repeats", "--score-every", "2"], "more than the 2")])
def test_option_checks(toy, extra, message):   # noqa: F811
    with pytest.raises(SystemExit, match=message):
        toy("x", *extra)


def test_a_swapped_caption_is_found(tmp_path, monkeypatch):
    """A model that reads its captions: the two sprites with each other's caption are the flagged ones."""
    cpu = torch.device("cpu")
    x0 = torch.zeros(20, 4, 32, 32) - 1
    for i in range(20):
        x0[i, :3] = -1 + i / 10
        x0[i, 3] = 1
    text = FakeTexts([f"c{i:02d}" for i in range(20)] + ["ref"], cpu)

    class Reads(torch.nn.Module):   # predicts the sprite its caption names, flat grey for anything else
        def forward(self, xt, t, pool, tok, mask, sc=None):
            table = text.sets[0][2]
            who = [int((table - p).abs().sum(1).argmin()) for p in pool]
            guess = torch.stack([x0[int(text.strings[w][1:])] if text.strings[w].startswith("c") else torch.zeros(4, 32, 32)
                                 for w in who])
            return (xt - guess) / t[:, None, None, None]
    caps = [f"c{i:02d}" for i in range(20)]
    caps[2], caps[17] = caps[17], caps[2]
    names = [f"{i}.png" for i in range(20)]
    own = T.score_images(Reads(), text, text.ids(caps), x0, names, [0.6, 0.8], 2, cpu) + 1e-4
    ref = T.score_images(Reads(), text, text.ids(["ref"] * 20), x0, names, [0.6, 0.8], 2, cpu) + 1e-4
    m, r = own.mean((1, 2)), ref.mean((1, 2))
    detail, _ = losses(20)
    assert np.flatnonzero(T.image_flags(m, r, m, detail, 0.1)["wrong-caption"]).tolist() == [2, 17]
