"""train_lora.py --schedule {constant, cosine, hold-decay, wsd} on the CPU: each lr curve step for step against its
reference (the earlier constant / --cosine code, train_lora_uni.py's UNI_HOLD / UNI_FLOOR schedule, train_model.py's
cooldown), the --cosine alias, the default left unchanged, and the schedule recorded in the LoRA metadata.
No downloads, no GPU.

    python -m pytest tests/test_train_lora_schedule.py -q
"""
import argparse
import math
import sys
from pathlib import Path

import pytest
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_lora as T  # noqa: E402
from test_train_lora_slider import FakeTexts, sprite_folder, toy_model  # noqa: E402


def old_lr_factor(step, start, a):
    """train_lora.py's lr_factor before --schedule (constant, or --cosine to 0.1x), verbatim."""
    s = step - start
    if s <= a.warmup or not a.cosine:
        return min(1.0, s / a.warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - start - a.warmup)))


def uni_lr_factor(step, start, a, hold, floor):
    """train_lora_uni.py's lr_factor (unified-loras/scripts, run with --cosine UNI_HOLD UNI_FLOOR), verbatim."""
    s = step - start
    if s <= a.warmup or not a.cosine:
        return min(1.0, s / a.warmup)
    h = max(a.warmup, int(hold * (a.steps - start)))
    if s <= h:
        return 1.0
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (s - h) / max(1, a.steps - start - h)))


def model_cooldown(step, steps, warmup, cooldown_from, floor):
    """train_model.py's lr_factor with --cooldown-from (cosine shape, no rewarm)."""
    if cooldown_from and step >= cooldown_from:
        c = (step - cooldown_from) / max(1, steps - cooldown_from)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * c))
    return (step + 1) / warmup if step < warmup else 1.0


def parsed(monkeypatch, *extra):
    """The Namespace train() gets from the real command line."""
    got = {}
    monkeypatch.setattr(T, "train", lambda a: got.setdefault("a", a))
    T.main(["train", "--data", "x", "--out", "y", "--device", "cpu", "--model", "r80-1202", *extra])
    return got["a"]


def curve(a, start=0):
    return [T.lr_factor(s, start, a) for s in range(start, a.steps + 1)]


@pytest.mark.parametrize("steps,warmup", [(6000, 100), (2000, 100), (1500, 100), (50, 10)])
def test_default_and_cosine_alias_bit_identical(monkeypatch, steps, warmup):
    base = ["--steps", str(steps), "--warmup", str(warmup)]
    a = parsed(monkeypatch, *base)
    assert T.schedule_name(a) == "constant"
    assert curve(a) == [old_lr_factor(s, 0, a) for s in range(steps + 1)]
    for flags in (["--cosine"], ["--schedule", "cosine"], ["--cosine", "--schedule", "cosine"]):
        c = parsed(monkeypatch, *base, *flags)
        c.cosine = True                       # the old code read only a.cosine
        assert curve(c) == [old_lr_factor(s, 0, c) for s in range(steps + 1)]
    assert parsed(monkeypatch, *base, "--schedule", "constant").schedule == "constant"


def test_cosine_conflict(monkeypatch):
    a = parsed(monkeypatch, "--cosine", "--schedule", "wsd")
    with pytest.raises(SystemExit, match="alias of --schedule cosine"):
        T.lr_factor(500, 0, a)


@pytest.mark.parametrize("steps,hold,floor,start", [(6000, 0.4, 0.2, 0),     # console-era-unified (era2_r16_lr2_6k)
                                                    (4500, 0.4, 0.2, 0),     # scenes-unified (scenes_r16)
                                                    (3000, 0.4, 0.2, 0), (6000, 0.0, 0.1, 0), (6000, 0.4, 0.2, 1500)])
def test_hold_decay_matches_train_lora_uni(monkeypatch, steps, hold, floor, start):
    a = parsed(monkeypatch, "--steps", str(steps), "--warmup", "100", "--schedule", "hold-decay",
               "--hold-frac", f"{hold:g}", "--cooldown-floor", f"{floor:g}")
    ref = argparse.Namespace(steps=steps, warmup=100, cosine=True)   # the uni runs: --cosine --warmup 100
    assert curve(a, start) == [uni_lr_factor(s, start, ref, hold, floor) for s in range(start, steps + 1)]
    if (steps, hold, start) == (6000, 0.4, 0):
        f = curve(a)
        assert f[100] == 1.0 and f[2400] == 1.0 and f[2401] < 1.0 and f[6000] == pytest.approx(floor)


@pytest.mark.parametrize("steps,cooldown_from,floor", [(6000, 5100, 0.2), (2000, 1000, 1e-5 / 3e-4)])
def test_wsd_matches_train_model_cooldown(monkeypatch, steps, cooldown_from, floor):
    a = parsed(monkeypatch, "--steps", str(steps), "--warmup", "100", "--schedule", "wsd",
               "--cooldown-from", str(cooldown_from), "--cooldown-floor", repr(floor))
    f = curve(a)
    # train_model's warmup ramps (step + 1) / warmup; the LoRA trainer keeps its own s / warmup ramp
    for s in range(101, steps + 1):
        assert f[s] == pytest.approx(model_cooldown(s, steps, 100, cooldown_from, floor), abs=1e-12)


def test_wsd_defaults_and_linear(monkeypatch):
    a = parsed(monkeypatch, "--steps", "2000", "--warmup", "100", "--schedule", "wsd")
    f = curve(a)
    assert T.decay_start(0, a) == 1700                     # last 15% (train_model's DEFAULT_COOLDOWN)
    assert f[1700] == 1.0 and f[1701] < 1.0 and f[2000] == pytest.approx(1 / 30)
    b = parsed(monkeypatch, "--steps", "2000", "--warmup", "100", "--schedule", "wsd", "--decay-frac", "0.5",
               "--cooldown-shape", "linear", "--cooldown-floor", "0.2")
    g = curve(b)
    assert T.decay_start(0, b) == 1000 and g[1000] == 1.0
    assert g[1500] == pytest.approx(0.6) and g[2000] == pytest.approx(0.2)
    # hold-decay at hold h == wsd at decay-frac 1 - h for these round numbers
    c = parsed(monkeypatch, "--steps", "2000", "--warmup", "100", "--schedule", "hold-decay", "--hold-frac", "0.5",
               "--cooldown-floor", "0.2")
    d = parsed(monkeypatch, "--steps", "2000", "--warmup", "100", "--schedule", "wsd", "--decay-frac", "0.5",
               "--cooldown-floor", "0.2")
    assert curve(c) == curve(d)


def test_schedule_meta(monkeypatch):
    assert T.schedule_meta(parsed(monkeypatch)) == {"scheduler": "constant_with_warmup"}
    assert T.schedule_meta(parsed(monkeypatch, "--cosine"))["scheduler"] == "cosine_with_min_lr"
    m = T.schedule_meta(parsed(monkeypatch, "--schedule", "hold-decay", "--hold-frac", "0.4", "--cooldown-floor", "0.2"))
    assert m == {"scheduler": "hold_cosine_with_min_lr", "lr_schedule": "hold-decay", "lr_floor": "0.2",
                 "lr_decay_shape": "cosine", "lr_hold_frac": "0.4"}
    m = T.schedule_meta(parsed(monkeypatch, "--schedule", "wsd", "--cooldown-shape", "linear"))
    assert m["scheduler"] == "warmup_stable_decay" and m["lr_decay_frac"] == "0.15" and m["lr_decay_shape"] == "linear"
    assert T.schedule_meta(parsed(monkeypatch, "--schedule", "wsd", "--cooldown-from", "900"))["lr_cooldown_from"] == "900"


def train(tmp_path, monkeypatch, out, extra):
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher",
                        lambda device, lora=None, strength=1.0: toy_model().to(device).requires_grad_(False))
    T.main(["train", "--data", str(tmp_path / "data"), "--prior-dir", str(tmp_path / "prior"), "--out", str(out),
            "--batch", "4", "--warmup", "1", "--lr", "1e-2", "--device", "cpu", "--model", "r80-1202",
            "--rank", "4", "--steps", "4", *extra])
    with safe_open(str(out / "lora.safetensors"), framework="pt") as f:
        return f.metadata()


def test_metadata_recorded(tmp_path, monkeypatch):
    sprite_folder(tmp_path / "data", 12, 1.0)
    sprite_folder(tmp_path / "prior", 10, 0.8)
    meta = train(tmp_path, monkeypatch, tmp_path / "const", [])
    assert meta["ss_lr_scheduler"] == "constant_with_warmup" and "lr_schedule" not in meta
    meta = train(tmp_path, monkeypatch, tmp_path / "cos", ["--cosine"])
    assert meta["ss_lr_scheduler"] == "cosine_with_min_lr" and meta["lr_floor"] == "0.1"
    meta = train(tmp_path, monkeypatch, tmp_path / "hold",
                 ["--schedule", "hold-decay", "--hold-frac", "0.4", "--cooldown-floor", "0.2"])
    assert (meta["ss_lr_scheduler"], meta["lr_schedule"], meta["lr_hold_frac"], meta["lr_floor"]) == \
        ("hold_cosine_with_min_lr", "hold-decay", "0.4", "0.2")
