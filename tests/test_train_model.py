"""train_model.py end to end on the CPU with a toy model, toy sprites and a stand-in text encoder: schedule and
presets, the mirror rule, EMAs, the text cache (build if missing, top-up), input checks, held-out splits,
train -> save -> resume -> fine-tune -> load in generate.py, the dry run, the NaN guard. No downloads, no GPU.

    python -m pytest tests/test_train_model.py -q
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate as G_  # noqa: E402
import solstice_data as D_  # noqa: E402
import solstice_textcache as TC_  # noqa: E402
import train_model as T_  # noqa: E402

CAPTIONS = ["red potion bottle with a cork stopper and a white label, front view",
            "knight holding an iron sword, side view, facing left",
            "a woman with long black hair, wearing a blue dress, facing right",
            "wizard with a grey beard, standing, front view", "unicorn", "an hourglass with gold sand",
            "two red apples", "wooden sign reading \"INN\", front view", "playing card with a red heart",
            "arrow pointing Left, turning clockwise", "", "grey cat sitting on a wall, three-quarter view",
            "letter A carved in stone", "L-shaped metal bracket"]


@pytest.fixture(scope="module")
def mods():
    return T_, D_, TC_, G_


def ns(T, **kw):
    return argparse.Namespace(**(T.DEFAULTS | kw))


# ---- schedule ----
def test_d62_schedule_values(mods):
    T = mods[0]
    a = ns(T, **T.preset_values("d62-1211", 421181))
    assert T.lr_factor(0, a) == 1 / 1000 and T.lr_factor(999, a) == 1.0 and T.lr_factor(227999, a) == 1.0
    assert abs(T.lr_factor(254000, a) - 0.6) < 1e-9 and abs(T.lr_factor(279999, a) - 0.2) < 1e-6
    assert T.cooldown_start(a) == 228000 and T.cooldown_start(ns(T, steps=12000)) == 10200
    assert [T.t_mean_at(s, a) for s in (0, 40000, 65000, 90000, 200000)] == [0.25, 0.25, 0.125, 0.0, 0.0]
    b = ns(T, t_mean=0.5, t_mean_until=100)
    assert T.t_mean_at(99, b) == 0.5 and T.t_mean_at(100, b) == 0.0


# ---- captions ----
def test_caption_rules_file(mods, tmp_path):
    D = mods[1]
    assert D.short_captions("an old lantern with a lit candle, front view") == ("old lantern", "old lantern", "an old lantern")
    f = tmp_path / "rules.json"
    f.write_text(json.dumps({"drop": [["\\bold\\s+", ""]], "when": "\\blit\\b", "subject": "\\b(?:lantern|lamp)\\b",
                             "prefix": "lit", "already": "\\blit\\b"}))
    try:
        assert D.load_caption_rules(f)
        assert D.short_captions("an old lantern with a lit candle, front view") == ("lit lantern", "lit lantern", "a lit lantern")
        assert D.short_captions("brass oil lamp", context="brass oil lamp, lit, side view")[:2] == ("lit brass oil lamp", "lit lamp")
        assert D.short_captions("red apple with a leaf")[0] == "red apple"
    finally:
        assert not D.load_caption_rules()


def test_flip_rule(mods):
    D = mods[1]
    ok = lambda c, mode="aware", flip=True: D.flip_ok({"row": c.split(",")[0], "cell": c, "flip": flip}, mode)  # noqa: E731
    assert ok("knight holding an iron sword, facing left")
    assert not ok("wooden sign reading \"INN\"") and not ok("playing card with a red heart") and not ok("L-shaped bracket")
    assert ok("wooden sign reading \"INN\"", "all") and not ok("knight", "off") and not ok("knight", "all", flip=False)
    assert D.mirror_text("arrow pointing Left, turning clockwise") == "arrow pointing Right, turning anticlockwise"
    assert D.mirror_text("leftover bread") == "leftover bread"


class FakeText:
    """ids() over a growing string table, like the cache but never missing."""

    def __init__(self):
        self.where = {"": 0}

    def ids(self, strings, template=""):
        if isinstance(template, str):
            template = [template] * len(strings)
        return torch.tensor([self.where.setdefault((t + s) if s else s, len(self.where)) for s, t in zip(strings, template)])


def records(n=64):
    return [{"row": CAPTIONS[i % 10].split(",")[0], "cell": CAPTIONS[i % 10] + f", variant {i}", "flip": i % 5 != 0,
             "native": 32, "design": f"d{i // 2}", "split": "train", "n": i} for i in range(n)]


def test_mirrored_sprite_gets_mirrored_caption(mods):
    T, D = mods[:2]
    recs = [{"row": "arrow", "cell": "arrow pointing left", "flip": True, "n": 0, "native": 32},
            {"row": "sign", "cell": "sign with text, facing left", "flip": True, "n": 1, "native": 32}]
    text = FakeText()
    tabs = T.caption_ids(recs, text, [D.size_template(32)] * 2)
    names = {v: k for k, v in text.where.items()}
    may = torch.tensor([D.flip_ok(r) for r in recs])
    assert may.tolist() == [True, False]
    seen = set()
    for seed in range(20):
        pick = torch.tensor([0, 1])
        ids, flip, _ = T.draw_captions(tabs, pick, torch.Generator().manual_seed(seed), 0.0, 0.0, 0.0, may[pick])
        assert not flip[1] and names[int(ids[1])].endswith("facing left")
        assert names[int(ids[0])].endswith("pointing right" if flip[0] else "pointing left")
        seen.add(bool(flip[0]))
    assert seen == {True, False}


# ---- EMA ----
def test_ema_and_second_ema(mods):
    T = mods[0]
    torch.manual_seed(0)
    m = torch.nn.Linear(3, 3)
    e1, e2 = T.make_ema(m, 0.9), T.make_ema(m, 0.99)
    ref = m.weight.detach().clone()
    for k in range(20):
        with torch.no_grad():
            m.weight.add_(0.1)
        e1.update_parameters(m)
        e2.update_parameters(m)
        ref = m.weight.detach().clone() if k == 0 else 0.9 * ref + 0.1 * m.weight.detach()   # the first update copies
    assert torch.allclose(e1.module.weight, ref, atol=1e-6)
    assert (m.weight - e2.module.weight).mean() > (m.weight - e1.module.weight).mean() > 0


# ---- toy data, model and text encoder ----
class Enc:
    """A stand-in text encoder: 8 tokens x 16, deterministic per string."""
    length, dim = 8, 16
    calls = 0

    def __call__(self, ss):
        Enc.calls += len(ss)
        import zlib
        t = torch.stack([torch.randn(8, 16, generator=torch.Generator().manual_seed(zlib.crc32(s.encode()))) for s in ss])
        ln = torch.tensor([min(8, len(s.split())) for s in ss])
        t = t * (torch.arange(8)[None] < ln[:, None])[..., None]
        return t, ln, (t.sum(1) / ln.clamp(min=1)[:, None]).half()


TOY = {"size": "toy", "sampling": {"solver": "heun", "teacher_steps": 2},
       "constructor": dict(text_dim=16, pool_dim=16, text_tokens=8, cond_dim=32, outer_blocks=1, core_blocks=1,
                           outer_dim=32, core_dim=32, outer_heads=2, core_heads=2, outer_hidden=64, core_hidden=64,
                           stem=16, pred="x0", self_cond=True, pix_blocks=1, pix_heads=2, pix_hidden=32, core_loops=2,
                           dec_loops=2)}


def sprite_folder(path, n=48, designs=True):
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cols = ["red", "blue", "green", "gold"]
    with open(path / "captions.jsonl", "w") as fh:
        for i in range(n):
            a = np.zeros((32, 32, 4), np.uint8)
            a[8:24, 8 + i % 5:24] = [*rng.integers(0, 255, 3), 255]
            a[8, 8 + i % 5:24] = [20, 20, 20, 255]
            Image.fromarray(a, "RGBA").save(path / f"s{i:02d}.png")
            rec = {"file": f"s{i:02d}.png", "caption": f"{cols[i % 4]} block {i // 2} with a dark top edge, facing left"}
            if designs:
                rec["design"] = f"d{i // 2}"
            fh.write(json.dumps(rec) + "\n")
    return path


@pytest.fixture
def toy(mods, tmp_path, monkeypatch):
    T, D, TC, G = mods
    monkeypatch.setattr(TC, "load_encoder", lambda device: Enc())
    Enc.calls = 0
    (tmp_path / "toy.json").write_text(json.dumps(TOY))
    data = sprite_folder(tmp_path / "sprites")
    common = ["--data", str(data), "--config", str(tmp_path / "toy.json"), "--device", "cpu", "--batch", "8",
              "--log-every", "1", "--preset", "manual", "--no-sheets"]
    return T, D, TC, G, tmp_path, common


# ---- text cache ----
def test_cache_build_if_missing_and_top_up(mods, tmp_path, monkeypatch):
    T, D, TC, G = mods
    loads = []
    monkeypatch.setattr(TC, "load_encoder", lambda device: loads.append(1) or Enc())
    cache = tmp_path / "cache"
    first = ["", "pixel art, 32px, red apple", "pixel art, 32px, blue hat facing left"]
    info = TC.ensure_cache(cache, first, "cpu", log=lambda *_: None)
    assert info["created"] and info["added"] == 3 and len(loads) == 1 and not (cache / "shards.json").exists()
    assert TC.ensure_cache(cache, first, "cpu")["added"] == 0 and len(loads) == 1          # complete: no encoder load
    more = first + ["pixel art, 32px, green slime", "pixel art, 32px, gold coin"]
    with pytest.raises(SystemExit):                                                          # strict when building is off
        TC.ensure_cache(cache, more, "cpu", build=False)
    info = TC.ensure_cache(cache, more, "cpu", log=lambda *_: None)
    assert not info["created"] and info["added"] == 2 and len(loads) == 2
    assert json.loads((cache / "shards.json").read_text()) == [".", "shard_001"]
    TC.ensure_cache(cache, more + ["pixel art, 32px, iron key"], "cpu", log=lambda *_: None)
    assert json.loads((cache / "shards.json").read_text()) == [".", "shard_001", "shard_002"]
    text = TC.TextCache(cache, "cpu")
    assert text.strings[0] == "" and len(text.strings) == 6
    # rows read back across shards equal a fresh encode, to int8 precision; row 0 is the empty prompt
    want = ["pixel art, 32px, iron key", "", "pixel art, 32px, green slime", "pixel art, 32px, red apple"]
    tok, mask, pool = text.get(text.ids(want))
    t, ln, p = Enc()(want)
    assert torch.equal(mask.sum(1), ln) and not mask[1].any()
    assert (tok - t).abs().max() <= t.abs().amax(-1).max() / 127 * 0.51 + 1e-3
    assert torch.equal(pool, p.float())
    with pytest.raises(SystemExit):
        text.ids(["pixel art, 32px, never encoded"])


def test_quantize_format(mods):
    """int8 with one fp16 scale per token, scale = absmax / 127."""
    TC = mods[2]
    t = torch.randn(5, 8, 16) * 3
    t[0, 4:] = 0
    q, sc = TC.quantize(t)
    ref_sc = (t.abs().amax(-1) / 127).clamp(min=1e-8)
    assert torch.equal(q, torch.round(t / ref_sc[..., None]).clamp(-127, 127).to(torch.int8)) and torch.equal(sc, ref_sc.half())


def test_trainer_builds_and_tops_up_the_cache(toy):
    T, D, TC, G, tmp, common = toy
    T.main(common + ["--out", str(tmp / "a"), "--steps", "1", "--prompts", "none"])
    built = Enc.calls
    assert built > 0 and (tmp / "sprites/text_cache/strings.json").exists()
    T.main(common + ["--out", str(tmp / "b"), "--steps", "1", "--prompts", "none"])
    assert Enc.calls == built                                    # nothing missing: the encoder is not run again
    (tmp / "p.txt").write_text("purple gem\nred apple\n")
    T.main(common + ["--out", str(tmp / "c"), "--steps", "1", "--prompts", str(tmp / "p.txt")])
    assert Enc.calls == built + 2                                # only the two new prompts were encoded
    with pytest.raises(SystemExit):
        T.main(common + ["--out", str(tmp / "d"), "--steps", "1", "--no-cache-build"])   # built-in prompts missing


# ---- input validation ----
def test_input_validation(mods, tmp_path):
    D = mods[1]
    with pytest.raises(SystemExit, match="no .png files"):
        (tmp_path / "empty").mkdir()
        D.read_sprite_folder(tmp_path / "empty")
    bad = tmp_path / "bad"
    bad.mkdir()
    ok = np.zeros((32, 32, 4), np.uint8)
    ok[4:20, 4:20] = 255
    Image.fromarray(ok, "RGBA").save(bad / "nocap.png")
    Image.fromarray(np.zeros((64, 64, 4), np.uint8), "RGBA").save(bad / "big.png")
    (bad / "big.txt").write_text("a big one")
    Image.fromarray(ok[..., :3], "RGB").save(bad / "rgb.png")
    (bad / "rgb.txt").write_text("no alpha")
    Image.fromarray(np.zeros((32, 32, 4), np.uint8), "RGBA").save(bad / "clear.png")
    (bad / "clear.txt").write_text("nothing drawn")
    with pytest.raises(SystemExit) as e:
        D.read_sprite_folder(bad)
    msg = str(e.value)
    assert "4 of 4" in msg and "no caption" in msg and "64x64" in msg and "no transparency" in msg and "fully transparent" in msg
    few = sprite_folder(tmp_path / "few", n=10, designs=False)
    recs, _ = D.read_sprite_folder(few)
    with pytest.raises(SystemExit, match="too little data for a held-out split"):
        D.assign_splits(recs)
    assert D.assign_splits(recs, holdout=0)["train"] == 10


def test_splits_are_seeded_and_by_design(mods, tmp_path):
    D = mods[1]
    recs, rgba = D.read_sprite_folder(sprite_folder(tmp_path / "s", n=90))
    for i, r in enumerate(recs):          # designs of 3 sprites, so single sprites can be held out too
        r["design"] = f"d{i // 3}"
    again = [dict(r) for r in reversed(recs)]
    c = D.assign_splits(recs, seed=0)
    D.assign_splits(again, seed=0)
    assert {r["file"]: r["split"] for r in recs} == {r["file"]: r["split"] for r in again}     # order-independent
    assert c["holdout_design"] == 12 and c["holdout_sprite"] == 4 and c["train"] == 74
    held = {r["design"] for r in recs if r["split"] == "holdout_design"}
    assert not held & {r["design"] for r in recs if r["split"] != "holdout_design"}
    other = [dict(r, split=None) for r in recs]
    for r in other:
        del r["split"]
    D.assign_splits(other, seed=1)
    assert {r["file"]: r["split"] for r in recs} != {r["file"]: r["split"] for r in other}
    # a pack holds the same pixels as the folder
    D.write_pack(tmp_path / "pack", recs, rgba)
    r2, p2, info = D.load_data(tmp_path / "pack")
    ids = torch.arange(len(recs))
    assert info["kind"] == "pack" and torch.equal(p2.batch(ids), D.Pack(rgba=rgba).batch(ids))
    assert [r["split"] for r in r2] == [r["split"] for r in recs]
    flip = torch.tensor([True, False])
    assert torch.equal(p2.batch(ids[:2], flip)[0], p2.batch(ids[:1])[0].flip(-1))


# ---- presets ----
def test_presets(mods):
    T = mods[0]
    d62 = T.preset_values("d62-1211", 421181)
    launch = dict(muon_lr=0.015, adamw_lr=3e-4, ema=0.9995, t_mean=0.25, t_mean_ramp="40000,90000", p_short=0.15,
                  p_row=0.15, p_empty=0.1, steps=280000, cooldown_from=228000, cooldown_floor=0.2, save_every=6000,
                  eval_every=6000, images_every=6000, save_every_cooldown=2000, eval_every_cooldown=2000, compile=True,
                  flip="aware", batch=256, warmup=1000)
    assert {k: d62[k] for k in launch} == launch
    full = T.preset_values("scratch", 421181)      # the d62 set at batch 256: the d62 recipe, without torch.compile
    assert full == dict(d62, compile=False)
    small = T.preset_values("scratch", 30000)
    assert small["steps"] == 20000 and small["cooldown_from"] == 16286 and small["cooldown_floor"] == 0.2
    assert small["t_mean_ramp"] == "2857,6428" and small["ema"] == 0.999 and small["eval_every"] == 500
    ft = T.preset_values("finetune", 5000)
    assert ft["steps"] == 1000 and ft["muon_lr"] == 0.005 and ft["adamw_lr"] == 1e-4 and ft["rewarm"] == 100
    assert ft["cooldown_from"] == 200 and ft["cooldown_floor"] == 0.2 and "t_mean" not in ft
    assert T.preset_values("finetune", 10**7)["steps"] == 25000 and T.preset_values("manual", 5) == {}
    a, given = T.resolve_args(["--data", "x", "--out", "y", "--muon-lr", "0.01", "--init", "d62-1211"])
    assert a.preset == "finetune"
    used = T.apply_preset(a, given, 5000)
    assert a.muon_lr == 0.01 and "muon_lr" not in used and a.adamw_lr == 1e-4      # a flag beats the preset
    assert T.resolve_args(["--data", "x", "--out", "y"])[0].preset == "scratch"
    with pytest.raises(SystemExit):
        T.resolve_args(["--out", "y"])


def test_help_lists_every_option(mods):
    T = mods[0]
    text = T.parser().format_help()
    for k in T.DEFAULTS:
        if k not in ("rewarm_from",):
            assert "--" + k.replace("_", "-") in text, k


# ---- end to end ----
def state(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def flat(obj, pre=""):
    if torch.is_tensor(obj):
        return {pre: obj}
    if isinstance(obj, dict):
        return {k2: v2 for k, v in obj.items() for k2, v2 in flat(v, f"{pre}.{k}").items()}
    if isinstance(obj, (list, tuple)):
        return {k2: v2 for i, v in enumerate(obj) for k2, v2 in flat(v, f"{pre}.{i}").items()}
    return {}


def same(a, b):
    fa, fb = flat(a), flat(b)
    return fa.keys() == fb.keys() and all(torch.equal(fa[k], fb[k]) for k in fa)


def test_end_to_end_train_save_resume_generate(toy, monkeypatch, capsys):
    T, D, TC, G, tmp, common = toy
    from safetensors import safe_open
    from safetensors.torch import load_file
    flags = ["--ema", "0.5", "--ema2", "0.9", "--p-short", "0.2", "--t-mean", "0.25", "--t-mean-ramp", "2,5",
             "--warmup", "2", "--cooldown-from", "4", "--cooldown-floor", "0.2", "--eval-every", "3", "--prompts", "none"]
    run = tmp / "run"
    plan = T.main(common + flags + ["--out", str(run), "--steps", "6", "--save-every", "3"])
    assert plan["train_sprites"] == 40 and plan["micro_batch"] == 8 and plan["saves"] == 2
    names = {p.name for p in run.iterdir()}
    assert {"config.json", "plan.json", "splits.json", "log.jsonl", "metrics.jsonl", "state.pt", "ema.safetensors",
            "ema2.safetensors", "ema_000003.safetensors", "ema2_000003.safetensors", "ema_000006.safetensors"} <= names
    log = [json.loads(x) for x in open(run / "log.jsonl")]
    assert [r["step"] for r in log] == list(range(6)) and all(math.isfinite(r["loss"]) for r in log)
    assert [r["lr"] for r in log[:2]] == [0.5, 1.0] and abs(log[5]["lr"] - 0.6) < 1e-9
    evals = [json.loads(x) for x in open(run / "metrics.jsonl")]
    assert [m["step"] for m in evals] == [3, 6] and "loss/holdout_design" in evals[0] and "loss/train" in evals[0]
    splits = json.loads((run / "splits.json").read_text())
    assert sorted(set(splits.values())) == ["holdout_design", "train"] and len(splits) == 48
    st = state(run / "state.pt")
    assert st["step"] == 6 and st["ema2"] is not None
    # the EMA file is the first EMA's weights, with standard metadata
    ema = load_file(str(run / "ema.safetensors"))
    assert all(torch.equal(ema[k], st["ema"]["module." + k]) for k in ema)
    assert not same(load_file(str(run / "ema2.safetensors")), ema)
    with safe_open(str(run / "ema.safetensors"), "pt") as f:
        meta = f.metadata()
    assert meta["model_kind"] == "teacher" and meta["step"] == "6" and meta["run"] == "run" and meta["config"] == "toy.json"
    assert meta["pred"] == "x0" and meta["self_cond"] == "true" and meta["sshs_model_hash"]
    assert "/" not in meta["config"] and str(tmp) not in json.dumps(meta)
    assert "generate.py" in capsys.readouterr().out

    # the same run again is bit-identical (CPU fp32), and so is a run that stops at 4 and resumes
    T.main(common + flags + ["--out", str(tmp / "again"), "--steps", "6", "--save-every", "3"])
    assert same(state(tmp / "again/state.pt"), st)
    with pytest.raises(SystemExit, match="already holds a run"):
        T.main(common + flags + ["--out", str(run), "--steps", "6"])
    part = tmp / "part"
    T.main(common + flags + ["--out", str(part), "--steps", "4", "--save-every", "3"])
    s3 = state(part / "state.pt")
    assert s3["step"] == 4 and same(s3["model"], state(tmp / "again/state.pt")["model"]) is False
    T.main(["--resume", str(part), "--steps", "6"])
    resumed = state(part / "state.pt")
    assert resumed["step"] == 6 and json.loads((part / "config.json").read_text())["steps"] == 6
    # an exact resume restores weights, both EMAs and both optimizers; the draws after it are a new stream
    # (seed + step), so the weights differ from the uninterrupted run
    T2 = T.build_model(TOY)
    e1, e2 = T.make_ema(T2, 0.5), T.make_ema(T2, 0.9)
    om, oa = T.make_optimizers(T2, argparse.Namespace(muon_lr=0.015, adamw_lr=3e-4))
    assert T.load_state(part / "state.pt", T2, e1, e2, om, oa) == 6
    assert same(T2.state_dict(), resumed["model"]) and same(e2.state_dict(), resumed["ema2"]) and same(oa.state_dict(), resumed["opt_a"])
    old = dict(resumed, ema2=None)                      # a state saved without a second EMA starts it from the first
    torch.save(old, tmp / "old.pt")
    T.load_state(tmp / "old.pt", T2, e1, e2, om, oa)
    assert same(e2.state_dict(), resumed["ema"])

    # fine-tune from the saved weights: step-0 eval equals the run's last eval, the rate re-warms
    ft = tmp / "ft"
    T.main(common + ["--out", str(ft), "--init", str(run / "ema.safetensors"), "--steps", "4", "--rewarm", "2",
                     "--eval-every", "2", "--ema", "0.5", "--prompts", "none"])
    fe = [json.loads(x) for x in open(ft / "metrics.jsonl")]
    assert fe[0]["step"] == 0 and fe[0]["loss/holdout_design"] == evals[-1]["loss/holdout_design"]
    assert [json.loads(x)["lr"] for x in open(ft / "log.jsonl")][:3] == [0.5, 1.0, 1.0]

    # generate.py loads the result (its config lookup is by name next to generate.py: point it at the toy config)
    monkeypatch.setattr(G, "load_config", lambda name: TOY)
    b = G.TorchBackend(str(run / "ema.safetensors"), torch.device("cpu"))
    assert b.sampler == "heun" and b.steps == 2 and b.self_cond and not b.guided
    assert same(b.model.state_dict(), ema)


def test_dry_run_trains_nothing(toy, capsys):
    T, D, TC, G, tmp, common = toy
    argv = [x for x in common if x not in ("--preset", "manual")] + ["--out", str(tmp / "dry"), "--preset", "scratch", "--dry-run"]
    plan = T.main(argv)
    out = capsys.readouterr().out
    assert "dry run OK" in out and plan["preset"] == "scratch" and plan["preset_set"]["steps"] == 2000
    assert not (tmp / "dry/state.pt").exists() and not (tmp / "dry/config.json").exists()
    assert (tmp / "sprites/text_cache/strings.json").exists()        # the cache is ready for the real run


def test_nan_guard_keeps_last_good_state(toy, monkeypatch):
    T, D, TC, G, tmp, common = toy
    run = tmp / "nan"
    real, calls = D.channel_weights, [0]

    def weights(x0):
        calls[0] += 1
        return real(x0) * (float("nan") if calls[0] > 4 else 1.0)
    monkeypatch.setattr(D, "channel_weights", weights)
    with pytest.raises(SystemExit) as e:
        T.main(common + ["--out", str(run), "--steps", "8", "--save-every", "3", "--eval-every", "100", "--prompts", "none"])
    assert e.value.code == 2
    st = state(run / "state.pt")
    assert st["step"] == 3 and all(torch.isfinite(v).all() for v in flat(st["model"]).values())
    assert not (run / "ema.safetensors").exists()


def test_low_disk_skips_the_save(toy, monkeypatch, capsys):
    T, D, TC, G, tmp, common = toy
    monkeypatch.setattr(T.shutil, "disk_usage", lambda p: argparse.Namespace(free=1000))
    T.main(common + ["--out", str(tmp / "full"), "--steps", "2", "--prompts", "none"])
    assert "not saved" in capsys.readouterr().out and not (tmp / "full/state.pt").exists()


def test_pick_accum_from_free_memory(mods):
    """Measured d62 peaks: 5.0 / 8.8 / 16.2 / 30.9 GB at micro-batch 16 / 32 / 64 / 128 (no compile), 33.9 GB at 256 compiled."""
    T = mods[0]
    dev = torch.device("cpu")
    assert T.pick_accum(256, dev) == 1                                   # no GPU: nothing to split for
    assert [T.pick_accum(256, dev, free_gb=g) for g in (47, 23.5, 11.5, 7.5)] == [2, 4, 8, 16]
    assert T.pick_accum(256, dev, compiled=True, free_gb=47) == 1
    assert T.pick_accum(24, dev, free_gb=1) == 8                         # stops where the batch no longer halves
    for mb, gb in ((16, 5.0), (32, 8.8), (64, 16.2), (128, 30.9)):
        assert abs(T.GB_FIXED + T.GB_PER_SPRITE * mb - gb) < 0.6


# ---- the d62-1224 long-run recipe ----
LONG = dict(steps=336000, cooldown_from=228000, cooldown_floor=0.1, warmup=1000, eval_every=6000, images_every=6000,
            save_every=6000, eval_every_cooldown=4000, save_every_cooldown=2000, ema=0.9995, ema2=0.999875,
            t_mean=0.25, t_mean_ramp="40000,90000")


def test_long_run_schedule_and_extensions(mods):
    T = mods[0]
    a = ns(T, **LONG)
    assert T.lr_factor(0, a) == 1 / 1000 and T.lr_factor(999, a) == 1.0 and T.lr_factor(227999, a) == 1.0
    assert T.lr_factor(228000, a) == 1.0 and abs(T.lr_factor(282000, a) - 0.55) < 1e-9   # cosine: half-way = mid-rate
    assert abs(T.lr_factor(335999, a) - 0.1) < 1e-6
    # every rate in the decay is a cosine of the decay's progress
    for s in range(228000, 336000, 997):
        c = (s - 228000) / 108000
        assert abs(T.lr_factor(s, a) - (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * c)))) < 1e-12
    # 74 evals; saves: 37 every 6k before the decay, 54 every 2k in it (228k-334k), and the final one
    assert T.count_evals(a) == 74 and T.count_saves(a) == 1 + 37 + 54
    # (a) +24k before the decay: --steps 360000 --cooldown-from 252000 keeps the peak rate up to 252k, then the same cosine
    ext = ns(T, **(LONG | dict(steps=360000, cooldown_from=252000)))
    assert all(T.lr_factor(s, ext) == 1.0 for s in range(1000, 252001, 1000))
    assert abs(T.lr_factor(359999, ext) - 0.1) < 1e-6
    # (b) +12k flat at the floor after the end: the rates set to 0.1x and a floor of 1 from 336k
    tail = ns(T, **(LONG | dict(steps=348000, cooldown_from=336000, cooldown_floor=1.0, muon_lr=0.0015, adamw_lr=3e-5)))
    assert all(T.lr_factor(s, tail) == 1.0 for s in range(336000, 348001, 500))
    assert abs(tail.muon_lr - 0.1 * 0.015) < 1e-12 and abs(tail.adamw_lr - 0.1 * 3e-4) < 1e-12
    assert [T.t_mean_at(s, a) for s in (0, 40000, 65000, 90000, 336000)] == [0.25, 0.25, 0.125, 0.0, 0.0]


def split_folder(path, n_designs=16, per=4):
    """Designs of `per` sprites with explicit splits: designs 0-1 held out whole, one sprite of designs 2-3 held out."""
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    cols = ["red", "blue", "green", "gold"]
    with open(path / "captions.jsonl", "w") as fh:
        for d in range(n_designs):
            for k in range(per):
                i = d * per + k
                a = np.zeros((32, 32, 4), np.uint8)
                a[6 + k:24, 8 + d % 5:24] = [*rng.integers(0, 255, 3), 255]
                Image.fromarray(a, "RGBA").save(path / f"s{i:03d}.png")
                split = "holdout_design" if d < 2 else "holdout_sprite" if d < 4 and k == 0 else "train"
                cap = f"{cols[d % 4]} block {d} with a {cols[(d + 1) % 4]} top edge, nude figure in a bra, facing left"
                fh.write(json.dumps({"file": f"s{i:03d}.png", "caption": cap, "design": f"d{d}", "split": split,
                                     "source": "azyg0s" if d % 3 == 0 else "krea-r3"}) + "\n")
    return path


def test_long_run_flags_holdouts_probes_and_resume(mods, tmp_path, monkeypatch):
    """The d62-1224 flags at toy scale: both held-out sets scored at every eval and never trained on, both EMAs saved
    in the dense decay saves, probes and baseline, then the two extensions resumed from state.pt."""
    T, D, TC, G = mods
    monkeypatch.setattr(TC, "load_encoder", lambda device: Enc())
    (tmp_path / "toy.json").write_text(json.dumps(TOY))
    data = split_folder(tmp_path / "sprites")
    (tmp_path / "base.json").write_text(json.dumps({"loss/holdout_design": 1.0, "binding/bound": 0.5}))
    held = set(range(0, 8)) | {8, 12}
    trained = []
    real = D.Pack.batch

    def batch(self, ids, flip=None):
        if flip is not None:            # the training draw passes flips; evals and sheets do not
            trained.extend(int(x) for x in ids)
        return real(self, ids, flip)
    monkeypatch.setattr(D.Pack, "batch", batch)
    common = ["--data", str(data), "--config", str(tmp_path / "toy.json"), "--device", "cpu", "--batch", "8",
              "--log-every", "1", "--preset", "manual", "--prompts", "none", "--no-sheets",
              "--muon-lr", "0.015", "--adamw-lr", "3e-4", "--warmup", "2", "--ema", "0.9", "--ema2", "0.99",
              "--t-mean", "0.25", "--t-mean-ramp", "2,5", "--p-short", "0.15", "--p-row", "0.15", "--p-empty", "0.1",
              "--flip", "aware", "--source-weights", "azyg0s=1,default=2", "--probes", "--term-probe",
              "--baseline", str(tmp_path / "base.json"),
              "--eval-every", "6", "--images-every", "6", "--save-every", "6", "--eval-every-cooldown", "4",
              "--save-every-cooldown", "2"]
    run = tmp_path / "run"
    T.main(common + ["--out", str(run), "--steps", "16", "--cooldown-from", "8", "--cooldown-floor", "0.1"])
    assert trained and not (set(trained) & held)
    ev = [json.loads(x) for x in open(run / "metrics.jsonl")]
    assert [m["step"] for m in ev] == [6, 8, 12, 16]
    for m in ev:
        assert {"loss/holdout_design", "loss/holdout_sprite", "loss/train", "text_gain/holdout_design", "text_gain/train",
                "loss/holdout_design_ours", "loss/holdout_design_azyg0s", "swap/colour_win", "swap/term_n",
                "vs_base/loss/holdout_design"} <= m.keys()
    names = {p.name for p in run.iterdir()}
    for s in (8, 10, 12, 14, 16):        # dense decay saves: both EMAs every 2 steps from the decay start
        assert f"ema_{s:06d}.safetensors" in names and f"ema2_{s:06d}.safetensors" in names
    # the probe sheets (one short run with sheets on: a sheet eval samples 30 Heun steps per prompt)
    sheets = tmp_path / "sheets"
    T.main([x for x in common if x != "--no-sheets"] + ["--out", str(sheets), "--steps", "2", "--eval-every", "100",
                                                        "--save-every", "0", "--save-every-cooldown", "0"])
    got = {p.name for p in sheets.iterdir()}
    assert {"structure_000002.png", "accept_000002.png", "binding_000002.png", "bare_000002.png",
            "heldout_designs_000002.png", "seen_designs_000002.png"} <= got
    m = json.loads(open(sheets / "metrics.jsonl").readline())
    assert {"binding/bound", "vs_base/binding/bound", "pixels/colours_per_sprite", "pixels/edge_dark_frac"} <= m.keys()
    lr = {r["step"]: r["lr"] for r in map(json.loads, open(run / "log.jsonl"))}
    assert lr[7] == 1.0 and abs(lr[15] - (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 7 / 8)))) < 1e-9

    # (a) +extension BEFORE the decay: stop at step 6, resume with steps and decay start both moved by 4
    pre = tmp_path / "pre"
    T.main(common + ["--out", str(pre), "--steps", "6", "--cooldown-from", "8", "--cooldown-floor", "0.1"])
    s6 = state(pre / "state.pt")
    assert s6["step"] == 6
    copy = tmp_path / "pre2"
    import shutil as sh
    sh.copytree(pre, copy)
    T.main(["--resume", str(pre), "--steps", "20", "--cooldown-from", "12"])
    T.main(["--resume", str(copy), "--steps", "20", "--cooldown-from", "12"])
    assert same(state(pre / "state.pt"), state(copy / "state.pt"))          # a resume is deterministic
    lr = [json.loads(x) for x in open(pre / "log.jsonl")]
    after = {r["step"]: r["lr"] for r in lr if r["step"] > 6}
    assert min(after) == 7 and all(after[s] == 1.0 for s in range(7, 12))     # still at the peak, no jump
    assert abs(after[19] - (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 7 / 8)))) < 1e-9
    cfg = json.loads((pre / "config.json").read_text())
    assert (cfg["steps"], cfg["cooldown_from"], cfg["t_mean_ramp"], cfg["ema2"], cfg["term_probe"]) == (20, 12, "2,5", 0.99, True)
    end = state(pre / "state.pt")
    assert end["step"] == 20 and end["ema"]["n_averaged"] == end["ema2"]["n_averaged"] == s6["ema"]["n_averaged"] + 13
    # the resumed optimizers continued from the saved ones (Muon momentum buffers carried over, not restarted)
    T2 = T.build_model(TOY)
    e1, e2 = T.make_ema(T2, 0.9), T.make_ema(T2, 0.99)
    om, oa = T.make_optimizers(T2, argparse.Namespace(muon_lr=0.015, adamw_lr=3e-4))
    assert T.load_state(copy / "state.pt", T2, e1, e2, om, oa) == 20 and oa.state_dict()["state"]

    # (b) +flat tail AFTER the end: resume the finished run at 0.1x the rates, floor 1 from the old end
    T.main(["--resume", str(run), "--steps", "20", "--cooldown-from", "16", "--cooldown-floor", "1",
            "--muon-lr", "0.0015", "--adamw-lr", "3e-5"])
    st = state(run / "state.pt")
    assert st["step"] == 20
    assert abs(st["opt_m"]["param_groups"][0]["lr"] - 0.0015) < 1e-12 and abs(st["opt_a"]["param_groups"][0]["lr"] - 3e-5) < 1e-12
    tail = {r["step"]: r["lr"] for r in map(json.loads, open(run / "log.jsonl")) if r["step"] > 16}
    assert sorted(tail) == [17, 18, 19] and all(v == 1.0 for v in tail.values())
    assert [m["step"] for m in map(json.loads, open(run / "metrics.jsonl"))][-2:] == [18, 20]
    assert not (set(trained) & held)


def test_wandb_scalars_split_by_t(mods):
    T = mods[0]
    assert T.EVAL_TS == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] and T.MEAN_TS == T.EVAL_TS[:9]
    by_t = [round(0.01 * (k + 1), 5) for k in range(10)]
    m = {"step": 6000, "loss/holdout_design": 0.1, "n/x": 3, "loss/holdout_design_by_t": by_t,
         "swap/term_by_pair": {"a>b": [1.0, 2]}, "note": "text"}
    snap = json.dumps(m)
    w = T.wandb_scalars(m)
    assert json.dumps(m) == snap                                   # metrics.json input untouched (list kept)
    assert w["step"] == 6000 and w["loss/holdout_design"] == 0.1 and w["n/x"] == 3
    keys = [f"loss/holdout_design_by_t/{t}" for t in ("0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0")]
    assert [w[k] for k in keys] == by_t
    assert "loss/holdout_design_by_t" not in w and "swap/term_by_pair" not in w and "note" not in w
    assert len(w) == 3 + 10
    assert T.wandb_scalars({"loss/train": 0.2}) == {"loss/train": 0.2}   # no by_t list: pass-through only


def test_flow_loss_t1_rows_and_means(mods):
    """t = 1.0 is finite (xt = eps), appending it leaves the 0.1-0.9 rows bit-identical (same fixed noise), and the
    eval means stay over 0.1-0.9."""
    T = mods[0]

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(0.5))

        def forward(self, xt, tt, pool, tok, mask):
            return self.w * xt + tt[:, None, None, None]

    torch.manual_seed(0)
    x0, m = torch.rand(3, 4, 8, 8) * 2 - 1, Toy()
    a = T.flow_loss(m, x0, None, None, None, T.MEAN_TS, bf16=False)
    b = T.flow_loss(m, x0, None, None, None, T.EVAL_TS, bf16=False)
    assert b.shape == (10, 3) and torch.isfinite(b).all() and torch.equal(a, b[:9])
    eps = torch.randn(x0.shape, generator=torch.Generator().manual_seed(1234))
    assert torch.allclose(b[9], ((0.5 * eps + 1 - (eps - x0)) ** 2).flatten(1).mean(1))


# ---- other sizes ----
def test_resize_keeps_32px_and_stretches_the_positions(mods):
    from model import Rotary2D
    T = mods[0]
    torch.manual_seed(0)
    m = T.build_model(TOY).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))       # a fresh model returns zeros: give every layer something to do
    args = (torch.tensor([0.3, 0.9]), torch.randn(2, 16), torch.randn(2, 8, 16), torch.ones(2, 8, dtype=torch.bool))
    x = torch.randn(2, 4, 32, 32)
    want, keys = m(x, *args), m.state_dict().keys()
    assert torch.allclose(m.resize(32)(x, *args), want, atol=1e-6)
    assert m.resize(64).size == 64 and m(torch.randn(2, 4, 64, 64), *args).shape == (2, 4, 64, 64)
    assert m.state_dict().keys() == keys             # positions are not weights: the file format does not change
    assert torch.equal(m.resize(32)(x, *args), m(x, *args)) and torch.allclose(m(x, *args), want, atol=1e-6)
    a, b = Rotary2D(16, 16, 8), Rotary2D(32, 32, 8, trained=16)     # positions -0.25, 0.25, 0.75 ... 15.25
    angle = torch.atan2(b.sin_col[:32, 0], b.cos_col[:32, 0])
    assert angle[0] == pytest.approx(-0.25, abs=1e-5) and angle[1] == pytest.approx(0.25, abs=1e-5)
    assert torch.equal(Rotary2D(16, 16, 8).cos_row, a.cos_row)
    for bad in (30, 16):
        with pytest.raises(ValueError, match="multiple of 4"):
            m.resize(bad)


def test_train_and_draw_at_64(toy, monkeypatch):
    T, D, TC, G, tmp, common = toy
    from safetensors import safe_open
    data = tmp / "big"
    data.mkdir()
    for p in (tmp / "sprites").glob("*.png"):
        Image.open(p).resize((64, 64), Image.NEAREST).save(data / p.name)
    (data / "captions.jsonl").write_text((tmp / "sprites/captions.jsonl").read_text())
    flags = [x if x != str(tmp / "sprites") else str(data) for x in common]
    flags += ["--size", "64", "--eval-every", "2", "--ema", "0.5"]
    flags += ["--prompts", "none"]
    plan = T.main(flags + ["--out", str(tmp / "r"), "--steps", "2", "--save-every", "1"])
    assert plan["train_sprites"] == 40
    T.main(["--resume", str(tmp / "r"), "--steps", "3"])        # the size comes back with the settings
    with safe_open(str(tmp / "r/ema.safetensors"), "pt") as f:
        meta = f.metadata()
    assert meta["image_size"] == "64" and meta["modelspec.resolution"] == "64x64" and meta["step"] == "3"
    monkeypatch.setattr(G, "load_config", lambda name: TOY)
    b = G.TorchBackend(str(tmp / "r/ema.safetensors"), torch.device("cpu"))
    tok, n, pool = Enc()(["a"])
    c = (tok, torch.arange(8)[None] < n[:, None], pool.float())
    x = T.sample(b.model, TC.TextCache(data / "text_cache", "cpu"), torch.tensor([1, 2]), steps=2, bf16=False)
    assert T.grid(list(D.decode(x)), 2).size == (2 * (64 * 4 + 2) + 2, 64 * 4 + 4)     # the trainer's own sheets
    x = G.sample(b, c, c, 2, 4.0, 0, "heun")
    assert x.shape == (1, 4, 64, 64) and G.to_images(x)[0].size == (64, 64)
    assert G.sample(b, c, c, 2, 4.0, 0, init=x, strength=0.5).shape == x.shape     # solstice_64.py's hires
    for bad in (dict(init=x[..., :32, :32], strength=0.5), dict(reference=x, reference_until=0.5)):
        with pytest.raises(ValueError, match="its own size only"):
            G.sample(b, c, c, 2, 4.0, 0, **bad)
    with pytest.raises(SystemExit, match="sprites are 64x64"):
        T.main(common + ["--size", "64", "--out", str(tmp / "x"), "--steps", "1"])
    with pytest.raises(SystemExit, match="multiple of 4"):
        T.main(flags + ["--size", "50", "--out", str(tmp / "x"), "--steps", "1"])
    with pytest.raises(SystemExit, match="32x32 sprites"):
        T.main(flags + ["--probes", "--out", str(tmp / "x"), "--steps", "1"])
