"""distill.py and export_onnx.py end to end on the CPU with a toy model, toy sprites and a toy text encoder: the whole
ladder for a few steps, the outputs loaded by generate.py, exact resume, picking, the loss terms, the error paths,
and an ONNX export run in ONNX Runtime against PyTorch. No downloads, no GPU.

    python -m pytest tests/test_distill.py -q
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import distill as DS  # noqa: E402
import generate as G  # noqa: E402
import solstice_metadata as SM  # noqa: E402
import solstice_textcache as TC  # noqa: E402
import train_model as TM  # noqa: E402

CONFIG = "tests/toy_distill_config.json"
CTOR = json.loads((Path(__file__).parent / "toy_distill_config.json").read_text())["constructor"]
L, DIM = CTOR["text_tokens"], CTOR["text_dim"]
COLOURS = ["red", "green", "blue", "gold", "purple", "white"]
THINGS = ["knight", "slime", "potion bottle", "sword", "frog", "crown", "tree", "key"]


class ToyEncoder:
    """A stand-in for the text encoder: states are a fixed function of the string's words."""
    length, dim = L, DIM

    def __call__(self, strings):
        h = torch.zeros(len(strings), L, DIM)
        length = torch.zeros(len(strings), dtype=torch.long)
        for i, s in enumerate(strings):
            words = s.replace(",", " ").split()[:L]
            length[i] = len(words)
            for j, w in enumerate(words):
                seed = int(hashlib.sha1(w.encode()).hexdigest()[:8], 16)
                h[i, j] = 0.11 * torch.randn(DIM, generator=torch.Generator().manual_seed(seed))
        pool = h.sum(1) / length.clamp(min=1)[:, None]
        return h, length, pool.half()


@pytest.fixture(autouse=True)
def toy_encoder(monkeypatch):
    monkeypatch.setattr(TC, "load_encoder", lambda device: ToyEncoder())


def make_sprites(folder, designs=24, per=2):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    lines = []
    for d in range(designs):
        colour, thing = COLOURS[d % len(COLOURS)], THINGS[d % len(THINGS)]
        for k in range(per):
            a = np.zeros((32, 32, 4), np.uint8)
            y, x = rng.integers(4, 12, 2)
            a[y:y + 14, x:x + 12, :3] = rng.integers(0, 255, 3)
            a[y:y + 14, x:x + 12, 3] = 255
            a[y + 3:y + 6, x + 2:x + 5, :3] = rng.integers(0, 255, 3)
            name = f"d{d:02d}_{k}.png"
            Image.fromarray(a, "RGBA").save(folder / name)
            side = "left" if k else "right"
            lines.append({"file": name, "caption": f"{colour} {thing} with a small mark, side view, facing {side}, variant {d}",
                          "design": f"design-{d}", "row": f"{colour} {thing}"})
    (folder / "captions.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return folder


def make_regular(path, seed=0):
    """A toy Regular model with every weight away from its zero init, saved with a Regular model's metadata."""
    from model import SolsticeGenerator
    torch.manual_seed(seed)
    m = SolsticeGenerator(**CTOR)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    meta = {"architecture": "SolsticeGenerator", "model_kind": "teacher", "weights": "ema", "guidance_distilled": "false",
            "pred": "x0", "self_cond": "true", "config": CONFIG, "sampling_steps": "4", "sampler": "heun", "run": "toy-run",
            "step": "10"}
    SM.save_safetensors({k: v.detach().clone() for k, v in m.state_dict().items()}, path, SM.checkpoint_metadata(meta))
    return path


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("distill")
    return {"root": root, "data": make_sprites(root / "sprites"), "regular": make_regular(root / "regular.safetensors")}


def base(world, *extra):
    return ["--data", str(world["data"]), "--device", "cpu", "--batch", "8", "--accum", "1", *extra]


def conditioning(n=2):
    h, length, pool = ToyEncoder()(["pixel art, 32px, red knight", ""])
    mask = torch.arange(L)[None] < length[:, None]
    cond, uncond = (h[0:1], mask[0:1], pool[0:1].float()), (h[1:2], mask[1:2], pool[1:2].float())
    return cond, uncond


@pytest.fixture(scope="module")
def ladder(world):
    """The whole ladder, 4 steps per stage."""
    mp = pytest.MonkeyPatch()
    mp.setattr(TC, "load_encoder", lambda device: ToyEncoder())
    out = world["root"] / "chain"
    DS.main(["chain", "--teacher", str(world["regular"]), "--out", str(out), "--smoke", "4", *base(world)])
    mp.undo()
    return out


def test_chain_outputs_load_in_generate(world, ladder):
    out = ladder
    cond, uncond = conditioning()
    for name, steps, kind in (("guidance-40-step", 40, "guidance"), ("student-20-step", 20, "student"),
                              ("student-10-step", 10, "student"), ("student-5-step", 5, "student"), ("student-2-step", 2, "student")):
        f = out / "models" / f"{name}.safetensors"
        meta = DS.read_meta(f)
        assert meta["guidance_distilled"] == "true" and meta["sampling_steps"] == str(steps) and meta["model_kind"] == kind
        assert meta["config"] == CONFIG and meta["checkpoint"] == "toy-run" and "picked" in meta
        assert not SM.personal(json.dumps(meta), deny=[]), "no paths in metadata"
        backend = G.TorchBackend(f, torch.device("cpu"))            # exactly what generate.py does with the file
        assert backend.guided and backend.steps == steps and backend.sampler == "euler"
        x = G.sample(backend, cond, uncond, min(steps, 5), 4.0, 0)
        assert x.shape == (1, 4, 32, 32) and torch.isfinite(x).all()
        assert G.to_image(x).size == (32, 32)
    rec = json.loads(DS.read_meta(out / "models" / "student-5-step.safetensors")["distill"])
    assert rec["palette_weight"] == 8.0 and rec["outline_boost"] == 1.0 and rec["target_substeps"] == 4 and rec["pick"] == "clean"
    assert [Path(p).name for p in rec["parents"]] == ["regular.safetensors", "guidance-40-step.safetensors", "student-20-step.safetensors"]
    for g in ("guidance", "s20", "s10", "s5", "s2"):
        gate = json.loads((out / "gates" / g / "gate.json").read_text())
        assert {"binding_bound", "empty_sprites", "colours_per_sprite"} <= set(gate["blocks"][1]) and "flags" in gate
        assert (out / "gates" / g / "bind.png").exists()
    assert (out / "gates" / "ladder" / "stats.json").exists()
    log = (out / "chain.log").read_text()
    assert "s5 pick (clean)" in log and "done" in log
    # a second run trains nothing
    DS.main(["chain", "--teacher", str(world["regular"]), "--out", str(out), "--smoke", "4", *base(world)])
    assert (out / "chain.log").read_text().count("skip guidance-flat (done)") == 1


def test_chain_dry_run_prints_the_recipe(world, capsys):
    assert DS.main(["chain", "--teacher", str(world["regular"]), "--out", str(world["root"] / "none"), "--dry-run", *base(world)]) is None
    text = capsys.readouterr().out
    assert not (world["root"] / "none").exists()
    for want in ("guidance --out", "--steps 10000 --cooldown 0.0", "--student-steps 10 --any-teacher --target-substeps 4 --steps 3000",
                 "--palette-weight 8.0 --outline-boost 1.0 --outline-t-max 1.0 --pick clean --clean-prompts 384",
                 "--student-steps 2 --any-teacher --target-substeps 3 --steps 6000 --cooldown 0.5", "time: about", "disk: about"):
        assert want in text, want


def run_round(world, out, *extra):
    g = world["root"] / "chain" / "models" / "guidance-40-step.safetensors"
    return DS.main(["round", "--teacher", str(g), "--student-steps", "20", "--out", str(out), "--steps", "6", "--eval-every", "2",
                    "--warmup", "2", "--log-every", "1", *base(world), *extra])


def test_resume_is_exact(world, ladder, monkeypatch):
    from safetensors.torch import load_file
    a, b = world["root"] / "round-a", world["root"] / "round-b"
    run_round(world, a)
    real, calls = TM.draw_captions, [0]

    def stop_at_fifth(*args, **kw):
        calls[0] += 1
        if calls[0] == 5:
            raise KeyboardInterrupt
        return real(*args, **kw)
    monkeypatch.setattr(TM, "draw_captions", stop_at_fifth)
    with pytest.raises(SystemExit) as e:
        run_round(world, b)
    assert e.value.code == 130 and (b / "state.pt").exists() and not (b / "ema.safetensors").exists()
    monkeypatch.setattr(TM, "draw_captions", real)
    run_round(world, b)                                             # continues from the eval at step 4
    wa, wb = load_file(a / "ema.safetensors"), load_file(b / "ema.safetensors")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    assert not (b / "state.pt").exists()
    rows = [json.loads(x) for x in open(b / "metrics.jsonl")]
    assert [r["step"] for r in rows if r["kind"] == "eval"] == [0, 2, 4, 6]
    assert {"loss", "grad_norm", "lr", "s_per_step", "eta_min"} <= set(next(r for r in rows if r["kind"] == "train"))
    assert run_round(world, a) == a                                 # a finished run is left alone


def test_settings_change_is_refused(world, ladder, monkeypatch):
    c = world["root"] / "round-c"
    real, calls = TM.draw_captions, [0]

    def stop(*args, **kw):
        calls[0] += 1
        if calls[0] == 4:
            raise KeyboardInterrupt
        return real(*args, **kw)
    monkeypatch.setattr(TM, "draw_captions", stop)
    with pytest.raises(SystemExit):
        run_round(world, c)
    monkeypatch.setattr(TM, "draw_captions", real)
    with pytest.raises(SystemExit, match="different settings"):
        run_round(world, c, "--muon-lr", "0.01")


def test_pick_rule(tmp_path):
    rows = [(0, 0.0500), (2, 0.0420), (4, 0.0400), (6, 0.0403), (8, 0.0450)]
    with open(tmp_path / "metrics.jsonl", "w") as fh:
        for s, v in rows:
            fh.write(json.dumps({"kind": "eval", "step": s, "distill/holdout_design": v, "clean/score": 1 - v}) + "\n")
            fh.write(json.dumps({"kind": "train", "step": s, "loss": 1.0}) + "\n")
    for s in (2, 4, 6):
        (tmp_path / f"ema_{s:06d}.safetensors").touch()
    (tmp_path / "ema.safetensors").touch()
    path, rec = DS.pick_checkpoint(tmp_path)
    assert path.name == "ema_000006.safetensors" and rec["picked_step"] == 6      # 0.0403 ties with 0.0400: the later wins
    path, rec = DS.pick_checkpoint(tmp_path, tie=0.0)
    assert path.name == "ema_000004.safetensors"
    path, rec = DS.pick_checkpoint(tmp_path, by="clean")
    assert path.name == "ema.safetensors" and rec["picked_step"] == 8             # lowest clean/score
    # a cooldown that never beats its start keeps the start
    with open(tmp_path / "metrics.jsonl", "w") as fh:
        for s, v in ((0, 0.03), (2, 0.04), (4, 0.05)):
            fh.write(json.dumps({"kind": "eval", "step": s, "distill/holdout_design": v}) + "\n")
    path, rec = DS.pick_checkpoint(tmp_path, init="start.safetensors")
    assert path.name == "start.safetensors" and rec["picked_step"] == 0


def test_palette_and_outline_terms():
    torch.manual_seed(0)
    x_t = torch.zeros(3, 4, 32, 32)
    x_t[:, 3] = -1
    x_t[:, 3, 8:24, 8:24] = 1
    x_t[:, :3, 8:24, 8:16] = 0.5
    x_t[:, :3, 8:24, 16:24] = -0.5
    sel = torch.tensor([True, True, False])
    assert float(DS.palette_loss(x_t.clone(), x_t, sel).abs().max()) < 1e-5              # zero at the target
    x_s = (x_t + 0.2 * torch.randn_like(x_t)).requires_grad_()
    pal = DS.palette_loss(x_s, x_t, sel)
    own = ((x_s[:, :3] - x_t[:, :3]) ** 2).sum(1)[:, 8:24, 8:24].flatten(1).sum(1)
    assert (pal[:2] <= own[:2] + 1e-4).all() and pal[2] == 0 and pal[0] > 0             # never above the pixel's own error
    pal.sum().backward()
    assert x_s.grad[2].abs().sum() == 0 and x_s.grad[0, 3].abs().sum() == 0             # only selected samples, only RGB
    # a blend of the two palette colours is pulled; a pixel on the other palette colour is not
    y = x_t.clone()
    y[0, :3, 10, 10] = 0.0
    y[0, :3, 12, 12] = -0.5
    p = DS.palette_loss(y, x_t, sel)
    assert abs(float(p[0]) - 3 * 0.25) < 1e-4
    ring = DS.outline_px((x_t[:, 3:4] > 0).float())
    assert int(ring[0].sum()) == 16 * 4 - 4 and ring[0, 0, 8, 8] == 1 and ring[0, 0, 12, 12] == 0


def test_clean_scores_and_binding():
    ref = np.zeros((4, 32, 32, 4), np.uint8)
    ref[:, 6:26, 6:26] = (200, 60, 60, 255)
    ref[:, 6, 6:26, :3] = ref[:, 25, 6:26, :3] = ref[:, 6:26, 6, :3] = ref[:, 6:26, 25, :3] = 20
    same = DS.clean_scores(ref, ref)
    assert same["score"] == 0 and same["colours_vs_ref"] == 1
    noisy = ref.copy()
    rng = np.random.default_rng(0)
    noisy[:, 8:24, 8:24, :3] = rng.integers(0, 255, (4, 16, 16, 3))
    noisy[:, 6, 6:26, :3] = 220                                                     # the top outline is gone
    worse = DS.clean_scores(noisy, ref)
    assert worse["share_colours_20pct_up"] == 1 and worse["outline_damaged"] == 1 and worse["score"] == 2
    sprite = np.zeros((32, 32, 4), np.uint8)
    sprite[4:12, 8:24] = (40, 60, 230, 255)        # a blue hat on top
    sprite[12:28, 8:24] = (40, 200, 60, 255)       # a green body
    assert DS.score_binding(sprite, "green", "blue")[0] and not DS.score_binding(sprite, "blue", "green")[0]
    assert not DS.score_binding(np.zeros((32, 32, 4), np.uint8), "green", "blue")[0]


def test_errors_are_plain(world, ladder, tmp_path):
    with pytest.raises(SystemExit, match="needs a Guidance or Turbo model"):
        DS.main(["round", "--teacher", str(world["regular"]), "--out", str(tmp_path / "x"), *base(world)])
    g = world["root"] / "chain" / "models" / "guidance-40-step.safetensors"
    with pytest.raises(SystemExit, match="already a guidance-distilled model"):
        DS.main(["guidance", "--teacher", str(g), "--out", str(tmp_path / "x"), *base(world)])
    with pytest.raises(SystemExit, match="halves a 10-step one"):
        DS.main(["round", "--teacher", str(g), "--student-steps", "5", "--out", str(tmp_path / "x"), *base(world)])
    with pytest.raises(SystemExit, match="no such file"):
        DS.main(["guidance", "--teacher", str(tmp_path / "missing.safetensors"), "--out", str(tmp_path / "x"), *base(world)])
    with pytest.raises(SystemExit, match="must divide"):
        DS.main(["guidance", "--teacher", str(world["regular"]), "--out", str(tmp_path / "x"), "--data", str(world["data"]),
                 "--device", "cpu", "--batch", "8", "--accum", "3"])
    with pytest.raises(SystemExit, match="--pick clean needs"):
        DS.main(["round", "--teacher", str(g), "--out", str(tmp_path / "x"), "--pick", "clean", *base(world)])
    assert not (tmp_path / "x").exists()


def test_nan_guard(world, tmp_path):
    from safetensors.torch import load_file
    sd = load_file(world["regular"])
    sd["out_conv.weight"] = sd["out_conv.weight"] * float("nan")
    bad = tmp_path / "bad.safetensors"
    SM.save_safetensors(sd, bad, DS.read_meta(world["regular"]))
    with pytest.raises(SystemExit, match="not finite"):
        DS.main(["guidance", "--teacher", str(bad), "--out", str(tmp_path / "run"), "--steps", "4", "--eval-every", "2", *base(world)])
    assert not list((tmp_path / "run").glob("*.safetensors"))


def test_dry_run_and_bench(world, tmp_path, capsys):
    out = tmp_path / "run"
    res = DS.main(["guidance", "--teacher", str(world["regular"]), "--out", str(out), "--dry-run", "--bench", "3", *base(world)])
    assert res["bench_steps"] == 2 and res["s_per_step"] > 0 and not out.exists()
    assert '"inputs": "ok"' in capsys.readouterr().out


def test_guidance_student_starts_as_the_teacher(world):
    """The guidance input's last layer starts at zero: before training, the student is the Regular model."""
    from safetensors.torch import load_file
    a = DS.build_parser().parse_args(["gate", "--teacher", "x", "--student", "y", "--out", "z", *base(world)[:4]])
    w, _ = DS.open_world(a, world["regular"])
    sd = load_file(world["regular"])
    torch.manual_seed(0)
    teacher, student = w.model(sd, False).eval(), w.model(sd, True).eval()
    ids = w.text.ids(["red knight"], DS.D.size_template(32))
    tok, mask, pool = w.text.get(ids)
    x, t = torch.randn(1, 4, 32, 32), torch.tensor([0.6])
    with torch.no_grad():
        assert torch.allclose(teacher(x, t, pool, tok, mask), student(x, t, pool, tok, mask, torch.tensor([4.0])), atol=1e-6)


# --- ONNX -----------------------------------------------------------------------------------------------
def onnx_ready():
    try:
        import ml_dtypes, onnx, onnxruntime, onnxscript  # noqa: F401, E401
        return True
    except ImportError:
        return False


@pytest.mark.skipif(not onnx_ready(), reason="onnx, onnxscript, onnxruntime and ml_dtypes are needed")
@pytest.mark.parametrize("which", ["student-5-step", "regular"])
def test_onnx_export_matches_pytorch(world, ladder, tmp_path, which):
    import onnxruntime as ort
    import export_onnx as X
    src = world["regular"] if which == "regular" else world["root"] / "chain" / "models" / f"{which}.safetensors"
    out = tmp_path / "onnx" / "toy" / ("teacher" if which == "regular" else which)
    rep = X.main([str(src), "--out", str(out), "--device", "cpu", "--provider", "cpu", "--seeds", "2", "--steps", "4"])
    assert rep["exporter"] == "dynamo" and rep["opset"] == [["", 18]] or rep["opset"] == [("", 18)]
    for k in ("fp32", "bf16", "bf16w", "int8_dynamic"):
        assert (out / f"{k}.onnx").exists(), rep
    assert rep["one_forward"]["fp32 (cpu)"]["max_abs"] < 1e-4 and rep["one_forward"]["bf16w (cpu)"]["mean_abs"] < 0.02
    assert "CUDA provider" in rep["one_forward"]["bf16"] and rep["runs_on"]["int8_dynamic"] == ["cpu"]
    assert rep["sampled"]["onnx fp32 (cpu)"]["rgb_mean_diff_255"] < 0.5 and rep["sampled"]["onnx fp32 (cpu)"]["sprites"] == 52
    assert "skipped" in rep["sampled_check"]["variants"]["bf16"]                   # bf16 needs the CUDA provider
    assert (out / "sheets" / "bind.png").exists() and rep["peak_rss_gb"] >= 0
    assert not [s for _, s in SM.onnx_strings(out / "fp32.onnx") if SM.PATH_RE.search(s)], "no source paths in the file"
    # the file in ONNX Runtime against the PyTorch model, on new inputs and another batch size
    model, config, meta, guided = X.load_model(src)
    selfc = which == "regular"
    ex = X.example(config["constructor"], 3, seed=7, guided=guided, selfc=selfc)
    sess = ort.InferenceSession(str(out / "fp32.onnx"), providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    assert names == (["x", "t", "pool", "tokens", "mask", "sc"] if selfc else ["x", "t", "pool", "tokens", "mask", "w"])
    got = sess.run(None, {n: v.numpy() for n, v in zip(names, ex)})[0]
    with torch.no_grad():
        want = X.forward(model, list(ex), selfc).numpy()
    assert np.abs(got - want).max() < 1e-4
    # generate.py's ONNX backend runs the file and draws what its PyTorch backend draws
    onnx_backend = G.OnnxBackend(out / "fp32.onnx", torch.device("cpu"))
    torch_backend = G.TorchBackend(src, torch.device("cpu"))
    assert onnx_backend.guided == torch_backend.guided and onnx_backend.self_cond == selfc
    if which != "regular":
        assert onnx_backend.steps == 5
    cond, uncond = conditioning()
    a = G.sample(onnx_backend, cond, uncond, 4, 4.0, 3, "euler")
    b = G.sample(torch_backend, cond, uncond, 4, 4.0, 3, "euler")
    assert (a - b).abs().max() < 1e-3


@pytest.mark.skipif(not onnx_ready(), reason="onnx, onnxscript, onnxruntime and ml_dtypes are needed")
def test_onnx_dry_run_and_default_folder(world, ladder, tmp_path, capsys, monkeypatch):
    import export_onnx as X
    monkeypatch.chdir(tmp_path)
    src = world["root"] / "chain" / "models" / "student-2-step.safetensors"
    assert X.main([str(src), "--dry-run", "--device", "cpu"]) is None
    plan = json.loads(capsys.readouterr().out)
    assert plan["out"] == "onnx/toy-run/student-2-step" and plan["inputs"][-1] == "w" and not (tmp_path / "onnx").exists()
    rep = X.main([str(src), "--skip-sampling", "--variants", "fp32", "bf16w", "--device", "cpu", "--provider", "cpu"])
    assert sorted(p.name for p in (tmp_path / "onnx/toy-run/student-2-step").glob("*.onnx")) == ["bf16w.onnx", "fp32.onnx"]
    assert "sampled" not in rep


# ---- after a train_model.py run: teacher file, bf16 copies, the ladder and ONNX from the new trainer's outputs ----
def test_release_from_a_train_model_run(world, tmp_path, monkeypatch):
    """train_model.py saves ema_<step>/ema2_<step>.safetensors and metrics.jsonl; release_model.py makes the teacher
    (one save or the mean of several, refusing saves before --min-step) and bf16 copies; distill.py's ladder runs
    from that teacher with the run's own splits; every file loads in generate.py."""
    import release_model as R
    monkeypatch.setattr(TC, "load_encoder", lambda device: ToyEncoder())
    run = tmp_path / "run"
    TM.main(["--data", str(world["data"]), "--config", CONFIG, "--out", str(run), "--device", "cpu", "--preset", "manual",
             "--batch", "8", "--steps", "6", "--warmup", "1", "--cooldown-from", "2", "--cooldown-floor", "0.1",
             "--ema", "0.9", "--ema2", "0.99", "--save-every", "2", "--eval-every", "2", "--no-sheets", "--prompts", "none"])
    assert [json.loads(x)["step"] for x in open(run / "metrics.jsonl")] == [2, 4, 6]
    rel = tmp_path / "pytorch" / "toy-1224"
    files = [run / f"ema_{s:06d}.safetensors" for s in (2, 4, 6)]
    with pytest.raises(SystemExit):                                   # a save before the decay start is refused
        R.main(["teacher", *map(str, files), "--release", "toy-1224", "--min-step", "4", "--out", str(rel / "t.safetensors")])
    with pytest.raises(SystemExit):                                   # so is a file from another kind of model
        R.main(["teacher", str(files[2]), str(world["regular"]), "--release", "toy-1224", "--out", str(rel / "t.safetensors")])
    t = R.main(["teacher", *map(str, files[1:]), "--release", "toy-1224", "--min-step", "2", "--out", str(rel / "teacher.safetensors")])
    meta = DS.read_meta(t)
    assert meta["checkpoint"] == "toy-1224" and meta["averaged_steps"] == "4,6" and meta["step"] == "4"
    assert meta["model_kind"] == "teacher" and meta["config"] == CONFIG and meta["run"] == "run" and "mean" in meta["note"]
    assert not SM.personal(json.dumps(meta), deny=[]), "no paths in metadata"
    from safetensors.torch import load_file
    a4, a6, avg = load_file(str(files[1])), load_file(str(files[2])), load_file(str(t))
    assert all(torch.allclose(avg[k], ((a4[k].double() + a6[k].double()) / 2).to(a4[k].dtype)) for k in avg)
    one = R.main(["teacher", str(run / "ema2_000006.safetensors"), "--release", "toy-1224", "--out", str(tmp_path / "one.safetensors")])
    assert DS.read_meta(one)["averaged_steps"] == "6"
    # the ladder from the averaged teacher, with the run's held-out split
    out = tmp_path / "chain"
    DS.main(["chain", "--teacher", str(t), "--out", str(out), "--smoke", "4", "--splits", str(run / "splits.json"),
             "--release", "toy-1224", "--no-gates", *base(world)])
    names = ["guidance-40-step", "student-20-step", "student-10-step", "student-5-step", "student-2-step"]
    for n in names:
        m = DS.read_meta(out / "models" / f"{n}.safetensors")
        assert m["checkpoint"] == "toy-1224" and m["guidance_distilled"] == "true"
    rec = json.loads(DS.read_meta(out / "models" / "student-10-step.safetensors")["distill"])
    assert Path(rec["teacher"]).name == "guidance-40-step.safetensors"          # s10 targets the 40-step guidance model
    rec = json.loads(DS.read_meta(out / "models" / "student-5-step.safetensors")["distill"])
    assert Path(rec["teacher"]).name == "student-20-step.safetensors"           # s5 targets s20 (never s10)
    # bf16 copies of the release files: Linear / Conv2d in bf16, the rest fp32, generate.py loads them
    import shutil
    for n in names:
        shutil.copy(out / "models" / f"{n}.safetensors", rel / f"{n}.safetensors")
    done = R.main(["bf16", *sorted(map(str, rel.glob("*.safetensors"))), "--out", str(rel / "bf16")])
    assert len(done) == 6
    cond, uncond = conditioning()
    for f in done:
        sd, m = load_file(str(f)), DS.read_meta(f)
        assert m["dtype"] == "bf16" and {v.dtype for v in sd.values()} == {torch.bfloat16, torch.float32}
        assert all(v.dtype == torch.float32 for k, v in sd.items() if "norm" in k)
        backend = G.TorchBackend(f, torch.device("cpu"))
        x = G.sample(backend, cond, uncond, 2, 4.0, 0, "euler")
        assert torch.isfinite(x).all()
    with pytest.raises(SystemExit):
        R.main(["bf16", str(done[0]), "--out", str(tmp_path / "again")])          # already bf16


@pytest.mark.skipif(not onnx_ready(), reason="onnx, onnxscript, onnxruntime and ml_dtypes are needed")
def test_onnx_export_of_a_release_teacher(world, tmp_path, monkeypatch):
    """export_onnx.py on a teacher made by release_model.py from train_model.py saves: default folder from the release."""
    import export_onnx as X
    import release_model as R
    monkeypatch.setattr(TC, "load_encoder", lambda device: ToyEncoder())
    run = tmp_path / "run"
    TM.main(["--data", str(world["data"]), "--config", CONFIG, "--out", str(run), "--device", "cpu", "--preset", "manual",
             "--batch", "8", "--steps", "2", "--warmup", "1", "--ema", "0.9", "--save-every", "1", "--eval-every", "100",
             "--no-sheets", "--prompts", "none"])
    t = R.main(["teacher", str(run / "ema_000002.safetensors"), "--release", "toy-1224",
                "--out", str(tmp_path / "pytorch/toy-1224/teacher.safetensors")])
    monkeypatch.chdir(tmp_path)
    rep = X.main([str(t), "--device", "cpu", "--provider", "cpu", "--skip-sampling", "--variants", "fp32", "int8_dynamic"])
    assert (tmp_path / "onnx/toy-1224/teacher/fp32.onnx").exists() and rep["one_forward"]["fp32 (cpu)"]["max_abs"] < 1e-4
