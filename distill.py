"""Distil a Solstice Regular model into a Guidance model and few-step Turbo models.

    # the whole d62-1211 ladder: Regular -> Guidance 40 -> Turbo 20 -> 10 -> 5 -> 2 (see docs/fine-tuning.md)
    python distill.py chain --teacher runs/my-model/ema.safetensors --data my-sprites --splits runs/my-model/splits.json \\
        --out runs/my-distill --compile
    python distill.py chain ... --dry-run            # check the inputs, print every command, time and disk estimates

    # or stage by stage
    python distill.py guidance --teacher REGULAR.safetensors --data DATA --out runs/g-flat --steps 10000 --eval-every 2000
    python distill.py pick runs/g-flat                                  # prints the checkpoint to continue from
    python distill.py round --teacher GUIDANCE.safetensors --student-steps 20 --data DATA --out runs/s20
    python distill.py gate --teacher GUIDANCE.safetensors:40 --student runs/s20/ema.safetensors:20 --data DATA --out runs/gate-s20
    python distill.py sheet --block A.safetensors:40 B.safetensors:20 ... --data DATA --out runs/ladder

    # use a result
    python generate.py runs/my-distill/models/student-5-step.safetensors --prompt "red potion bottle" --output p.png

Inputs. --teacher is a Regular model as .safetensors (a released one, or ema.safetensors from train_model.py), or
for `round` a Guidance or Turbo model made here. --data is the data the Regular model was trained on, read exactly as
train_model.py reads it (a folder of captioned 32x32 PNGs, or a pack), and --cache its text cache (default
<data>/text_cache; strings it lacks are added before the first step). For a sprite folder pass the base run's
splits.json as --splits (or the same --split-seed and --holdout), so the held-out designs are the ones the Regular
model never saw. The model's config is named in the teacher's metadata (or give --config).

Stage 1, `guidance`. The student is the teacher plus a guidance-scale input w (an embedding of w added to the
conditioning; its last layer starts at zero, so the student starts as the teacher). With w ~ U(1, 7), t ~ U(0, 1)
and z_t = (1 - t) x0 + t noise it learns

    target(z_t, t, w) = v_u + w (v_c - v_u)   for t <= 0.75     (the Regular model's guidance interval)
                        v_c                   for t >  0.75

so one forward per step gives the guided velocity. A self-conditioning teacher is run twice per target: a first
pass gives its clean-sprite estimate, the second pass gets it as input. Students run without that feedback.

Stage 2, `round` (progressive distillation, Salimans & Ho 2022, in rectified-flow form). A student with N steps
uses the grid t_i = i / N. For t = t_i and d = 1 / N the teacher integrates z_t from t to t - d in
--target-substeps Euler (or Heun) substeps and lands on z''; one student Euler step must land there too:

    v* = (z_t - z'') / d,     loss = weighted MSE |v_S - v*|^2      (the Regular model's outline weights)

--init starts the student from another checkpoint instead of the teacher (a cooldown from a flat run's pick, or
the previous student). Two optional terms keep a few-step student clean (used for the 5-step model):
  --palette-weight L   on the last step (t <= --palette-t-max): L x the squared distance from each of the student's
                       pixels, where the target is opaque, to the nearest colour the teacher's target uses in that
                       sprite. Zero at the teacher's output and never above the pixel's own error.
  --outline-boost B    extra RGB weight B on the target's outline pixels for t <= --outline-t-max.

Checkpoints and picking. Every --eval-every steps the EMA student is scored on held-out designs (the
`holdout_design` split) and on the same number of training sprites: the unweighted distillation loss on fixed
sprites, noise, t and w. With --clean-prompts it also draws held-out prompts with the student and with a reference
from the same noise and scores how cleanly the student draws (palette growth, outline damage: clean/score, lower
is better). Each eval saves ema_<step>.safetensors; best.safetensors follows --pick (loss, or clean); `pick`
applies the release rule afterwards: lowest held-out loss, gaps under 0.0005 are ties, the latest tied step wins.

Outputs in --out: config.json, metrics.jsonl (one line per log step and per eval), ema_<step>.safetensors,
best.safetensors, ema.safetensors (the end of the run), pick.json, and state.pt for --resume. Every .safetensors
carries the metadata generate.py reads, so it loads as a Guidance or Turbo model.

Dependencies: torch safetensors numpy pillow (the same as train_model.py); transformers only when the text cache
has to be built or topped up.
"""
import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# python puts the *real* folder of a symlinked script on sys.path; keep the visible one, so the sibling modules
# resolve inside a Hugging Face cache snapshot (files there are symlinks into blobs/)
import os as _os
import sys as _sys
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import solstice_hub
import solstice_metadata as SM

import solstice_data as D               # sprites, captions, held-out splits (shared with train_model.py)
import solstice_textcache as TC         # the text cache and its encoder
import train_model as TM                # caption draws, Muon, EMA: the base trainer's own

ROOT = Path(__file__).absolute().parent
W_LO, W_HI = 1.0, 7.0
INTERVAL = 0.75                         # guidance is applied for t <= INTERVAL
TIE = 0.0005                            # `pick`: held-out losses closer than this are ties
FLOOR = 1e-5 / 3e-4                     # the cosine cooldown ends at this share of the rate
GUIDANCE_STEPS = 40                     # a Guidance model's default sampling steps
OOM = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError


def die(msg):
    raise SystemExit(f"error: {msg}")


# --- checkpoints ------------------------------------------------------------------------------------
def read_meta(path):
    from safetensors import safe_open
    path = solstice_hub.checkpoint(path)
    if not path.is_file():
        die(f"{path}: no such file")
    if path.suffix != ".safetensors":
        die(f"{path}: expected a .safetensors model")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return f.metadata() or {}


def read_ckpt(path):
    """-> (state dict, metadata, distill record or {}). The record is {} for a Regular model."""
    from safetensors.torch import load_file
    meta = read_meta(path)
    rec = {}
    if meta.get("guidance_distilled") == "true":
        try:
            rec = json.loads(meta.get("distill") or "{}")
        except ValueError:
            rec = {}
        rec.setdefault("stage", "cfg")
        rec.setdefault("steps", int(meta.get("sampling_steps", GUIDANCE_STEPS)))
    return load_file(str(solstice_hub.checkpoint(path))), meta, rec


def resolve_config(name, override=""):
    """(config dict, the name stored in checkpoint metadata). `name` comes from a checkpoint's metadata."""
    name = override or name
    if not name:
        die("the teacher names no config in its metadata: give --config (e.g. configs/d62-1224.json)")
    path = Path(name) if Path(name).is_file() else ROOT / name
    if not path.is_file():
        die(f"model config {name} not found (as given or next to this script): give --config")
    path = path.absolute()
    stored = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
    return json.loads(path.read_text()), stored


def lineage(meta, path):
    """A short name for a parent checkpoint in the distill record: never a full path."""
    return SM.short_path(str(path)) if Path(str(path)).is_absolute() else str(path)


def save_model(module, path, world, record, meta_base, picked=None):
    """EMA weights as .safetensors with the metadata generate.py reads (Guidance / Turbo model)."""
    sd = {k: v.detach().float().cpu().contiguous() for k, v in module.state_dict().items()}
    ctor = world.config["constructor"]
    steps = record.get("steps") or GUIDANCE_STEPS
    native = {"architecture": "SolsticeGenerator", "guidance_distilled": "true", "pred": ctor.get("pred", "v"),
              "weights": "ema", "model_kind": "guidance" if record["stage"] == "cfg" else "student",
              "self_cond": ("true (input zeros: students run without self-conditioning feedback)"
                            if ctor.get("self_cond") else "false"),
              "distill": json.dumps(record | {"steps": steps}), "sampling_steps": str(steps), "sampler": "euler",
              "config": world.config_name, "picked": picked}
    native.update({k: v for k, v in meta_base.items() if v})
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    SM.save_safetensors(sd, tmp, SM.checkpoint_metadata(native, release=meta_base.get("checkpoint")))
    tmp.replace(path)


def set_picked(src, dst, picked):
    """Copy a checkpoint to `dst` with its `picked` note (how it was chosen)."""
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    header, _ = SM.read_header(dst)
    meta = dict(header.get("__metadata__") or {})
    meta["picked"] = picked
    SM.write_metadata(dst, meta)
    SM.finalize_safetensors(dst)


# --- text: the cache, plus live encoding for prompts it does not hold ---------------------------------
class Texts:
    """Strings -> ids -> (tokens, mask, pool). Ids below len(cache) are the text cache's rows; strings the cache
    does not hold are encoded once with the text encoder, kept in memory, and get the ids after them (export_onnx.py
    runs with no cache at all). Training looks its captions up in the cache directly, which is strict."""

    def __init__(self, cache, device, tokens=64):
        self.cache, self.device = cache, device
        self.base = len(cache.strings) if cache is not None else 0
        self.L = cache.L if cache is not None else tokens
        self.extra, self.tok, self.mask, self.pool = {}, [], [], []

    def _has(self, w):
        return (self.cache is not None and w in self.cache.where) or w in self.extra

    def _encode(self, strings):
        print(f"encoding {len(strings)} prompts with the text encoder", flush=True)
        enc = TC.load_encoder(self.device)
        for i in range(0, len(strings), 32):
            part = strings[i:i + 32]
            hidden, length, pool = enc(part)
            mask = torch.arange(hidden.shape[1])[None] < length[:, None]
            for j, s in enumerate(part):
                self.extra[s] = len(self.tok)
                self.tok.append(hidden[j].float().clone())
                self.mask.append(mask[j].clone())
                self.pool.append(pool[j].float().clone())
        del enc
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def ids(self, strings, template=""):
        if isinstance(template, str):
            template = [template] * len(strings)
        want = [(t + s) if s else s for s, t in zip(strings, template)]
        miss = [w for w in dict.fromkeys(want) if not self._has(w)]
        if self.cache is None and not self.extra:
            miss = [""] + [w for w in miss if w]       # id 0 is the empty (unconditional) prompt
        if miss:
            self._encode(miss)
        cw = self.cache.where if self.cache is not None else {}
        return torch.tensor([cw[w] if w in cw else self.base + self.extra[w] for w in want], dtype=torch.long)

    def get(self, ids):
        ids = ids.cpu()
        if self.cache is not None and bool((ids < self.base).all()):
            return self.cache.get(ids)
        if self.cache is None or bool((ids >= self.base).all()):
            j = (ids - self.base).tolist()
            return (torch.stack([self.tok[k] for k in j]).to(self.device), torch.stack([self.mask[k] for k in j]).to(self.device),
                    torch.stack([self.pool[k] for k in j]).to(self.device))
        parts = [self.get(ids[k:k + 1]) for k in range(len(ids))]
        return tuple(torch.cat([p[i] for p in parts]) for i in range(3))


# --- world: data, text and models of one base model ----------------------------------------------------
class World:
    def __init__(self, a, config, config_name, device, need_data=True):
        self.a, self.config, self.config_name, self.device = a, config, config_name, device
        self.bf16 = device.type == "cuda" and getattr(a, "precision", "bf16") == "bf16"
        ctor = config["constructor"]
        if ctor.get("channels", 4) != 4:
            die("distillation is written for 4-channel RGBA models")
        self.records, self.pack, self.cache, self.info = [], None, None, {}
        if need_data:
            if not a.data:
                die("--data is required")
            self.records, self.pack, self.info = D.load_data(a.data, device, a.split_seed, a.holdout)
            if a.splits:        # the base run's own split (train_model.py writes <out>/splits.json for a sprite folder)
                table = json.loads(Path(a.splits).read_text())
                lost = [r.get("file") for r in self.records if r.get("file") not in table]
                if lost:
                    die(f"--splits {a.splits} does not list {len(lost)} of the sprites, e.g. {lost[:3]}")
                for r in self.records:
                    r["split"] = table[r["file"]]
            a.cache = a.cache or str(Path(a.data) / "text_cache")
            need = D.all_strings(self.records, gate_prompts())
            if getattr(a, "p_reorder", 0) > 0:
                need += D.variant_strings(self.records, D.load_variants(a.data, a.reorder_variants))
            # every caption form and gate prompt: a missing cache is built, missing strings are added, else nothing loads
            TC.ensure_cache(a.cache, need, device, build=not a.no_cache_build)
            self.cache = TC.TextCache(a.cache, device, mmap=not a.cache_in_ram)
            if (ctor["text_dim"], ctor["text_tokens"]) != (self.cache.D, self.cache.L):
                die(f"the text cache is {self.cache.L} x {self.cache.D}, the model config wants "
                    f"{ctor['text_tokens']} x {ctor['text_dim']}")
        self.text = Texts(self.cache, device, ctor["text_tokens"])
        self.train = [r for r in self.records if r["split"] == "train"]
        self.held = [r for r in self.records if r["split"] == "holdout_design"]
        rng = np.random.default_rng(0)
        if self.train:      # the trainer's fixed training-eval sample, cut to the held-out set's size
            seen = [self.train[i] for i in rng.choice(len(self.train), min(2048, len(self.train)), replace=False)]
            self.seen = seen[:len(self.held)] if self.held else seen[:256]
        else:
            self.seen = []
        got, self.design_rows = set(), []
        for r in self.held:
            if r["design"] not in got:
                got.add(r["design"])
                self.design_rows.append(r)
        self.design_rows = self.design_rows[:24]

    def autocast(self):
        return torch.autocast(self.device.type, torch.bfloat16, enabled=self.bf16)

    def model(self, sd, guided):
        from model import SolsticeGenerator
        m = SolsticeGenerator(**dict(self.config["constructor"], guidance=guided)).to(self.device)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if unexpected or not all(k.startswith("w_mlp.") for k in missing):
            die(f"the weights do not fit the model config {self.config_name}: missing {missing[:4]}, unexpected {unexpected[:4]}")
        return m

    def load(self, path):
        sd, meta, rec = read_ckpt(path)
        if meta.get("config") and Path(meta["config"]).name != Path(self.config_name).name:
            die(f"{path} was made with config {meta['config']}, not {self.config_name}")
        return self.model(sd, bool(rec)).eval().requires_grad_(False), rec

    def x0(self, ns):
        return self.pack.batch(torch.tensor(ns, device=self.device))

    def tmpl(self, recs):
        return [D.size_template(r.get("native", 32)) for r in recs]


def open_world(a, teacher_path, need_data=True):
    meta = read_meta(teacher_path)
    config, name = resolve_config(meta.get("config"), getattr(a, "config", ""))
    return World(a, config, name, pick_device(a), need_data), meta


def pick_device(a):
    name = getattr(a, "device", "auto")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        die("CUDA was requested but is not available to PyTorch")
    return torch.device(name)


# --- sampling ---------------------------------------------------------------------------------------
def is_self_cond(model):
    return getattr(model, "self_cond", False) or getattr(getattr(model, "_orig_mod", None), "self_cond", False)


def velocity(world, model, guided, cond, uncond, w):
    """vel(x, t) for one batch at a scalar t. guided: a distilled model (one forward, w as an input); otherwise
    classifier-free guidance on t <= INTERVAL (two forwards), and a self-conditioning Regular model gets the previous
    evaluation's clean-sprite estimate, as generate.py feeds it."""
    tok, mask, pool = cond
    wv = torch.full((len(tok),), float(w), device=tok.device)
    sc = [None]
    selfc = not guided and is_self_cond(model)

    def vel(x, t):
        tt = torch.full((len(x),), t, device=x.device)
        kw = {"sc": sc[0]} if selfc else {}
        with world.autocast():
            if guided:
                return model(x, tt, pool, tok, mask, wv).float()
            vc = model(x, tt, pool, tok, mask, **kw).float()
            if w == 1.0 or t > INTERVAL + 1e-5:
                v = vc
            else:
                vu = model(x, tt, uncond[2], uncond[0], uncond[1], **kw).float()
                v = vu + w * (vc - vu)
        if selfc:
            sc[0] = (x - t * v).clamp(-1, 1)
        return v
    return vel


@torch.no_grad()
def integrate(vel, x, steps, sampler="euler"):
    """t = 1 -> 0 on a uniform grid. euler: `steps` evaluations. heun: 2 * steps - 1 (Euler last step)."""
    sched = torch.linspace(1, 0, steps + 1).tolist()
    for i in range(steps):
        t0, t1 = sched[i], sched[i + 1]
        v = vel(x, t0)
        if sampler == "heun" and i < steps - 1:
            v = 0.5 * (v + vel(x + (t1 - t0) * v, t1))
        x = x + (t1 - t0) * v
    return x


def forwards(guided, steps, sampler):
    """Model forwards per sprite."""
    ts = [1 - i / steps for i in range(steps)]
    if sampler == "heun":
        ts += [1 - (i + 1) / steps for i in range(steps - 1)]
    return len(ts) if guided else sum(2 if t <= INTERVAL + 1e-5 else 1 for t in ts)


def split_spec(spec):
    """FILE:STEPS[:SAMPLER[:W]] -> (file, steps or None, sampler, w or None)."""
    parts = str(spec).split(":")
    if len(parts) > 1 and not parts[1].isdigit():      # no step count given (or a drive letter)
        return spec, None, "euler", None
    return (parts[0], int(parts[1]) if len(parts) > 1 else None, parts[2] if len(parts) > 2 and parts[2] else "euler",
            float(parts[3]) if len(parts) > 3 else None)


class Block:
    """One checkpoint with its sampler: a column group of a sheet, or a reference. Spec: FILE:STEPS[:SAMPLER[:W]]."""

    def __init__(self, world, spec, w=4.0):
        self.path, steps, self.sampler, bw = split_spec(spec)
        self.w = w if bw is None else bw
        self.model, self.rec = world.load(self.path)
        self.guided = bool(self.rec)
        self.steps = steps or (self.rec.get("steps") or GUIDANCE_STEPS if self.guided else GUIDANCE_STEPS)
        p = Path(self.path)
        name = p.parent.name + ("" if p.stem == "ema" else f"@{p.stem}") if p.stem in ("ema", "best") else p.stem
        self.forwards = forwards(self.guided, self.steps, self.sampler)
        self.label = f"{name}  {self.steps} {self.sampler}  {'w' if self.guided else 'cfg'} {self.w:g}  ({self.forwards} fwd)"


@torch.no_grad()
def draw_raw(world, model, guided, w, ids, seed, steps, sampler="euler", bs=128):
    """Raw samples [len(ids), 4, 32, 32]: one noise draw for all of `ids` from `seed`, integrated `bs` at a time."""
    g = torch.Generator(device=world.device).manual_seed(seed)
    x = torch.randn((len(ids), 4, 32, 32), generator=g, device=world.device)
    out = []
    for s in range(0, len(ids), bs):
        part = ids[s:s + bs]
        vel = velocity(world, model, guided, world.text.get(part), world.text.get(torch.zeros_like(part)), w)
        out.append(integrate(vel, x[s:s + bs], steps, sampler))
    return torch.cat(out)


def draw(world, model, guided, w, ids, seed, steps, sampler="euler", bs=128):
    """draw_raw as uint8 RGBA [len(ids), 32, 32, 4]."""
    return D.decode(draw_raw(world, model, guided, w, ids, seed, steps, sampler, bs))


def draw_block(world, b, ids, seeds, seed0=900):
    return np.concatenate([draw(world, b.model, b.guided, b.w, ids, seed0 + s, b.steps, b.sampler) for s in range(seeds)])


# --- cleanliness scores (a student's sprites against a reference drawn from the same prompts and noise) -----
N4 = ((0, 1), (0, -1), (1, 0), (-1, 0))
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _shift(a, dy, dx, fill=0):
    out = np.full_like(a, fill)
    ys, yd = (slice(dy, None), slice(None, -dy or None)) if dy >= 0 else (slice(None, dy), slice(-dy, None))
    xs, xd = (slice(dx, None), slice(None, -dx or None)) if dx >= 0 else (slice(None, dx), slice(-dx, None))
    out[..., ys, xs] = a[..., yd, xd]
    return out


def n_colours(x):
    """Distinct 4-bit colours among a sprite's opaque pixels."""
    m = x[..., 3] > 127
    q = (x[..., :3][m] >> 4).astype(np.int32)
    return len(np.unique(q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2])) if len(q) else 0


def outline(x):
    """(coverage, breaks, outline colours per 10 outline px) of one sprite's dark outline."""
    m = x[..., 3] > 127
    if not m.any():
        return 0.0, 0.0, 0.0
    luma = x[..., :3].astype(np.float32) @ LUMA
    inner_all = np.logical_and.reduce([_shift(m, dy, dx) for dy, dx in N4])
    b = m & ~inner_all
    inner = m & ~b
    ref = np.zeros_like(luma)
    for dy, dx in N4:     # the brightest interior 4-neighbour: the fill an edge pixel borders
        ref = np.maximum(ref, np.where(_shift(inner, dy, dx), _shift(luma, dy, dx), 0))
    dark = b & (((luma < 0.7 * ref) & (ref > 0)) | (luma < 50))
    nb = max(int(b.sum()), 1)
    cnt = sum(_shift(dark, dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
    breaks = (b & ~dark & (cnt >= 2)).sum() / nb
    if dark.any():
        q = (x[..., :3][dark] >> 4).astype(np.int32)
        ocol = len(np.unique(q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2])) / dark.sum() * 10
    else:
        ocol = 0.0
    return float(dark.sum() / nb), float(breaks), float(ocol)


def clean_scores(student, reference):
    """Mean scores over index-aligned uint8 RGBA arrays [N, 32, 32, 4] (same prompt and noise per index).
      colours_vs_ref          distinct 4-bit colours per sprite / the reference's (> 1: soft, muddy shading)
      share_colours_20pct_up  share of sprites with more than 1.2x the reference's colours
      outline_damaged         share whose outline loses > 3 points of coverage, gains breaks on > 1% of the edge,
                              or gains > 1.3x the outline colours
      score                   outline_damaged + share_colours_20pct_up (what --pick clean minimises)"""
    cs = np.array([n_colours(x) for x in student], np.float64)
    cr = np.array([n_colours(x) for x in reference], np.float64)
    os_ = np.array([outline(x) for x in student])
    or_ = np.array([outline(x) for x in reference])
    cov = (or_[:, 0] - os_[:, 0]) > 0.03
    brk = (os_[:, 1] - or_[:, 1]) > 0.01
    ocl = os_[:, 2] > 1.3 * np.maximum(or_[:, 2], 1e-3)
    out = {"colours_vs_ref": float(np.mean(cs / np.maximum(cr, 1))),
           "share_colours_20pct_up": float(np.mean(cs > 1.2 * np.maximum(cr, 1))),
           "outline_damaged": float(np.mean(cov | brk | ocl)),
           "outline_breaks_up": float(np.mean(brk)), "outline_colours_up": float(np.mean(ocl)),
           "coverage_drop": float(np.mean(cov)), "n": int(len(cs))}
    out["score"] = out["outline_damaged"] + out["share_colours_20pct_up"]
    return out


def clean_records(held, k):
    """k held-out-design records for the cleanliness evals: one sprite per design first, then the designs' other
    sprites. -> (records, distinct designs among them)"""
    firsts, rest, seen = [], [], set()
    for r in held:
        (rest if r["design"] in seen else firsts).append(r)
        seen.add(r["design"])
    recs = (firsts + rest)[:k]
    return recs, len({r["design"] for r in recs})


# --- distillation targets ----------------------------------------------------------------------------
def cfg_target(world, teacher, zt, t, w, cond, uncond):
    """The teacher's guided velocity with the guidance interval baked in. t, w: [B]. A self-conditioning teacher is
    run as it samples: a first pass with no estimate gives x0_hat, the second pass gets it (both prompts share it)."""
    tok, mask, pool = cond
    on = (t <= INTERVAL)[:, None, None, None]

    def guided(kw):
        with world.autocast():
            vc = teacher(zt, t, pool, tok, mask, **kw).float()
            vu = teacher(zt, t, uncond[2], uncond[0], uncond[1], **kw).float()
        return torch.where(on, vu + w[:, None, None, None] * (vc - vu), vc)
    if not is_self_cond(teacher):
        return guided({})
    v0 = guided({"sc": torch.zeros_like(zt)})
    est = (zt - t[:, None, None, None] * v0).clamp(-1, 1)
    return guided({"sc": est})


def step_target(world, teacher, zt, t, d, w, cond, solver="euler", sub=2):
    """v* = (z_t - z'') / d, where z'' is the guided teacher's solve from t to t - d in `sub` substeps."""
    tok, mask, pool = cond

    def vel(z, tt):
        with world.autocast():
            return teacher(z, tt, pool, tok, mask, w).float()
    h, z = d / sub, zt
    for k in range(sub):
        ta = t - k * h
        tb = (ta - h).clamp(min=0)
        v = vel(z, ta)
        if solver == "heun":
            v2 = vel(z - h * v, tb)
            v = torch.where((tb <= 1e-6)[:, None, None, None], v, 0.5 * (v + v2))      # Euler endpoint at t = 0
        z = z - h * v
    return (zt - z) / d


def outline_px(fg):
    """[B, 1, H, W] 0/1 opaque mask -> the opaque pixels with a transparent or off-canvas 4-neighbour."""
    p = F.pad(fg, (1, 1, 1, 1))
    inner = p[:, :, :-2, 1:-1] * p[:, :, 2:, 1:-1] * p[:, :, 1:-1, :-2] * p[:, :, 1:-1, 2:]
    return fg * (1 - inner)


def palette_loss(x_s, x_t, sel):
    """Off-palette distance per sample, [B]: over the teacher target's opaque pixels p, the sum of
    min_k |rgb_s(p) - rgb_t(k)|^2 with k over the same sprite's opaque target pixels (its palette, no clustering).
    x_s (student, with gradient) and x_t (teacher) are x0 estimates [B, 4, 32, 32]; samples outside `sel` give 0.
    k = p is always a candidate, so this is <= the pixel's own squared error and 0 at the target."""
    out = x_s.new_zeros(len(x_s))
    if not sel.any():
        return out
    s = x_s[sel, :3].flatten(2).transpose(1, 2)                      # [M, 1024, 3]
    c = x_t[sel, :3].flatten(2).transpose(1, 2)
    fg = x_t[sel, 3].flatten(1) > 0                                  # [M, 1024]
    d = (s.square().sum(-1)[:, :, None] + c.square().sum(-1)[:, None, :] - 2 * s @ c.transpose(1, 2)).clamp(min=0)
    d = d.masked_fill(~fg[:, None, :], 1e4).amin(2)                  # nearest colour among the opaque target pixels
    out[sel] = torch.where(fg, d, torch.zeros_like(d)).sum(1)
    return out


class Task:
    """What a stage trains on: how t is drawn and what the target is."""

    def __init__(self, world, kind, teacher, n=0, solver="euler", sub=2):
        self.world, self.kind, self.teacher, self.n, self.solver, self.sub = world, kind, teacher, n, solver, sub

    def draw_t(self, b, device, g=None):
        if self.kind == "cfg":
            return torch.rand(b, device=device, generator=g).clamp(1e-4, 1.0)
        return torch.randint(1, self.n + 1, (b,), device=device, generator=g).float() / self.n

    @torch.no_grad()
    def target(self, zt, t, w, cond, uncond):
        if self.kind == "cfg":
            return cfg_target(self.world, self.teacher, zt, t, w, cond, uncond)
        return step_target(self.world, self.teacher, zt, t, 1.0 / self.n, w, cond, self.solver, self.sub)


@torch.no_grad()
def distill_loss(task, student, world, recs, seed=1234, bs=256):
    """Student against the teacher's target on fixed sprites, noise, t and w: unweighted MSE, mean and by t.
    The noise is drawn per batch, so losses compare only between runs with the same `bs`."""
    dev = world.device
    if not recs:
        return float("nan"), []
    g = torch.Generator(device=dev).manual_seed(seed)
    strings = [D.prompt(r["row"], r["cell"]) for r in recs]
    tot, ts = [], []
    for s in range(0, len(recs), bs):
        part = recs[s:s + bs]
        ids = world.text.ids(strings[s:s + bs], world.tmpl(part))
        cond, uncond = world.text.get(ids), world.text.get(torch.zeros_like(ids))
        x0 = world.x0([r["n"] for r in part])
        eps = torch.randn(x0.shape, device=dev, generator=g)
        t = task.draw_t(len(part), dev, g)
        w = W_LO + (W_HI - W_LO) * torch.rand(len(part), device=dev, generator=g)
        zt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
        tgt = task.target(zt, t, w, cond, uncond)
        with world.autocast():
            v = student(zt, t, cond[2], cond[0], cond[1], w).float()
        tot.append(((v - tgt) ** 2).flatten(1).mean(1))
        ts.append(t)
    tot, ts = torch.cat(tot), torch.cat(ts)
    edges = torch.linspace(0, 1, 6, device=dev)
    by_t = [float(tot[(ts > a) & (ts <= b)].mean()) for a, b in zip(edges[:-1], edges[1:]) if ((ts > a) & (ts <= b)).any()]
    return float(tot.mean()), [round(x, 6) for x in by_t]


# --- training ---------------------------------------------------------------------------------------
def lr_factor(step, total, warmup, cooldown):
    """Linear warmup, flat, then a cosine over the last `cooldown` share of the run down to 1/30 of the rate."""
    if step < warmup:
        return (step + 1) / warmup
    start = int(total * (1 - cooldown))
    if step < start:
        return 1.0
    f = (step - start) / max(1, total - start)
    return FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * f))


# Peak GPU memory (GB) of one training step by micro-batch, measured on the d62 model in bf16 (docs/fine-tuning.md):
# without torch.compile about 2.5 + 0.23 per sprite (32.0 at 128, 17.3 at 64, 9.9 at 32), with it about 2.5 + 0.124
# per sprite (34.2 at 256, 18.5 at 128, 10.5 at 64). Used only to choose the starting micro-batch; a step that still
# runs out of memory halves it.
GB_FIXED, GB_PER_SPRITE = 2.5, {False: 0.23, True: 0.124}


def auto_accum(batch, device, params_m, compiled=False):
    """The fewest micro-batches per step that should fit the free GPU memory (scaled by model size from d62)."""
    if device.type != "cuda":
        return max(1, batch // 16) if batch % 16 == 0 else 1
    free = torch.cuda.mem_get_info(device)[0] / 2**30
    scale = max(0.25, params_m / 61.6)
    accum = 1
    while batch % (accum * 2) == 0 and batch // accum > 8 and \
            GB_FIXED + GB_PER_SPRITE[bool(compiled)] * scale * (batch // accum) > 0.92 * free:
        accum *= 2
    return accum


def validate_fit(a):
    if a.steps < 1:
        die("--steps must be positive")
    if a.batch < 1:
        die("--batch must be positive")
    if a.accum and a.batch % a.accum:
        die(f"--batch {a.batch} must divide by --accum {a.accum}")
    if not 0 <= a.cooldown <= 1:
        die("--cooldown is a share of the run, 0 to 1")
    if a.eval_every < 1:
        die("--eval-every must be positive")
    if a.cmd == "round":
        if a.student_steps < 1:
            die("--student-steps must be positive")
        if a.target_substeps < 1:
            die("--target-substeps must be positive")
        if a.pick == "clean" and not a.clean_prompts:
            die("--pick clean needs cleanliness evals: set --clean-prompts (e.g. 384)")
    if not 0 <= a.p_row + a.p_short + a.p_reorder <= 1:
        die("--p-row + --p-short + --p-reorder must be at most 1")


def plan(a, world, n_param):
    """Numbers for --dry-run and the start-of-run summary."""
    evals = a.steps // a.eval_every + 1
    file_mb = n_param * 4 / 2**20
    return {"steps": a.steps, "evals": evals, "checkpoint_mb": round(file_mb), "state_mb": round(file_mb * 3.2),
            "disk_gb": round((file_mb * (evals + 2) + file_mb * 3.2) / 1024, 2)}


def fit(a):
    validate_fit(a)
    torch.manual_seed(a.seed)
    sd, meta, rec = read_ckpt(a.teacher)
    stage = "cfg" if a.cmd == "guidance" else "round"
    if stage == "cfg" and rec and not a.bench:
        die("guidance: --teacher is already a guidance-distilled model; give the Regular model")
    if stage == "round" and not a.bench:
        if not rec:
            die("round needs a Guidance or Turbo model as --teacher (run `guidance` on the Regular model first)")
        if rec["steps"] not in (0, 2 * a.student_steps) and not a.any_teacher:
            die(f"the teacher is a {rec['steps']}-step model; a {a.student_steps}-step student halves a "
                f"{2 * a.student_steps}-step one (pass --any-teacher with --target-substeps to distil it anyway)")
    world, _ = open_world(a, a.teacher)
    torch.manual_seed(a.seed)       # again: building a text cache above may have drawn from the generator
    dev = world.device
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if not world.train:
        die(f"{a.data}: no records with split \"train\"")
    if not world.held:
        print("warning: the pack has no holdout_design records; evals use training sprites only and `pick` cannot "
              "tell overfitting from progress", flush=True)
    t_guided = bool(rec) or (a.bench and stage == "round")
    teacher = world.model(sd, t_guided).eval().requires_grad_(False)
    model = world.model(sd, True).train()
    if a.init:
        isd, imeta, irec = read_ckpt(a.init)
        missing, unexpected = model.load_state_dict(isd, strict=False)
        if unexpected or not all(k.startswith("w_mlp.") for k in missing):
            die(f"--init {a.init} does not fit the model config")
        print(f"student starts from {Path(a.init).name}", flush=True)
    n_param = sum(p.numel() for p in model.parameters())
    if not a.accum:
        a.accum = auto_accum(a.batch, dev, n_param / 1e6, a.compile)
        print(f"micro-batch {a.batch // a.accum} ({a.accum} per step of {a.batch})", flush=True)
    n_steps = a.student_steps if stage == "round" else 0
    task = Task(world, stage, torch.compile(teacher) if a.compile else teacher, n_steps, a.target_solver, a.target_substeps)
    out = Path(a.out)
    parents = list(rec.get("parents", [])) + [lineage(meta, a.teacher)]
    record = {"stage": stage, "steps": n_steps, "teacher": lineage(meta, a.teacher), "w_range": [W_LO, W_HI],
              "interval": INTERVAL, "target_solver": a.target_solver, "target_substeps": a.target_substeps,
              "train_steps": a.steps, "batch": a.batch, "muon_lr": a.muon_lr, "adamw_lr": a.adamw_lr, "parents": parents,
              "p_short": a.p_short, "p_row": a.p_row, "p_empty": a.p_empty, "p_reorder": a.p_reorder}
    if stage == "round":
        if not a.palette_t_max:
            a.palette_t_max = 1.0 / a.student_steps      # the last step: its x0 is the image
        record |= {"init": lineage({}, a.init) if a.init else "", "palette_weight": a.palette_weight,
                   "palette_t_max": a.palette_t_max, "outline_boost": a.outline_boost, "outline_t_max": a.outline_t_max,
                   "pick": a.pick}
    meta_base = {"checkpoint": a.release or meta.get("checkpoint") or meta.get("run")}
    pl = plan(a, world, n_param)
    print(f"{out.name}: {a.cmd} from {Path(a.teacher).name}; student "
          f"{'continuous t' if stage == 'cfg' else str(a.student_steps) + ' steps'}; target {a.target_solver} x"
          f"{a.target_substeps if stage == 'round' else 1}; {n_param / 1e6:.2f}M params; {len(world.train)} train sprites, "
          f"{len(world.held)} held-out; {pl['steps']} steps, {pl['evals']} evals, about {pl['disk_gb']} GB of checkpoints",
          flush=True)

    ema = TM.make_ema(model, a.ema)
    ema.module.eval()
    mu = TM.muon_params(model)
    mu_ids = {id(p) for p in mu}
    opt_m = TM.Muon(mu, lr=a.muon_lr)
    opt_a = torch.optim.AdamW([p for p in model.parameters() if id(p) not in mu_ids], lr=a.adamw_lr,
                              betas=(0.9, 0.95), weight_decay=0.01)
    fwd = torch.compile(model) if a.compile else model
    train = world.train
    tr_n = torch.tensor([r["n"] for r in train])
    tr_t = world.tmpl(train)
    variants = D.load_variants(a.data, a.reorder_variants) if a.p_reorder > 0 else {}
    caps = TM.caption_ids(train, world.cache, tr_t, a.p_short, a.p_reorder, variants)     # strict: fails before step 0
    tr_flip = torch.tensor([D.flip_ok(r, a.flip) for r in train])
    tr_weight = TM.sample_weights(train, a)
    held, seen = world.held, world.seen
    rgb_only = torch.tensor([1.0, 1.0, 1.0, 0.0], device=dev)[None, :, None, None]

    clean = None
    if a.clean_prompts and held and not a.bench and not a.dry_run:
        crecs, n_designs = clean_records(held, a.clean_prompts)
        cids = world.text.ids([D.prompt(r["row"], r["cell"]) for r in crecs], world.tmpl(crecs))
        st_steps = a.student_steps if stage == "round" else GUIDANCE_STEPS
        ref_spec = a.clean_ref or f"{a.teacher}:{2 * st_steps if stage == 'round' else GUIDANCE_STEPS}"
        ref_block = Block(world, ref_spec)
        ref = draw_block(world, ref_block, cids, a.clean_seeds)
        del ref_block
        clean = (cids, st_steps, ref)
        print(f"cleanliness evals: {len(cids)} prompts ({n_designs} held-out designs) x {a.clean_seeds} seeds against "
              f"{Path(split_spec(ref_spec)[0]).name}", flush=True)
        baselines = {}
        for spec in a.clean_also:
            b = Block(world, spec)
            baselines[b.label] = clean_scores(draw_block(world, b, cids, a.clean_seeds), ref)
            print(json.dumps({"clean_baseline": b.label} | baselines[b.label]), flush=True)
            del b
        if baselines:
            out.mkdir(parents=True, exist_ok=True)
            (out / "clean_baselines.json").write_text(json.dumps(baselines, indent=1))

    if a.dry_run:
        print(json.dumps({"dry_run": True, "inputs": "ok", "micro_batch": a.batch // a.accum} | pl), flush=True)
        if not a.bench:
            ref_s = REF_RATE.get(("cfg" if stage == "cfg" else f"round{a.target_substeps}"), None)
            if ref_s:
                print(f"time, from the reference rate {ref_s:.2f} s/step ({REF_GPU}, batch 256): about "
                      f"{a.steps * ref_s * a.batch / 256 / 3600:.1f} h plus evals. Add --bench 20 to time this machine.",
                      flush=True)
            return None

    g = torch.Generator().manual_seed(a.seed)
    log, best, start = [], None, 0
    state_path = out / "state.pt"
    key = {k: v for k, v in record.items()} | {"seed": a.seed, "ema": a.ema, "warmup": a.warmup, "cooldown": a.cooldown,
                                                "eval_every": a.eval_every}
    if not a.bench:
        out.mkdir(parents=True, exist_ok=True)
        if state_path.exists() and not a.restart:
            st = torch.load(state_path, map_location="cpu", weights_only=False)
            if st["key"] != key:
                diff = sorted(k for k in key if st["key"].get(k) != key[k])
                die(f"{out} holds a run with different settings ({', '.join(diff)}): use a new --out, or --restart to "
                    f"start this one again from step 0")
            model.load_state_dict(st["model"])
            ema.load_state_dict(st["ema"])
            opt_m.load_state_dict(st["opt_m"])
            opt_a.load_state_dict(st["opt_a"])
            g.set_state(st["g"])
            torch.set_rng_state(st["rng_cpu"])
            if dev.type == "cuda" and st.get("rng_cuda") is not None:
                torch.cuda.set_rng_state(st["rng_cuda"], dev)
            log, best, start = st["log"], st["best"], st["step"]
            print(f"resuming at step {start} of {a.steps}", flush=True)
        elif (out / "ema.safetensors").exists() and not a.restart:
            print(f"{out} already holds a finished run (ema.safetensors); --restart runs it again", flush=True)
            return out
        (out / "config.json").write_text(json.dumps({"distill": record, "cli": {k: v for k, v in vars(a).items() if k != "func"},
                                                     "model_config": world.config_name}, indent=1))
    metrics = None if a.bench else open(out / "metrics.jsonl", "a")

    def write(row):
        if metrics:
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()

    def save_state(step):
        tmp = state_path.with_name("state.pt.tmp")
        torch.save({"step": step, "key": key, "model": model.state_dict(), "ema": ema.state_dict(),
                    "opt_m": opt_m.state_dict(), "opt_a": opt_a.state_dict(), "g": g.get_state(),
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                    "log": log, "best": best}, tmp)
        tmp.replace(state_path)

    pick_key = "clean/score" if (stage == "round" and a.pick == "clean") else "distill/holdout_design"
    total = min(a.steps, a.bench) if a.bench else a.steps
    t0, t_train, n_train, eval_s = time.time(), 0.0, 0, 0.0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    step = start
    try:
        for step in range(start, total + 1):
            if not a.bench and (step % a.eval_every == 0 or step == a.steps) and not (log and log[-1]["step"] == step):
                te = time.time()
                m = {"kind": "eval", "step": step, "time_min": round((time.time() - t0) / 60, 2)}
                stu = ema.module if step > 0 else model
                stu.eval()
                m["distill/holdout_design"], m["distill/holdout_design_by_t"] = distill_loss(task, stu, world, held, bs=a.eval_batch)
                m["distill/train"], m["distill/train_by_t"] = distill_loss(task, stu, world, seen, bs=a.eval_batch)
                if not held:
                    m["distill/holdout_design"] = m["distill/train"]
                if clean is not None:
                    cids, st_steps, ref = clean
                    imgs = [draw(world, stu, True, 4.0, cids, 900 + s, st_steps) for s in range(a.clean_seeds)]
                    m.update({f"clean/{k}": v for k, v in clean_scores(np.concatenate(imgs), ref).items()})
                model.train()
                if not math.isfinite(m["distill/holdout_design"]):
                    die(f"the held-out distillation loss is not finite at step {step}; nothing was saved for this step. "
                        f"Lower --muon-lr / --adamw-lr, or check the teacher")
                if step > 0:
                    name = "ema.safetensors" if step == a.steps else f"ema_{step:06d}.safetensors"
                    save_model(ema.module, out / name, world, record | {"at_step": step}, meta_base)
                    if best is None or m[pick_key] < best[0]:
                        best = (m[pick_key], step)
                        save_model(ema.module, out / "best.safetensors", world, record | {"at_step": step}, meta_base,
                                   picked=f"{step} of {a.steps}, lowest " + ("cleanliness score" if pick_key == "clean/score"
                                                                             else "held-out distillation loss"))
                m["best_step"] = best[1] if best else 0
                eval_s = time.time() - te
                print(json.dumps(m), flush=True)
                log.append(m)
                write(m)
                if step > 0 and step < a.steps:
                    save_state(step)
            if step == total:
                break
            ts = time.time()
            f = lr_factor(step, a.steps, a.warmup, a.cooldown)
            for gr in opt_m.param_groups:
                gr["lr"] = a.muon_lr * f
            for gr in opt_a.param_groups:
                gr["lr"] = a.adamw_lr * f
            if tr_weight is None:
                pick = torch.randint(len(train), (a.batch,), generator=g)
            else:
                pick = torch.multinomial(tr_weight, a.batch, replacement=True, generator=g)
            sid, flip, _ = TM.draw_captions(caps, pick, g, a.p_row, a.p_short, a.p_empty, tr_flip[pick], a.p_reorder)
            flip = flip.to(dev)                                   # a mirrored sprite has its mirrored caption
            x0 = world.pack.batch(tr_n[pick].to(dev), flip)
            cond, uncond = world.cache.get(sid), world.cache.get(torch.zeros_like(sid))
            t = task.draw_t(a.batch, dev)
            w = W_LO + (W_HI - W_LO) * torch.rand(a.batch, device=dev)
            tb = t[:, None, None, None]
            zt = (1 - tb) * x0 + tb * torch.randn_like(x0)
            cw = D.channel_weights(x0)
            while True:                                           # an out-of-memory step is retried in smaller micro-batches
                try:
                    opt_m.zero_grad(set_to_none=True)
                    opt_a.zero_grad(set_to_none=True)
                    loss, pal_log = 0.0, 0.0
                    for p in torch.arange(a.batch, device=dev).chunk(a.accum):       # teacher and student per micro-batch
                        tgt = task.target(zt[p], t[p], w[p], [c[p] for c in cond], [c[p] for c in uncond])
                        with world.autocast():
                            v = fwd(zt[p], t[p], cond[2][p], cond[0][p], cond[1][p], w[p])
                        v, cwp = v.float(), cw[p]
                        if stage == "round" and (a.outline_boost or a.palette_weight):
                            x_t = zt[p] - tb[p] * tgt             # the teacher's x0 for this step (the image at the last step)
                            if a.outline_boost:
                                on = (t[p] <= a.outline_t_max + 1e-6).float()[:, None, None, None]
                                cwp = cwp + a.outline_boost * on * outline_px((x_t[:, 3:4] > 0).float()) * rgb_only
                        l = (cwp * (v - tgt) ** 2).mean()
                        if stage == "round" and a.palette_weight:
                            sel = t[p] <= a.palette_t_max + 1e-6
                            pal = palette_loss(zt[p] - tb[p] * v, x_t, sel) / t[p] ** 2      # velocity units, as the main loss
                            pal = a.palette_weight * pal.sum() / v.numel()
                            l, pal_log = l + pal, pal_log + pal.detach() / a.accum
                        l = l / a.accum
                        l.backward()
                        loss = loss + l.detach()
                    break
                except OOM:
                    if a.accum >= a.batch or a.batch % (a.accum * 2):
                        die(f"out of GPU memory at micro-batch {a.batch // a.accum}; lower --batch or free the GPU")
                    a.accum *= 2
                    tgt = v = l = loss = None
                    torch.cuda.empty_cache()
                    print(f"out of GPU memory: retrying the step with micro-batch {a.batch // a.accum}", flush=True)
            if not math.isfinite(float(loss)):
                die(f"the loss is not finite at step {step} (the last state.pt and checkpoints are from before it). "
                    f"Lower --muon-lr / --adamw-lr, or resume with --resume after changing nothing to retry")
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_m.step()
            opt_a.step()
            ema.update_parameters(model)
            if step > start or a.bench < 0:                       # the first step (compile, warm-up) is left out of the rate
                t_train, n_train = t_train + time.time() - ts, n_train + 1
            if step % a.log_every == 0 or a.bench:
                rate = t_train / max(n_train, 1)
                left = (a.steps - step - 1) * rate
                evals_left = sum(1 for s in range(step + 1, a.steps + 1) if s % a.eval_every == 0 or s == a.steps)
                eta = (left + evals_left * eval_s) / 60
                row = {"kind": "train", "step": step, "loss": float(loss), "palette": float(pal_log), "grad_norm": float(gn),
                       "lr": round(f, 5), "s_per_step": round(rate, 4), "eta_min": round(eta, 1)}
                mem = f" mem {torch.cuda.max_memory_allocated(dev) / 2**30:.1f}G" if dev.type == "cuda" else ""
                print(f"step {step}/{a.steps} loss {row['loss']:.5f} pal {row['palette']:.5f} gn {row['grad_norm']:.3f} "
                      f"lr {f:.3f} {rate:.2f} s/step eta {eta:.0f} min{mem}", flush=True)
                write(row)
    except KeyboardInterrupt:
        if not a.bench:
            at = log[-1]["step"] if log and state_path.exists() else 0
            print(f"interrupted at step {step}: run the same command to resume from step {at} (the last eval)", flush=True)
        raise SystemExit(130)
    if a.bench:
        rate = t_train / max(n_train, 1)
        res = {"bench_steps": n_train, "s_per_step": round(rate, 3), "micro_batch": a.batch // a.accum,
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2) if dev.type == "cuda" else None,
               "train_hours": round(a.steps * rate / 3600, 2)}
        print(json.dumps(res), flush=True)
        return res
    metrics.close()
    (out / "pick.json").write_text(json.dumps({
        "rule": ("best.safetensors = the evaluated EMA with the lowest " +
                 ("clean/score (outline_damaged + share_colours_20pct_up)" if pick_key == "clean/score"
                  else "held-out-design distillation loss") + "; ema.safetensors = the end of the run"),
        "picked_step": best[1], "end_step": a.steps,
        "per_checkpoint": [{"step": m["step"], "holdout_design": m["distill/holdout_design"], "train": m["distill/train"]}
                           | {k: v for k, v in m.items() if k.startswith("clean/")} for m in log]}, indent=1))
    state_path.unlink(missing_ok=True)
    print(f"done: {out}/ema.safetensors (end), best.safetensors (step {best[1]}); `python distill.py pick {out}` "
          f"applies the tie rule", flush=True)
    return out


# --- picking ----------------------------------------------------------------------------------------
def eval_rows(run):
    rows = {}
    f = Path(run) / "metrics.jsonl"
    if not f.is_file():
        die(f"{run}: no metrics.jsonl (not a distill.py run folder?)")
    for line in open(f):
        if line.strip():
            m = json.loads(line)
            if m.get("kind") == "eval":
                rows[m["step"]] = m          # a resumed run may list a step twice: the last one counts
    return [rows[s] for s in sorted(rows)]


def pick_checkpoint(run, init="", by="loss", tie=TIE):
    """The release rule. by loss: candidates are the evals with a saved checkpoint (and, with `init`, the step-0 eval,
    which maps to `init`: a cooldown that never beats its start keeps the start); the lowest held-out distillation
    loss wins, gaps under `tie` are ties, and among ties the latest step wins. by clean: the lowest clean/score,
    the earliest step among exact ties. -> (path, record)"""
    run = Path(run)
    key = "clean/score" if by == "clean" else "distill/holdout_design"
    rows = eval_rows(run)
    last = max(m["step"] for m in rows)
    cands = []
    for m in rows:
        s = m["step"]
        if key not in m:
            continue
        if s == 0:
            if init and by == "loss":
                cands.append((s, m[key], Path(init)))
        elif s == last and (run / "ema.safetensors").exists():
            cands.append((s, m[key], run / "ema.safetensors"))
        elif (run / f"ema_{s:06d}.safetensors").exists():
            cands.append((s, m[key], run / f"ema_{s:06d}.safetensors"))
    if not cands:
        die(f"{run}: no evaluated checkpoints to pick from" + (" (no clean/score: run with --clean-prompts)" if by == "clean" else ""))
    lo = min(v for _, v, _ in cands)
    if by == "clean":
        s, v, path = min((c for c in cands if c[1] <= lo), key=lambda c: c[0])
    else:
        s, v, path = max((c for c in cands if c[1] <= lo + tie), key=lambda c: c[0])
    how = "lowest cleanliness score" if by == "clean" else "lowest held-out distillation loss"
    return path, {"picked_step": s, "picked_value": v, "lowest": lo, "by": by, "tie": tie if by == "loss" else 0.0,
                  "end_step": last, "init": SM.short_path(str(init)) if init else "", "picked_file": path.name,
                  "picked": f"{s} of {last}, {how}" if s else f"the start ({how}; no later checkpoint beat it)",
                  "per_checkpoint": [(x, y) for x, y, _ in cands]}


def pick(a):
    path, rec = pick_checkpoint(a.run, a.init, a.by, a.tie)
    if a.copy_to:
        set_picked(path, a.copy_to, rec["picked"])
        Path(a.copy_to).with_suffix(".pick.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1), file=sys.stderr)
    print(path)
    return path


# --- gate and sheets ------------------------------------------------------------------------------------
COLOURS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "grey", "gold",
           "silver", "teal"]
PAIRS = [  # creature, object, place, colour A (creature), colour B (object)
    ("slime", "hat", "on its head", "green", "blue"), ("crab", "hat", "on its head", "red", "purple"),
    ("frog", "crown", "on its head", "green", "red"), ("mushroom", "star", "on top", "red", "yellow"),
    ("cat", "hat", "on its head", "orange", "blue"), ("ghost", "crown", "on its head", "blue", "yellow"),
    ("bear", "bow", "on its head", "purple", "yellow"), ("chicken", "helmet", "on its head", "yellow", "green"),
]
ACCEPT = ["a mudcrab with a purple X on its head", "a mudcrab with a purple hat on its head",
          "a skeleton holding a green sword", "a knight with a red shield", "a white cat with a black hat",
          "a black cat with a white hat", "a purple potion bottle with a gold cork",
          "a gold potion bottle with a purple cork", "a red crab", "a purple X"]


def pair_prompts():
    """Two-colour binding prompts in both colour orders: (prompt, creature colour, object colour)."""
    out = []
    for cr, ob, pl, a, b in PAIRS:
        out.append((f"a {a} {cr} with a {b} {ob} {pl}", a, b))
        out.append((f"a {b} {cr} with a {a} {ob} {pl}", b, a))
    return out


def gate_prompts():
    return [p for p, _, _ in pair_prompts()] + list(ACCEPT)


def colour_class(rgb):
    """rgb uint8 [..., 3] -> class index into COLOURS (-1 = unclassified)."""
    x = rgb.astype(np.float32) / 255
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    m = d > 1e-6
    hr = ((g - b) / np.maximum(d, 1e-6)) % 6
    hg = (b - r) / np.maximum(d, 1e-6) + 2
    hb = (r - g) / np.maximum(d, 1e-6) + 4
    h = np.where(mx == r, hr, np.where(mx == g, hg, hb)) * 60
    h = np.where(m, h, 0)
    out = np.full(mx.shape, -1)
    chrom = (s > 0.3) & (mx > 0.25)
    name = COLOURS.index
    out[chrom & ((h < 15) | (h >= 340))] = name("red")
    out[chrom & (h >= 15) & (h < 40)] = name("orange")
    out[chrom & (h >= 40) & (h < 70)] = name("yellow")
    out[chrom & (h >= 70) & (h < 165)] = name("green")
    out[chrom & (h >= 165) & (h < 255)] = name("blue")
    out[chrom & (h >= 255) & (h < 300)] = name("purple")
    out[chrom & (h >= 300) & (h < 340)] = name("pink")
    out[chrom & (h >= 10) & (h < 45) & (mx < 0.6)] = name("brown")
    return out


def score_binding(rgba, a, b):
    """rgba [32, 32, 4] uint8, a = the creature's colour, b = the object's (drawn on top). Bound: the top third of
    the sprite's opaque box holds more b than a, the rest more a than b. -> (bound, a share, b share)"""
    op = rgba[..., 3] > 0
    if op.sum() < 8:
        return False, 0.0, 0.0
    ys = np.where(op.any(1))[0]
    top, bot = ys.min(), ys.max()
    cut = top + max(1, (bot - top + 1) // 3)
    cls = colour_class(rgba[..., :3])
    ia, ib = COLOURS.index(a), COLOURS.index(b)

    def share(region, i):
        n = (op & region).sum()
        return ((cls == i) & op & region).sum() / max(n, 1)
    rows = np.arange(32)[:, None] < cut
    upper, lower = np.broadcast_to(rows, op.shape), np.broadcast_to(~rows, op.shape)
    ok = share(upper, ib) > share(upper, ia) and share(lower, ia) > share(lower, ib) and share(upper, ib) > 0.05
    full = np.ones_like(op)
    return bool(ok), float(share(full, ia)), float(share(full, ib))


def prompt_groups(world, groups=None):
    """Fixed prompt sets: name -> (strings, templates, seed base, original sprite n or None)."""
    t32 = D.size_template(32)
    out = {}
    if world.design_rows:
        design = [D.prompt(r["row"], r["cell"]) for r in world.design_rows]
        out["heldout"] = (design, world.tmpl(world.design_rows), 0, [r["n"] for r in world.design_rows])
    out["bind"] = ([p for p, _, _ in pair_prompts()], t32, 100, None)
    out["accept"] = (list(ACCEPT), t32, 200, None)
    return {k: v for k, v in out.items() if not groups or k in groups}


def sprite_stats(raw, imgs):
    """raw [P, S, 4, 32, 32] float model output, imgs [P, S, 32, 32, 4] uint8. Means over sprites."""
    P, S = imgs.shape[:2]
    flat = imgs.reshape(P * S, 32, 32, 4)
    cols = [len(np.unique(x[x[..., 3] > 0][:, :3], axis=0)) for x in flat]
    cols5 = [len(np.unique(x[x[..., 3] > 0][:, :3] >> 3, axis=0)) for x in flat]
    f = imgs.astype(np.float32) / 255
    op = imgs[..., 3] > 0
    d_px, d_mask = [], []
    for i in range(S):
        for j in range(i + 1, S):
            d_px.append(np.abs(f[:, i] - f[:, j]).mean())
            inter, union = (op[:, i] & op[:, j]).sum((1, 2)), (op[:, i] | op[:, j]).sum((1, 2))
            d_mask.append((1 - inter / np.maximum(union, 1)).mean())
    a = raw[:, :, 3]
    return {"sprites": P * S, "colours_per_sprite": float(np.mean(cols)), "colours_per_sprite_5bit": float(np.mean(cols5)),
            "opaque_px": float(op.sum((2, 3)).mean()), "empty_sprites": int((op.sum((2, 3)) < 8).sum()),
            "seed_diversity_pixels": float(np.mean(d_px)) if d_px else 0.0,
            "seed_diversity_silhouette": float(np.mean(d_mask)) if d_mask else 0.0,
            "alpha_soft_share": float((a.abs() < 0.5).float().mean()), "alpha_abs_mean": float(a.abs().clamp(max=1).mean())}


def compose(blocks_png, labels, left=None, gap=14, head=20):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()
    parts = ([left] if left is not None else []) + blocks_png
    W = sum(p.width for p in parts) + gap * (len(parts) - 1)
    canvas = Image.new("RGB", (W, head + parts[0].height), (255, 255, 255))
    pen, x = ImageDraw.Draw(canvas), 0
    for p, lab in zip(parts, (["original"] if left is not None else []) + labels):
        canvas.paste(p, (x, head))
        pen.text((x + 2, 2), lab, fill=(0, 0, 0), font=font)
        x += p.width + gap
    return canvas


@torch.no_grad()
def sheets(world, blocks, out, seeds=8, scale=4, groups=None):
    """Writes OUT/{group}.png (+ .txt with the prompts, one per row) and returns per-block statistics. Every block
    draws the same prompts from the same noise (seed base + seed index)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stats = [{"label": b.label, "forwards": b.forwards} for b in blocks]
    raws, imgs_all = [[] for _ in blocks], [[] for _ in blocks]
    for name, (strings, tmpl, seed0, orig) in prompt_groups(world, groups).items():
        ids = world.text.ids(strings, tmpl)
        pngs = []
        for bi, b in enumerate(blocks):
            raw = torch.stack([draw_raw(world, b.model, b.guided, b.w, ids, seed0 + s, b.steps, b.sampler, bs=len(ids))
                               for s in range(seeds)], 1)                                     # [P, S, 4, 32, 32]
            img = np.stack([D.decode(raw[:, s]) for s in range(seeds)], 1)                    # [P, S, 32, 32, 4]
            raws[bi].append(raw.cpu())
            imgs_all[bi].append(img)
            pngs.append(TM.grid([img[p, s] for p in range(len(strings)) for s in range(seeds)], seeds, scale=scale))
            if name == "bind":
                pp = pair_prompts()
                sc = [score_binding(img[p, s], a, c) for p, (_, a, c) in enumerate(pp) for s in range(seeds)]
                stats[bi]["binding_bound"] = float(np.mean([x[0] for x in sc]))
                stats[bi]["binding_object_colour_present"] = float(np.mean([x[2] > 0.05 for x in sc]))
        left = None
        if orig is not None:
            left = TM.grid([D.decode(world.x0([n]))[0] for n in orig], 1, scale=scale)
        compose(pngs, [b.label for b in blocks], left).save(out / f"{name}.png")
        (out / f"{name}.txt").write_text("columns: " + " | ".join((["original"] if orig else []) + [b.label for b in blocks])
                                         + f"\n{seeds} seeds per block, seed {seed0}..{seed0 + seeds - 1}\n"
                                         + "\n".join(f"{i:2d} {s}" for i, s in enumerate(strings)) + "\n")
    for bi in range(len(blocks)):
        stats[bi].update(sprite_stats(torch.cat(raws[bi]), np.concatenate(imgs_all[bi])))
    return stats


def gate_flags(tea, stu, max_empty_extra=0.01, max_binding_drop=0.10):
    """Plain checks of a student against its teacher on the gate sheets; a flag is a reason to look, not a verdict."""
    flags = []
    extra = stu["empty_sprites"] - tea["empty_sprites"]
    if extra > max(1, max_empty_extra * stu["sprites"]):
        flags.append(f"empty sprites: student {stu['empty_sprites']} of {stu['sprites']}, teacher {tea['empty_sprites']}")
    if "binding_bound" in stu and stu["binding_bound"] < tea["binding_bound"] - max_binding_drop:
        flags.append(f"colour binding: student {stu['binding_bound']:.3f}, teacher {tea['binding_bound']:.3f}")
    return flags


def gate(a):
    """Teacher and student side by side on the fixed prompts and noise: sheets to judge by eye, plus the binding
    score, empty-sprite count and the student's distillation loss on held-out designs and training sprites."""
    world, _ = open_world(a, split_spec(a.teacher)[0])
    blocks = [Block(world, a.teacher, a.w), Block(world, a.student, a.w)] + [Block(world, s, a.w) for s in a.extra]
    out = Path(a.out)
    res = {"blocks": sheets(world, blocks, out, a.seeds, a.scale)}
    tea, stu = blocks[0], blocks[1]
    if stu.rec and world.held:      # the student's own training objective against this teacher
        rec = stu.rec
        task = Task(world, rec["stage"], tea.model, rec["steps"] if rec["stage"] == "round" else 0,
                    rec.get("target_solver", "euler"), rec.get("target_substeps", 2))
        if rec["stage"] == "round" and not tea.guided:
            res["distill_loss"] = None      # a round's target needs a guided teacher
        else:
            res["distill_loss"] = {"holdout_design": distill_loss(task, stu.model, world, world.held),
                                   "train": distill_loss(task, stu.model, world, world.seen),
                                   "teacher_as_student_holdout": distill_loss(task, tea.model, world, world.held)
                                   if tea.guided else None}
    res["flags"] = gate_flags(res["blocks"][0], res["blocks"][1], a.max_empty_extra, a.max_binding_drop)
    res["ok"] = not res["flags"]
    (out / "gate.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    for f in res["flags"]:
        print(f"gate flag: {f}", flush=True)
    return res


def sheet(a):
    world, _ = open_world(a, split_spec(a.block[0])[0])
    blocks = [Block(world, s, a.w) for s in a.block]
    stats = sheets(world, blocks, a.out, a.seeds, a.scale, a.groups)
    (Path(a.out) / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    return stats


# --- the ladder ---------------------------------------------------------------------------------------
# The d62-1211 recipe (docs/fine-tuning.md). Every stage: batch 256, EMA 0.999, w ~ U(1, 7), the base run's caption mix.
REF_GPU = "RTX PRO 5000 Blackwell 48 GB, torch.compile, micro-batch 128"
REF_RATE = {"cfg": 1.00, "round2": 0.89, "round4": 1.03, "round3": 0.93}        # s/step in the d62-1211 release run
REF_GATE_MIN = 12


def ladder(scale=1.0, smoke=0):
    """The stages of the d62-1211 ladder as (name, command, settings). Step counts scale with `scale`; `smoke` > 0
    runs every stage for that many steps with small evals (a plumbing test, not a model)."""
    def n(x):
        return smoke if smoke else max(2, int(round(x * scale)))

    def ev(x, steps):
        return max(1, min(steps, smoke // 2 if smoke else int(round(x * scale))))
    wr, wc = (2, 1) if smoke else (200, 100)
    cl = dict(clean_prompts=16, clean_seeds=1) if smoke else dict(clean_prompts=384, clean_seeds=2)
    g_flat, g_cd, r_flat, r_cd, s5, s2 = n(10000), n(10000), n(3000), n(2000), n(4000), n(6000)
    st = []
    st.append(("guidance-flat", "guidance", dict(teacher="@regular", steps=g_flat, cooldown=0.0, warmup=wr, eval_every=ev(2000, g_flat))))
    st.append(("guidance", "guidance", dict(teacher="@regular", init="@pick:guidance-flat", steps=g_cd, cooldown=1.0, warmup=wc,
                                            eval_every=ev(1000, g_cd), result="guidance-40-step", pick_init="@pick:guidance-flat",
                                            gate=("@regular:40", 40))))
    st.append(("s20-flat", "round", dict(teacher="@guidance-40-step", student_steps=20, steps=r_flat, cooldown=0.0, warmup=wr,
                                         eval_every=ev(500, r_flat))))
    st.append(("s20", "round", dict(teacher="@guidance-40-step", init="@pick:s20-flat", student_steps=20, steps=r_cd, cooldown=1.0,
                                    warmup=wc, eval_every=ev(500, r_cd), result="student-20-step", pick_init="@pick:s20-flat",
                                    gate=("@guidance-40-step:40", 20))))
    st.append(("s10-flat", "round", dict(teacher="@guidance-40-step", init="@student-20-step", student_steps=10, any_teacher=True,
                                         target_substeps=4, steps=r_flat, cooldown=0.0, warmup=wr, eval_every=ev(500, r_flat))))
    st.append(("s10", "round", dict(teacher="@guidance-40-step", init="@pick:s10-flat", student_steps=10, any_teacher=True,
                                    target_substeps=4, steps=r_cd, cooldown=1.0, warmup=wc, eval_every=ev(500, r_cd),
                                    result="student-10-step", pick_init="@pick:s10-flat", gate=("@guidance-40-step:40", 10))))
    st.append(("s5", "round", dict(teacher="@student-20-step", init="@student-10-step", student_steps=5, any_teacher=True,
                                   target_substeps=4, steps=s5, cooldown=0.5, warmup=wr, eval_every=ev(500, s5),
                                   palette_weight=8.0, outline_boost=1.0, outline_t_max=1.0, pick="clean",
                                   clean_ref="@regular:40", clean_also=["@student-10-step:10", "@student-20-step:20"],
                                   result="student-5-step", gate=("@student-20-step:20", 5), **cl)))
    st.append(("s2", "round", dict(teacher="@student-5-step", init="@student-5-step", student_steps=2, any_teacher=True,
                                   target_substeps=3, steps=s2, cooldown=0.5, warmup=wr, eval_every=ev(500, s2),
                                   result="student-2-step", gate=("@student-5-step:5", 2))))
    return st


FLAG_ORDER = ("teacher", "init", "student_steps", "any_teacher", "target_substeps", "steps", "cooldown", "warmup", "eval_every",
              "palette_weight", "outline_boost", "outline_t_max", "pick", "clean_prompts", "clean_seeds", "clean_ref", "clean_also")


def chain(a):
    """The whole ladder, resume-safe: a finished stage is skipped, an interrupted one resumes from its state.pt,
    picks and gates run only when their output is missing."""
    out = Path(a.out)
    models = out / "models"
    regular = a.teacher
    meta = read_meta(regular)
    if meta.get("guidance_distilled") == "true":
        die("chain starts from a Regular model; --teacher is a guidance-distilled one")
    stages = ladder(a.scale, a.smoke)
    if a.only:
        unknown = set(a.only) - {s[0] for s in stages}
        if unknown:
            die(f"--only: unknown stage(s) {sorted(unknown)}; stages are {[s[0] for s in stages]}")
    picks = {}

    def ref(v):      # @regular, @<result name>[:steps], @pick:<stage>
        if not isinstance(v, str) or not v.startswith("@"):
            return v
        name, _, tail = v[1:].partition(":")
        if name == "pick":
            if tail not in picks and (out / tail / "ema.safetensors").exists():
                picks[tail] = pick_checkpoint(out / tail)[0]
            return str(picks.get(tail, out / tail / "PICKED.safetensors"))
        base = regular if name == "regular" else str(models / f"{name}.safetensors")
        return base + (f":{tail}" if tail else "")

    a.cache = a.cache or str(Path(a.data) / "text_cache")
    data = ["--data", a.data, "--cache", a.cache, "--holdout", str(a.holdout), "--split-seed", str(a.split_seed),
            "--precision", a.precision, "--device", a.device]
    for flag, val in (("--splits", a.splits), ("--config", a.config)):
        if val:
            data += [flag, val]
    for flag, on in (("--no-cache-build", a.no_cache_build), ("--cache-in-ram", a.cache_in_ram)):
        if on:
            data.append(flag)
    common = data + ["--batch", str(a.batch), "--accum", str(a.accum), "--seed", str(a.seed), "--p-row", str(a.p_row),
                     "--p-short", str(a.p_short), "--p-empty", str(a.p_empty), "--flip", a.flip]
    for flag, val in (("--source-weights", a.source_weights), ("--release", a.release)):
        if val:
            common += [flag, val]
    if a.compile:
        common.append("--compile")

    def argv_for(name, cmd, cfg):
        argv = [cmd, "--out", str(out / name)]
        for k in FLAG_ORDER:
            if k not in cfg:
                continue
            v = cfg[k]
            flag = "--" + k.replace("_", "-")
            if v is True:
                argv.append(flag)
            elif isinstance(v, list):
                argv += [flag] + [ref(x) for x in v]
            else:
                argv += [flag, str(ref(v))]
        return argv + common

    def log(msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        if not a.dry_run:
            with open(out / "chain.log", "a") as fh:
                fh.write(line + "\n")

    if a.dry_run:
        world, _ = open_world(a, regular)       # validates the config and the data; builds or tops up the text cache
        n_param = sum(v.numel() for v in read_ckpt(regular)[0].values())
        file_gb = n_param * 4 / 2**30
        print(f"inputs ok: {len(world.train)} train sprites, {len(world.held)} held-out-design sprites, "
              f"{len(world.cache.strings)} cached strings, model config {world.config_name}")
        if not world.held:
            print("warning: no holdout_design records: picks cannot tell overfitting from progress")
        if a.accum == 0:
            micro = a.batch // auto_accum(a.batch, world.device, n_param / 1e6, a.compile)
            print(f"micro-batch on this machine: {micro} (of batch {a.batch})")
        del world
        hours, n_files = 0.0, 0
        print("\n# commands (run by `chain`; each stage can also be run by hand)")
        for name, cmd, cfg in stages:
            if a.only and name not in a.only:
                continue
            rate = REF_RATE["cfg"] if cmd == "guidance" else REF_RATE.get(f"round{cfg.get('target_substeps', 2)}", 1.0)
            h = cfg["steps"] * rate * a.batch / 256 / 3600
            hours += h
            n_files += cfg["steps"] // cfg["eval_every"] + 1
            print(f"python distill.py {' '.join(argv_for(name, cmd, cfg))}    # {cfg['steps']} steps, about {h:.1f} h")
            if cfg.get("result"):
                by = cfg.get("pick", "loss")
                init = f" --init {ref(cfg['pick_init'])}" if cfg.get("pick_init") else ""
                print(f"python distill.py pick {out / name} --by {by}{init} --copy-to {models / (cfg['result'] + '.safetensors')}")
            else:
                print(f"python distill.py pick {out / name}    # prints the checkpoint the next stage starts from (PICKED below)")
            if cfg.get("gate") and not a.no_gates:
                print(f"python distill.py gate --teacher {ref(cfg['gate'][0])} --student {ref('@' + cfg['result'])}:{cfg['gate'][1]} "
                      f"--out {out / 'gates' / name} {' '.join(data)}")
                hours += REF_GATE_MIN / 60 * (0.1 if a.smoke else 1)
        print(f"\ntime: about {hours:.1f} h at the reference rates ({REF_GPU}); time one stage on this machine with "
              f"`python distill.py guidance ... --dry-run --bench 20`")
        print(f"disk: about {n_files * file_gb + 5 * file_gb + 3.2 * file_gb:.1f} GB under {out} "
              f"({n_files} checkpoints of {file_gb * 1024:.0f} MB, 5 picked models, one resume state)")
        return None

    out.mkdir(parents=True, exist_ok=True)
    models.mkdir(exist_ok=True)
    log(f"chain start: teacher {Path(regular).name}, scale {a.scale}, smoke {a.smoke}")
    parser = build_parser()
    for name, cmd, cfg in stages:
        if a.only and name not in a.only:
            continue
        run = out / name
        if not (run / "ema.safetensors").exists():
            argv = argv_for(name, cmd, cfg)
            log(f"train {name}: {' '.join(argv)}")
            t0 = time.time()
            fit(parser.parse_args(argv))
            log(f"landed {name} in {(time.time() - t0) / 60:.0f} min")
        else:
            log(f"skip {name} (done)")
        by = cfg.get("pick", "loss")
        init = ref(cfg["pick_init"]) if cfg.get("pick_init") else ""
        path, rec = pick_checkpoint(run, init if by == "loss" else "", by)
        picks[name] = path
        log(f"{name} pick ({by}): {path.name}, {rec['picked']}")
        if cfg.get("result"):
            dst = models / f"{cfg['result']}.safetensors"
            if not dst.exists():
                set_picked(path, dst, rec["picked"])
                dst.with_suffix(".pick.json").write_text(json.dumps(rec, indent=1))
        if cfg.get("gate") and not a.no_gates and not (out / "gates" / name / "gate.json").exists():
            gt, gs = cfg["gate"]
            gargs = parser.parse_args(["gate", "--teacher", ref(gt), "--student", f"{ref('@' + cfg['result'])}:{gs}",
                                       "--out", str(out / "gates" / name)] + data + (["--seeds", "1"] if a.smoke else []))
            try:
                res = gate(gargs)
                log(f"gate {name}: " + ("ok" if res["ok"] else "FLAGGED: " + "; ".join(res["flags"])))
            except Exception as e:      # a failed gate never stops the ladder: the models are made, the check is not
                log(f"WARN gate {name} failed: {type(e).__name__}: {str(e)[:200]}")
    if not a.only and not a.no_gates and not (out / "gates" / "ladder" / "stats.json").exists():
        blocks = [f"{regular}:40"] + [f"{models / (n_ + '.safetensors')}:{s}" for n_, s in
                                      (("guidance-40-step", 40), ("student-20-step", 20), ("student-10-step", 10),
                                       ("student-5-step", 5), ("student-2-step", 2))]
        try:
            sheet(parser.parse_args(["sheet", "--block", *blocks, "--out", str(out / "gates" / "ladder")] + data
                                    + (["--seeds", "1"] if a.smoke else [])))
            log("ladder sheet written")
        except Exception as e:
            log(f"WARN ladder sheet failed: {type(e).__name__}: {str(e)[:200]}")
    log(f"done: models in {models}")
    return models


# --- command line -------------------------------------------------------------------------------------
def add_data_args(q):
    q.add_argument("--data", required=True, help="the base run's data: a folder of captioned 32x32 PNGs, or a pack (as train_model.py)")
    q.add_argument("--cache", default="", help="text cache folder (default: <data>/text_cache); built or topped up automatically")
    q.add_argument("--no-cache-build", action="store_true", help="never load the text encoder: a string missing from the cache is an error")
    q.add_argument("--cache-in-ram", action="store_true", help="read the text cache into RAM instead of memory-mapping it")
    q.add_argument("--holdout", type=float, default=0.02, help="sprite folders without splits: the base run's --holdout")
    q.add_argument("--split-seed", type=int, default=0, help="sprite folders without splits: the base run's --seed (it decides the held-out designs)")
    q.add_argument("--splits", default="", help="the base run's splits.json, instead of --holdout / --split-seed")
    q.add_argument("--config", default="", help="model config, when the teacher's metadata names none (e.g. configs/d62-1224.json)")
    q.add_argument("--device", default="auto", help="auto, cuda, cuda:N or cpu")
    q.add_argument("--precision", default="bf16", choices=["bf16", "fp32"], help="autocast precision on CUDA (the CPU runs fp32)")


def add_mix_args(q):
    g = q.add_argument_group("caption mix (use the base run's values; these are d62-1211's)")
    g.add_argument("--p-row", type=float, default=0.15, help="share of samples on the design row")
    g.add_argument("--p-short", type=float, default=0.15, help="share on a short form of the caption")
    g.add_argument("--p-empty", type=float, default=0.1, help="share on the empty caption")
    g.add_argument("--p-reorder", type=float, default=0.0, help="share on a reordered variant of the caption")
    g.add_argument("--reorder-variants", default="", help="variants file for --p-reorder (default: next to sprites.jsonl)")
    g.add_argument("--flip", default="aware", choices=["aware", "all", "off"], help="mirror sprites (and captions) with p = 0.5")
    g.add_argument("--source-weights", default="", help='sampling weight per record source prefix, e.g. "old-set=1,default=2"')
    g.add_argument("--upweight-ids", default="", help="jsonl of {id}: records drawn --upweight times as often")
    g.add_argument("--upweight", type=float, default=1.0)


def add_run_args(q):
    q.add_argument("--batch", type=int, default=256)
    q.add_argument("--accum", type=int, default=0,
                   help="micro-batches per step (teacher and student); 0 = choose from the free GPU memory. The step is "
                        "the same; only memory and speed change")
    q.add_argument("--compile", action="store_true", help="torch.compile teacher and student (the release runs used it)")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--release", default="", help="a name for the `checkpoint` metadata of the outputs (default: the teacher's)")
    q.add_argument("--dry-run", action="store_true", help="check every input, print the plan with time and disk estimates, train nothing")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("guidance", "round"):
        q = sub.add_parser(cmd, help="stage 1: the Guidance model" if cmd == "guidance" else "stage 2: one step-halving round")
        q.set_defaults(func=fit)
        q.add_argument("--teacher", required=True, help="the Regular model (guidance) or a Guidance / Turbo model (round), .safetensors")
        q.add_argument("--out", required=True, help="run folder")
        add_data_args(q)
        add_run_args(q)
        add_mix_args(q)
        q.add_argument("--steps", type=int, default=10000 if cmd == "guidance" else 3000)
        # a fifth of the base model's rates for guidance (a new input to learn); a third of that for rounds, where the
        # target is close to the student's start and larger rates drift
        q.add_argument("--muon-lr", type=float, default=0.003 if cmd == "guidance" else 0.001)
        q.add_argument("--adamw-lr", type=float, default=6e-5 if cmd == "guidance" else 2e-5)
        q.add_argument("--warmup", type=int, default=200)
        q.add_argument("--cooldown", type=float, default=0.0,
                       help="share of the run spent in the cosine decay (0: flat; 1.0: a cooldown run started with --init)")
        q.add_argument("--init", default="", help="start the student from this .safetensors instead of the teacher")
        q.add_argument("--ema", type=float, default=0.999)
        q.add_argument("--eval-every", type=int, default=2000 if cmd == "guidance" else 500,
                       help="held-out and training distillation loss every N steps; each eval saves its checkpoint")
        q.add_argument("--eval-batch", type=int, default=256, help="batch of the loss evals (losses compare only at the same value)")
        q.add_argument("--log-every", type=int, default=50)
        q.add_argument("--clean-prompts", type=int, default=0,
                       help="cleanliness evals on this many held-out prompts at every eval (0 = off; the 5-step stage: 384)")
        q.add_argument("--clean-seeds", type=int, default=2)
        q.add_argument("--clean-ref", default="", help="FILE:STEPS[:SAMPLER[:W]] reference of the cleanliness evals (default: the teacher)")
        q.add_argument("--clean-also", nargs="*", default=[], help="more FILE:STEPS models scored once as baselines")
        q.add_argument("--resume", action="store_true", help="(default behaviour) continue from --out/state.pt when it exists")
        q.add_argument("--restart", action="store_true", help="ignore an existing state.pt / finished run in --out")
        q.add_argument("--bench", type=int, default=0, help="time this many training steps, report s/step and peak memory, write nothing")
        q.add_argument("--student-steps", type=int, default=20, help="round: the student's sampling steps N")
        q.add_argument("--target-solver", default="euler", choices=["euler", "heun"], help="round: the teacher's integrator over each student step")
        q.add_argument("--target-substeps", type=int, default=2, help="round: teacher substeps per student step")
        q.add_argument("--any-teacher", action="store_true", help="round: allow a teacher that is not a 2N-step model")
        q.add_argument("--pick", default="loss", choices=["loss", "clean"], help="round: what best.safetensors follows")
        q.add_argument("--palette-weight", type=float, default=0.0, help="round: weight of the off-palette loss (0 = off; the 5-step stage: 8)")
        q.add_argument("--palette-t-max", type=float, default=0.0, help="round: the palette loss applies for t <= this (0 = the last step only)")
        q.add_argument("--outline-boost", type=float, default=0.0, help="round: extra RGB weight on the target's outline pixels (the 5-step stage: 1)")
        q.add_argument("--outline-t-max", type=float, default=0.4, help="round: the outline weight applies for t <= this (the 5-step stage: 1)")
    q = sub.add_parser("pick", help="choose a run's checkpoint by held-out loss (or cleanliness score)")
    q.set_defaults(func=pick)
    q.add_argument("run")
    q.add_argument("--by", default="loss", choices=["loss", "clean"])
    q.add_argument("--init", default="", help="the checkpoint the run started from: a candidate at step 0")
    q.add_argument("--tie", type=float, default=TIE)
    q.add_argument("--copy-to", default="", help="copy the pick here (with a `picked` note in its metadata)")
    q = sub.add_parser("gate", help="teacher and student side by side: sheets, binding and empty-sprite checks")
    q.set_defaults(func=gate)
    q.add_argument("--teacher", required=True, help="FILE:STEPS[:SAMPLER[:W]]")
    q.add_argument("--student", required=True, help="FILE:STEPS[:SAMPLER[:W]]")
    q.add_argument("--extra", nargs="*", default=[], help="more models for the sheets")
    q.add_argument("--max-empty-extra", type=float, default=0.01, help="flag when the student draws this share more empty sprites than the teacher")
    q.add_argument("--max-binding-drop", type=float, default=0.10, help="flag when the student's binding score is this far under the teacher's")
    s = sub.add_parser("sheet", help="any models side by side on the fixed prompts and noise")
    s.set_defaults(func=sheet)
    s.add_argument("--block", nargs="+", required=True, help="FILE:STEPS[:SAMPLER[:W]] ...")
    s.add_argument("--groups", nargs="*", default=None, help="heldout bind accept")
    for x in (q, s):
        x.add_argument("--out", required=True)
        add_data_args(x)
        x.add_argument("--w", type=float, default=4.0, help="guidance scale where a model spec gives none")
        x.add_argument("--seeds", type=int, default=8)
        x.add_argument("--scale", type=int, default=4)
    q = sub.add_parser("chain", help="the whole d62-1211 ladder from a Regular model")
    q.set_defaults(func=chain)
    q.add_argument("--teacher", required=True, help="the Regular model, .safetensors")
    q.add_argument("--out", required=True, help="folder for the stage runs, models/ and gates/")
    add_data_args(q)
    add_run_args(q)
    add_mix_args(q)
    q.add_argument("--scale", type=float, default=1.0, help="multiply every stage's step count (1.0 = the d62-1211 recipe)")
    q.add_argument("--smoke", type=int, default=0, help="run every stage for N steps with small evals (a plumbing test)")
    q.add_argument("--only", nargs="*", default=[], help="run only these stages (guidance-flat guidance s20-flat s20 s10-flat s10 s5 s2)")
    q.add_argument("--no-gates", action="store_true", help="skip the gate sheets and the ladder sheet")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    main()
