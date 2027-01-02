"""Train a Solstice base model (a "Regular" model): a full fine-tune of released weights, or from random weights.

    # fine-tune the released model on a folder of captioned 32x32 sprites
    python train_model.py --data my-sprites --out runs/my-finetune --preset finetune

    # train from random weights
    python train_model.py --data my-sprites --out runs/my-model --preset scratch

    # check the data, build the text cache, print the plan, time a few steps; trains nothing
    python train_model.py --data my-sprites --out runs/my-finetune --preset finetune --dry-run

    # continue a stopped run from its last saved state
    python train_model.py --resume runs/my-finetune

    # use the result
    python generate.py runs/my-finetune/ema.safetensors --prompt "red potion bottle" --output potion.png
    python train_lora.py train --checkpoint runs/my-finetune/ema.safetensors --data style-sprites --out runs/my-lora

Data (--data). A folder of 32x32 RGBA PNGs, each with a caption: <name>.txt next to <name>.png, or one
captions.jsonl with a {"file", "caption"} line per image (the layout train_lora.py reads). Optional fields per line:
"design" (sprites of one subject share a design id; held-out evals then hold out whole designs), "row" (the design's
short description; default: the caption's first comma clause), "source" (for --source-weights), "flip" (false = never
mirror), "split". A pack made by build_pack.py (pack_32.npz + sprites.jsonl) loads faster for large sets. Without
splits in the data, a held-out split is made with --seed and written to <out>/splits.json.

Text cache (--cache, default <data>/text_cache). The frozen T5Gemma-2b text encoder runs once per caption string,
before training: a missing cache is built, an existing one gets only the strings it lacks, and the encoder is
unloaded before the first step. Every caption form the run can draw is checked to be present before step 0.

Presets (--preset). Flags given on the command line always win; every resolved value is printed and saved to
<out>/config.json.
  finetune  starts from released weights (--init, default: the --model release): one third of the training rates,
            a short re-warm, then a cosine decay to 0.2x; about 26 passes over the data, 1,000 to 25,000 steps
  scratch   the d62-1211 recipe scaled to the data: about 170 passes over the data (at most 280,000 steps), decay
            over the last 19% to 0.2x, timestep shift early in the run
  d62-1211  the released model's exact recipe (280,000 steps at batch 256)
  manual    nothing chosen for you: plain flag defaults

What is trained. The model in model.py with the constructor of configs/<--model>.json (or --config FILE). Rectified
flow on pixels: x_t = (1 - t) x0 + t noise; the loss is the weighted MSE of the returned velocity against
noise - x0 (RGB 0.15 on the background, 1 on the sprite, +0.5 on the one-pixel outline ring; alpha 1, +1 on the
ring). With self-conditioning (config), half of each batch sees the model's own clean-sprite estimate.
Muon (--muon-lr; Nesterov momentum 0.95, 5 Newton-Schulz steps, weight decay 0.01) trains every linear weight inside
the transformer blocks, AdamW (--adamw-lr; betas 0.9 / 0.95, weight decay 0.01) everything else; gradients are
clipped to norm 1. Timesteps are t = sigmoid(m + --t-std * N(0, 1)) with m = --t-mean (see --t-mean-ramp).
Each sample is trained on one caption form, drawn in this order: design row (--p-row), short form (--p-short),
reordered variant (--p-reorder), else the full caption; the empty caption (--p-empty) overrides them. A sprite that
may be mirrored is flipped with probability 0.5 and trained on its mirrored caption (left and right swapped).

Other sizes (--size, default 32). --size 64 trains on 64x64 sprites: the model's positions are stretched over the larger
canvas, its weights start as they are. The size is saved with the weights, and generate.py draws at it
(docs/fine-tuning.md, "Other sizes").

Memory. --batch is the batch one optimizer step sees. --accum splits it into micro-batches (the same step, less
memory); by default it is picked from the free GPU memory, and doubled if the first steps still run out.

Outputs in --out: config.json, plan.json, splits.json, log.jsonl (every --log-every steps), metrics.jsonl (every
eval), sample sheets (*.png), ema_<step>.safetensors at every save (ema2_<step> with --ema2), one rolling state.pt
for --resume, and ema.safetensors at the end. Every .safetensors is a Regular model with standard metadata.

Dependencies: torch safetensors numpy pillow, and transformers to build the text cache. wandb only with --wandb.
"""
import argparse
import json
import math
import os
import queue
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# python puts the *real* folder of a symlinked script on sys.path; keep the visible one, so the sibling modules
# resolve inside a Hugging Face cache snapshot (files there are symlinks into blobs/)
import os as _os
import sys as _sys
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import solstice_data as D
import solstice_metadata as SM
import solstice_probes as P
import solstice_textcache as TC
from model import SolsticeGenerator

ROOT = Path(__file__).absolute().parent
HF_REPO = "ThalisAI/solstice-62m-pixel-art"
EVAL_TS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]   # 1.0 (pure noise) added 12-23: by_t list only
MEAN_TS = EVAL_TS[:9]   # every eval mean (loss/*, text_gain/*) stays over 0.1-0.9, as earlier runs logged it
DEFAULT_COOLDOWN, DEFAULT_FLOOR = 0.15, 1e-5 / 3e-4
OOM = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError
DEFAULT_PROMPTS = ["red potion bottle", "iron sword", "wooden treasure chest", "green slime", "gold coin", "oak tree",
                   "blue wizard hat", "knight in steel armour, front view", "orange cat, side view, facing left",
                   "small house with a red roof", "burning campfire", "purple mushroom with white spots",
                   "skeleton holding a wooden shield", "brown leather boots", "red apple with a green leaf", "silver key"]

# Plain flag defaults (preset "manual"). A preset replaces some of them; flags on the command line replace both.
DEFAULTS = dict(
    model="d62-1224", config="", cache="", device="auto", precision="auto", compile=False, ckpt=False, accum=0,
    size=32, cache_in_ram=False, cache_batch=256, no_cache_build=False, seed=0, holdout=0.02,
    init="", init_drop_text=False, rewarm=0, start_step=0, rewarm_from=None, resume_state="",
    steps=12000, batch=256, muon_lr=0.015, adamw_lr=3e-4, warmup=1000, cooldown_from=0, cooldown_floor=DEFAULT_FLOOR,
    cooldown_shape="cosine", restart_cycles=3, restart_decay=0.5, wd_const=False, ema=0.999, ema2=0.0,
    t_mean=0.0, t_std=1.0, t_mean_until=0, t_mean_ramp="",
    p_row=0.2, p_short=0.0, p_reorder=0.0, reorder_variants="", p_empty=0.1, flip="aware", source_weights="",
    upweight_ids="", upweight=1.0, design_frac=1.0,
    save_every=0, save_every_cooldown=0, eval_every=3000, eval_every_cooldown=0, images_every=0, no_sheets=False,
    prompts="", probes=False, term_probe=False, baseline="", log_every=100, wandb=False, wandb_project="solstice",
    overwrite=False, dry_run=False)

D62 = dict(model="d62-1211", batch=256, muon_lr=0.015, adamw_lr=3e-4, warmup=1000, ema=0.9995, t_mean=0.25,
           t_mean_ramp="40000,90000", p_row=0.15, p_short=0.15, p_empty=0.1, flip="aware", steps=280000,
           cooldown_from=228000, cooldown_floor=0.2, save_every=6000, eval_every=6000, images_every=6000,
           save_every_cooldown=2000, eval_every_cooldown=2000, compile=True)


def nice(x, low=1):
    """x rounded to 1, 2, 2.5 or 5 times a power of ten (at least `low`): cadences people can read."""
    x = max(float(x), float(low), 1.0)
    e = 10 ** math.floor(math.log10(x))
    return int(max(low, min((1, 2, 2.5, 5, 10), key=lambda m: abs(m * e - x)) * e))


def ema_for(steps):
    """An EMA horizon that fits the run length: 0.9995 (about 2,000 steps) is the d62 value."""
    return 0.9995 if steps >= 40000 else 0.999 if steps >= 4000 else 0.99


def preset_values(name, n_train, batch=256):
    """The values a preset sets, for a training set of n_train sprites. d62-1211 is the released recipe as run;
    scratch scales it to the data; finetune is a plan (lower rates, re-warm, own decay), not a measured recipe."""
    if name == "manual":
        return {}
    if name == "d62-1211":
        return dict(D62)
    if name == "scratch":
        s = min(280000, max(2000, int(float(f"{170 * n_train / batch:.2g}"))))
        if s == 280000:
            return dict(D62, batch=batch, compile=False)
        e = nice(s / 46, 100)
        return dict(D62, batch=batch, compile=False, steps=s, warmup=min(1000, s // 10), ema=ema_for(s),
                    cooldown_from=int(round(s * 228 / 280)), t_mean_ramp=f"{s // 7},{s * 9 // 28}",
                    save_every=e, eval_every=e, images_every=e,
                    save_every_cooldown=nice(e / 3, 50), eval_every_cooldown=nice(e / 3, 50))
    if name == "finetune":
        s = min(25000, max(1000, int(float(f"{26 * n_train / batch:.2g}"))))
        e = nice(s / 10, 100)
        return dict(batch=batch, muon_lr=0.005, adamw_lr=1e-4, rewarm=min(500, s // 10), steps=s, ema=ema_for(s),
                    cooldown_from=s // 5, cooldown_floor=0.2, p_row=0.15, p_short=0.15, p_empty=0.1,
                    save_every=e, eval_every=e, images_every=e)
    raise SystemExit(f"unknown preset {name}")


# --- model and optimizers -----------------------------------------------------------------------------
def load_config(a):
    """(config, the name stored in checkpoint metadata): --config FILE, else configs/<--model>.json."""
    path = Path(a.config) if a.config else ROOT / "configs" / f"{a.model}.json"
    if not path.is_file() and a.config:
        path = ROOT / a.config
    if not path.is_file():
        have = ", ".join(sorted(p.stem for p in (ROOT / "configs").glob("*.json")))
        raise SystemExit(f"model config {path} not found: --model takes one of {have}; or give --config FILE")
    path = path.absolute()
    name = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
    return json.loads(path.read_text()), name


def resolve_weights(name):
    """Weights to fine-tune from: a file, or a release name (pytorch/<name>/teacher.safetensors next to this script,
    downloaded from the model repository if it is not there)."""
    if Path(name).is_file():
        return Path(name)
    local = ROOT / "pytorch" / name / "teacher.safetensors"
    if local.is_file():
        return local
    if "/" in name or name.endswith((".safetensors", ".pt")):
        raise SystemExit(f"--init {name}: no such file")
    try:
        import solstice_hub
        print(f"fetching the {name} Regular model from {HF_REPO} (downloaded once)", flush=True)
        return solstice_hub.checkpoint(f"pytorch/{name}/teacher.safetensors")
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"--init {name}: {local} is not there and the download failed ({e}). "
                         f"Give --init a .safetensors file, or fetch pytorch/{name}/ from {HF_REPO}")


def build_model(config, text=None):
    """The model with its training init. Call after torch.manual_seed: the init draws from the global generator."""
    ctor = dict(config["constructor"])
    if ctor.get("guidance"):
        raise SystemExit("this config is a guidance-distilled student; train_model.py trains Regular models")
    if text is not None and (ctor["text_dim"], ctor["text_tokens"]) != (text.D, text.L):
        raise SystemExit(f"the text cache is {text.L} x {text.D}, the model config wants {ctor['text_tokens']} x {ctor['text_dim']}")
    model = SolsticeGenerator(**ctor)
    if model.loop_emb is not None:      # the core's loop embedding starts at zero, like the decoder's pass embedding
        nn.init.zeros_(model.loop_emb.weight)
    return model


def param_report(model):
    """Parameters by stage, in millions."""
    groups = {"conditioning+text": ("time_mlp", "w_mlp", "pool_mlp", "pool_norm", "text_norm", "text_proj"),
              "stem+head 32x32": ("stem", "out_", "fuse_32", "up_32", "pix_blocks", "rope_32"),
              "outer 16x16": ("down_32", "outer_", "up_16", "fuse_16"),
              "core 8x8": ("down_16", "bottleneck")}
    out = {k: 0 for k in groups}
    for n, p in model.named_parameters():
        k = next((k for k, pre in groups.items() if n.startswith(pre)), "other")
        out[k] = out.get(k, 0) + p.numel()
    return {k: round(v / 1e6, 2) for k, v in out.items()} | {"total": round(sum(out.values()) / 1e6, 2)}


def muon_params(model):
    """Muon's parameters: every linear weight inside the transformer blocks (self-attention, cross-attention, MLP)."""
    out = []
    for blk in model.dit_blocks():
        for mod in (blk.self_attn, blk.cross_attn, blk.mlp):
            out += [m.weight for m in mod.modules() if isinstance(m, nn.Linear)]
    return out


@torch.no_grad()
def newton_schulz5(g, steps=5, eps=1e-7):
    x = g.bfloat16() if g.device.type in ("cuda", "cpu") else g.float()
    tr = x.size(0) > x.size(1)
    if tr:
        x = x.mT
    x = x / (x.norm() + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = x @ x.mT
        x = a * x + (b * A + c * (A @ A)) @ x
    return (x.mT if tr else x).to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Muon: Nesterov momentum, the update orthogonalised by 5 Newton-Schulz steps (in bf16), scaled by
    sqrt(max(1, rows / columns)), with decoupled weight decay.

    On CUDA the rate-free part (momentum and Newton-Schulz, ~45 small kernels per matrix) is captured once in a CUDA
    graph and replayed each step: the same kernels on the same values, without thousands of kernel launches from
    Python (~75 ms a step at 62M). Set SOLSTICE_MUON_GRAPH=0 for the plain loop."""

    def __init__(self, params, lr=0.015, momentum=0.95, weight_decay=0.01):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))
        self._graph = None

    @staticmethod
    def _ortho(grads, bufs, moms):
        out = []
        for gr, buf, m in zip(grads, bufs, moms):
            buf.lerp_(gr, 1 - m)
            out.append(newton_schulz5(gr.lerp(buf, m)))
        return out

    def _use_graph(self, items):
        return (os.environ.get("SOLSTICE_MUON_GRAPH", "1") != "0" and items and torch.cuda.is_available()
                and all(p.is_cuda for _, p in items))

    @torch.no_grad()
    def step(self):
        items = [(g, p) for g in self.param_groups for p in g["params"] if p.grad is not None]
        for g, p in items:
            self.state[p].setdefault("buf", torch.zeros_like(p.grad))
        if self._use_graph(items):
            params = [p for _, p in items]
            key = [id(p) for p in params] + [id(self.state[p]["buf"]) for p in params]
            if self._graph is None or self._graph[0] != key:
                self._graph = None
                sg = [torch.empty_like(p.grad) for p in params]
                bufs = [self.state[p]["buf"] for p in params]
                moms = [g["momentum"] for g, _ in items]
                side = torch.cuda.Stream()   # warm-up and capture on the same stream
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):   # warm-up on copies: the real momentum buffers are not touched
                    self._ortho([p.grad for p in params], [b.clone() for b in bufs], moms)
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    out = self._ortho(sg, bufs, moms)
                self._graph = (key, graph, sg, out)
            _, graph, sg, out = self._graph
            torch._foreach_copy_(sg, [p.grad for p in params])
            graph.replay()
        else:
            out = self._ortho([p.grad for _, p in items], [self.state[p]["buf"] for _, p in items],
                              [g["momentum"] for g, _ in items])
        for (g, p), u in zip(items, out):
            p.mul_(1 - g["lr"] * g["weight_decay"])
            p.add_(u, alpha=-g["lr"] * max(1.0, p.shape[0] / p.shape[1]) ** 0.5)


def make_optimizers(model, a):
    mu = muon_params(model)
    mu_ids = {id(p) for p in mu}
    opt_m = Muon(mu, lr=a.muon_lr)
    opt_a = torch.optim.AdamW([p for p in model.parameters() if id(p) not in mu_ids], lr=a.adamw_lr,
                              betas=(0.9, 0.95), weight_decay=0.01)
    return opt_m, opt_a


def make_ema(model, decay):
    return torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(decay))


@torch.no_grad()
def ema_update(ema, model, decay):
    """ema.update_parameters(model) for an EMA made by make_ema, the same operations in the same order (the first
    call copies, later calls one foreach lerp per device and dtype group, buffers copied, n_averaged + 1), without
    its blocking copy of the cpu counter n_averaged to the GPU: that copy was a host sync per EMA per step."""
    pa = [p.detach() for p in ema.parameters()]
    pm = [p.detach() for p in model.parameters()]
    if int(ema.n_averaged) == 0:   # cpu tensor: no sync
        for x, y in zip(pa, pm, strict=True):
            x.copy_(y)
    else:
        groups = {}
        for x, y in zip(pa, pm, strict=True):
            gx, gy = groups.setdefault((x.device, x.dtype), ([], []))
            gx.append(x)
            gy.append(y)
        for gx, gy in groups.values():
            if torch.is_floating_point(gx[0]) or torch.is_complex(gx[0]):
                torch._foreach_lerp_(gx, gy, 1 - decay)
            else:
                for x, y in zip(gx, gy):
                    x.copy_(x * decay + y * (1 - decay))
    for bx, by in zip(ema.module.buffers(), model.buffers(), strict=True):
        bx.detach().copy_(by.detach())
    ema.n_averaged += 1


# --- schedule -----------------------------------------------------------------------------------------
def cooldown_start(a):
    """The step the cooldown starts at: --cooldown-from, else the last 15% of the run."""
    return a.cooldown_from or int(a.steps * 0.85)


def lr_factor(step, a):
    """The learning-rate factor (of --muon-lr and --adamw-lr) at `step`.

    Linear warmup over --warmup steps, then 1. With --cooldown-from: from that step, --cooldown-shape down to
    --cooldown-floor at --steps (cosine, or `restarts`: --restart-cycles cosine cycles with peaks 1, d, d^2 ... for
    d = --restart-decay). Without it: a cosine over the last 15% of the run down to 1/30. A fine-tune with --rewarm N
    (and --init) has no warmup; its rate ramps linearly over N steps from --start-step instead, and that ramp also
    multiplies a cooldown that has already begun."""
    rewarm = a.rewarm if a.init else 0
    s0 = a.start_step if getattr(a, "rewarm_from", None) is None else a.rewarm_from   # an exact resume keeps the ramp's origin
    ramp = (step - s0 + 1) / rewarm if rewarm and step < s0 + rewarm else None
    if a.cooldown_from and step >= a.cooldown_from:
        c = (step - a.cooldown_from) / max(1, a.steps - a.cooldown_from)
        if a.cooldown_shape == "restarts":
            k = max(1, a.restart_cycles)
            i = min(int(c * k), k - 1)
            u = c * k - i
            peak = a.restart_decay ** i
            f = a.cooldown_floor + (peak - a.cooldown_floor) * 0.5 * (1 + math.cos(math.pi * u))
        else:
            f = a.cooldown_floor + (1 - a.cooldown_floor) * 0.5 * (1 + math.cos(math.pi * c))
        return f * ramp if ramp is not None else f
    if ramp is not None:
        return ramp
    warmup = 0 if rewarm else a.warmup
    if step < warmup:
        return (step + 1) / warmup
    start = int(a.steps * (1 - DEFAULT_COOLDOWN))
    if step < start:
        return 1.0
    c = (step - start) / max(1, a.steps - start)
    return DEFAULT_FLOOR + (1 - DEFAULT_FLOOR) * 0.5 * (1 + math.cos(math.pi * c))


def t_mean_at(step, a):
    """The logit-normal mean of t at `step`: --t-mean, switched off at --t-mean-until, ramped to 0 over --t-mean-ramp."""
    m = a.t_mean if not a.t_mean_until or step < a.t_mean_until else 0.0
    if a.t_mean_ramp:
        r0, r1 = (int(x) for x in a.t_mean_ramp.split(","))
        m *= min(1.0, max(0.0, (r1 - step) / max(1, r1 - r0)))
    return m


# --- caption mix --------------------------------------------------------------------------------------
def caption_ids(train, text, tr_t, p_short=0.0, p_reorder=0.0, variants=None):
    """Caption id tables for the training records: full captions, design rows, their mirrored forms; with p_short the
    three short forms (head, tail, "a/an" head; a record with no usable short form keeps its full caption); with
    p_reorder each record's variants, padded by repetition to the largest count, with the true count in "reorder_n".
    Every string is looked up strictly, so a string missing from the cache stops the run before step 0."""
    full = [D.prompt(r["row"], r["cell"]) for r in train]
    rows = [D.short_row(r["row"], f) for r, f in zip(train, full)]
    mt = D.mirror_text
    tabs = {"prompt": text.ids(full, tr_t), "row": text.ids(rows, tr_t),
            "prompt_m": text.ids([mt(x) for x in full], tr_t), "row_m": text.ids([mt(x) for x in rows], tr_t)}
    if p_short > 0:
        sh = [D.short_captions(f) for f in full]
        forms = [[s[k] or (s[0] if k == 2 else "") or f for s, f in zip(sh, full)] for k in (0, 1, 2)]
        tabs["short"] = [text.ids(x, tr_t) for x in forms]
        tabs["short_m"] = [text.ids([mt(y) for y in x], tr_t) for x in forms]
        print(f"p-short {p_short}: {sum(1 for x in sh if x[0])} of {len(train)} have a short form, "
              f"{sum(1 for x in sh if x[2])} an article form; e.g. {forms[0][0]!r} / {forms[1][0]!r} / {forms[2][0]!r}",
              flush=True)
    if p_reorder > 0:
        if not variants:
            raise SystemExit(f"--p-reorder > 0 but no reordered variants were found: put {D.REORDER_FILE} next to "
                             f"the sprites (or pass --reorder-variants)")
        vs = [variants.get(f) or [] for f in full]
        k = max(len(v) for v in vs)
        forms = [[v[j % len(v)] if v else f for v, f in zip(vs, full)] for j in range(k)]
        tabs["reorder"] = torch.stack([text.ids(x, tr_t) for x in forms])                       # [K, N]
        tabs["reorder_m"] = torch.stack([text.ids([mt(y) for y in x], tr_t) for x in forms])
        tabs["reorder_n"] = torch.tensor([len(v) for v in vs])
        print(f"p-reorder {p_reorder}: {int((tabs['reorder_n'] > 0).sum())} of {len(train)} train sprites have a "
              f"reordered variant (up to {k} each)", flush=True)
    return tabs


def draw_captions(tabs, pick, g, p_row, p_short, p_empty, may_flip, p_reorder=0.0):
    """One batch of caption ids for the sprites `pick`, all draws from the generator `g`, in this order (a draw is
    only made when its option is on):

      r ~ U(0, 1)   r < p_row -> the design row; < p_row + p_short -> a short form; < ... + p_reorder -> one of the
                    caption's reordered variants (the full caption when it has none); otherwise the full caption
      u ~ U(0, 1)   (p_short > 0) the short form: u < 0.25 head, < 0.5 "a/an" head, else tail
      v ~ U(0, 1)   (p_reorder > 0) which variant: floor(v * the caption's variant count)
      e ~ U(0, 1)   e < p_empty -> the empty caption (overrides all of the above)
      f ~ U(0, 1)   may_flip and f < 0.5 -> the sprite is mirrored and gets the mirrored form of the drawn string

    Shares of samples: row p_row (1 - p_empty), short p_short (1 - p_empty), empty p_empty, full the rest.
    -> (ids, flip, kind) with kind 0 full, 1 row, 2 short, 3 empty, 4 reordered variant."""
    assert p_row + p_short + p_reorder <= 1.0 + 1e-9, "p_row + p_short + p_reorder must be <= 1"
    n = len(pick)
    r = torch.rand(n, generator=g)
    rr = r < p_row
    sid = torch.where(rr, tabs["row"][pick], tabs["prompt"][pick])
    sid_m = torch.where(rr, tabs["row_m"][pick], tabs["prompt_m"][pick])
    kind = rr.long()
    if p_short > 0:
        use = (r >= p_row) & (r < p_row + p_short)
        u = torch.rand(n, generator=g)
        sh, sh_m = tabs["short"], tabs["short_m"]
        s_id = torch.where(u < 0.25, sh[0][pick], torch.where(u < 0.5, sh[2][pick], sh[1][pick]))
        s_id_m = torch.where(u < 0.25, sh_m[0][pick], torch.where(u < 0.5, sh_m[2][pick], sh_m[1][pick]))
        sid, sid_m = torch.where(use, s_id, sid), torch.where(use, s_id_m, sid_m)
        kind = torch.where(use, torch.full_like(kind, 2), kind)
    if p_reorder > 0:
        lo = p_row + p_short
        cnt = tabs["reorder_n"][pick]
        use = (r >= lo) & (r < lo + p_reorder) & (cnt > 0)
        v = torch.rand(n, generator=g)
        j = torch.minimum((v * cnt.clamp(min=1)).long(), (cnt - 1).clamp(min=0))
        sid = torch.where(use, tabs["reorder"][j, pick], sid)
        sid_m = torch.where(use, tabs["reorder_m"][j, pick], sid_m)
        kind = torch.where(use, torch.full_like(kind, 4), kind)
    empty = torch.rand(n, generator=g) < p_empty
    sid, sid_m = torch.where(empty, torch.zeros_like(sid), sid), torch.where(empty, torch.zeros_like(sid), sid_m)
    kind = torch.where(empty, torch.full_like(kind, 3), kind)
    flip = may_flip & (torch.rand(n, generator=g) < 0.5)
    return torch.where(flip, sid_m, sid), flip, kind


def sample_weights(train, a):
    """Per-record sampling weights (float64) from --upweight-ids and --source-weights, or None for uniform draws."""
    w = None
    if a.upweight_ids and a.upweight != 1.0:
        ids = {json.loads(x)["id"] for x in open(a.upweight_ids) if x.strip()}
        w = torch.tensor([a.upweight if r.get("id") in ids else 1.0 for r in train], dtype=torch.float64)
        print(f"upweight x{a.upweight}: {int((w != 1).sum())} train records from {Path(a.upweight_ids).name}", flush=True)
    if a.source_weights:
        rules = dict(kv.split("=") for kv in a.source_weights.split(","))
        default = float(rules.pop("default", 1))
        src = [r.get("source", "") for r in train]
        sw = [next((float(v) for k, v in rules.items() if x.startswith(k)), default) for x in src]
        w = torch.tensor(sw, dtype=torch.float64) * (w if w is not None else 1.0)
        share = {}
        for x, wi in zip(src, sw):
            share[x] = share.get(x, 0) + wi
        tot = sum(share.values())
        print("source weights", rules, "default", default, "-> expected sample share",
              json.dumps({k: round(v / tot, 4) for k, v in sorted(share.items())}), flush=True)
    return w


def design_subset(train, frac):
    """--design-frac: keep whole designs, chosen by a hash of the design id (the same designs on every run)."""
    import hashlib
    keep = lambda d: int(hashlib.sha1(d.encode()).hexdigest()[:8], 16) / 2**32 < frac  # noqa: E731
    return [r for r in train if keep(r["design"])]


def needed_strings(records, a, prompts):
    """Every string this run can look up: all caption forms of every record, sheet prompts, reordered variants."""
    extra = list(prompts)
    if getattr(a, "probes", False) or getattr(a, "term_probe", False):   # probe prompts and swapped captions (32 px template)
        extra += P.probe_strings(records, terms=bool(getattr(a, "term_probe", False)))
    s = D.all_strings(records, extra)
    if a.p_reorder > 0:
        s += D.variant_strings(records, D.load_variants(a.data, a.reorder_variants))
    return s


# --- evaluation ---------------------------------------------------------------------------------------
def autocast(device, bf16):
    return torch.autocast(device.type, torch.bfloat16, enabled=bf16)


def wandb_scalars(m):
    """Eval metrics for W&B: the numeric ones as they are, and loss/holdout_design_by_t split into one scalar per
    eval t (loss/holdout_design_by_t/0.1 ... /1.0) so W&B charts each bucket; metrics.json keeps the list."""
    out = {k: v for k, v in m.items() if isinstance(v, (int, float))}
    by_t = m.get("loss/holdout_design_by_t")
    if isinstance(by_t, (list, tuple)) and len(by_t) == len(EVAL_TS):
        out.update({f"loss/holdout_design_by_t/{t:.1f}": float(v) for t, v in zip(EVAL_TS, by_t)})
    return out


@torch.no_grad()
def flow_loss(model, x0, tok, mask, pool, ts, seed=1234, bf16=True):
    """Unweighted MSE per sample at fixed t values and fixed noise: [len(ts), B]."""
    g = torch.Generator(device=x0.device).manual_seed(seed)
    eps = torch.randn(x0.shape, generator=g, device=x0.device)
    out = []
    for t in ts:
        tt = torch.full((len(x0),), t, device=x0.device)
        xt = (1 - t) * x0 + t * eps
        with autocast(x0.device, bf16):
            v = model(xt, tt, pool, tok, mask)
        out.append(((v.float() - (eps - x0)) ** 2).flatten(1).mean(1))
    return torch.stack(out)


@torch.no_grad()
def sample(model, text, ids, steps=30, cfg=4.0, interval=(0.0, 0.75), seed=0, bf16=True):
    """Heun sampling with classifier-free guidance inside `interval`, as the Regular model is used."""
    tok, mask, pool = text.get(ids)
    utok, umask, upool = text.get(torch.zeros_like(ids))
    g = torch.Generator(device=tok.device).manual_seed(seed)
    x = torch.randn((len(ids), 4, model.size, model.size), generator=g, device=tok.device)
    sched = torch.linspace(1, 0, steps + 1).tolist()
    sc = [None]
    selfc = model.self_cond

    def vel(x, t):
        tt = torch.full((len(x),), t, device=x.device)
        kw = {"sc": sc[0]} if selfc else {}
        with autocast(x.device, bf16):
            vc = model(x, tt, pool, tok, mask, **kw).float()
            if cfg == 1.0 or not (interval[0] <= t <= interval[1]):
                v = vc
            else:
                vu = model(x, tt, upool, utok, umask, **kw).float()
                v = vu + cfg * (vc - vu)
        if selfc:
            sc[0] = (x - t * v).clamp(-1, 1)
        return v
    for i in range(steps):
        t0, t1 = sched[i], sched[i + 1]
        v1 = vel(x, t0)
        if t1 <= 0:
            x = x + (t1 - t0) * v1
            break
        xe = x + (t1 - t0) * v1
        x = x + 0.5 * (t1 - t0) * (v1 + vel(xe, t1))
    return x


def grid(images, cols, scale=4, pad=2, bg=(200, 200, 200)):
    """A sheet of uint8 RGBA [size, size, 4] sprites on grey."""
    from PIL import Image
    rows, side = math.ceil(len(images) / cols), len(images[0]) * scale
    canvas = Image.new("RGB", (cols * (side + pad) + pad, rows * (side + pad) + pad), bg)
    for i, im in enumerate(images):
        tile = Image.fromarray(im, "RGBA").resize((side, side), Image.NEAREST)
        canvas.paste(tile, (pad + (i % cols) * (side + pad), pad + (i // cols) * (side + pad)), tile)
    return canvas


class GraphedEval:
    """Eval forwards of a module (the EMA) replayed from CUDA graphs, one per input shape: the same eager kernels on
    the same values (nothing is compiled), without launching each of the model's kernels from Python, which bounds
    eval speed at sample-sheet batch sizes. Weights are read in place, so EMA updates between evals are seen. The
    graphs share one memory pool and are dropped after each eval (reset). Any capture error, out of memory included,
    switches back to plain eager calls for the rest of the eval."""

    def __init__(self, module, bf16):
        self.m, self.bf16, self.self_cond, self.size = module, bf16, module.self_cond, module.size
        self.graphs, self.pool, self.ok = {}, None, True

    def _eager(self, args, sc):
        return self.m(*args, **({"sc": sc} if sc is not None else {}))

    def __call__(self, x, t, pool, tokens, mask, sc=None):
        args = (x, t, pool, tokens, mask)
        if not self.ok:
            return self._eager(args, sc)
        ac = torch.is_autocast_enabled("cuda") if x.is_cuda else False
        key = tuple((a.shape, a.dtype) for a in args) + ((sc.shape, sc.dtype) if sc is not None else None, ac)
        if key not in self.graphs:
            try:
                st_args = tuple(a.clone() for a in args)
                st_sc = sc.clone() if sc is not None else None
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side), torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=ac,
                                                                              cache_enabled=False):
                    self._eager(st_args, st_sc)   # warm-up on the capture stream
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self.pool, stream=side), torch.no_grad(), \
                        torch.autocast("cuda", torch.bfloat16, enabled=ac, cache_enabled=False):
                    out = self._eager(st_args, st_sc)
                self.pool = graph.pool()
                self.graphs[key] = (graph, st_args, st_sc, out)
            except Exception as e:   # noqa: BLE001 - any failure: eager from here on, same values
                print(f"note: eval CUDA graphs off for this eval ({type(e).__name__}: {str(e)[:120]})", flush=True)
                self.reset()
                self.ok = False
                torch.cuda.empty_cache()
                return self._eager(args, sc)
        graph, st_args, st_sc, out = self.graphs[key]
        for d, a in zip(st_args, args):
            d.copy_(a)
        if st_sc is not None:
            st_sc.copy_(sc)
        graph.replay()
        return out.clone()

    def reset(self):
        self.graphs, self.pool = {}, None


class Evaluator:
    """Held-out losses and sample sheets on the EMA weights.

    loss/holdout_design   sprites of designs never seen in training (the main generalisation number)
    loss/holdout_sprite   unseen sprites of designs that are in training
    loss/train            up to 2,048 fixed training sprites, to read the train / held-out gap
    Every loss is the unweighted flow MSE at t = 0.1 ... 0.9 with fixed noise, averaged; text_gain/* is the loss
    with the empty caption minus the loss with the real one."""

    def __init__(self, a, pack, text, records, device, train, prompts=()):
        self.a, self.pack, self.text, self.device = a, pack, text, device
        self.bf16 = a.precision == "bf16"
        rng = np.random.default_rng(0)
        by = {k: [r for r in records if r["split"] == k] for k in D.SPLITS}
        self.sets = {"train": [train[i] for i in rng.choice(len(train), min(2048, len(train)), replace=False)],
                     "holdout_sprite": by["holdout_sprite"], "holdout_design": by["holdout_design"]}
        seen, self.design_rows = set(), []
        for r in by["holdout_design"]:
            if r["design"] not in seen:
                seen.add(r["design"])
                self.design_rows.append(r)
        self.design_rows = self.design_rows[:24]
        seen, self.seen_rows = set(), []
        for i in rng.permutation(len(train)):
            r = train[i]
            if r["design"] not in seen:
                seen.add(r["design"])
                self.seen_rows.append(r)
            if len(self.seen_rows) == 24:
                break
        self.prompts = list(prompts)
        if self.prompts:
            text.ids(self.prompts, D.size_template(32))   # strict: fail before step 0, not at the first sheet
        # --probes / --term-probe (the d62-1211 beta's evals): colour and word-order swaps, term swaps, probe sheets
        self.probes = bool(a.probes or a.term_probe)
        self.sw = P.swaps(records) if self.probes else {}
        self.term_sw = P.term_swaps(records) if a.term_probe else []
        self.by_n = {r["n"]: r for r in records}
        if self.probes:
            text.ids(P.probe_strings(records, terms=bool(a.term_probe)), D.size_template(32))   # strict, before step 0

    def losses(self, model, recs, strings, ts, bs=256, probe=False):
        """probe=True: swapped probe captions are cached with the 32 px template only, so they are scored with it."""
        out = []
        for s in range(0, len(recs), bs):
            part = recs[s:s + bs]
            x0 = self.pack.batch(torch.tensor([r["n"] for r in part], device=self.device))
            tm = [D.size_template(32) if probe else D.size_template(r.get("native", 32)) for r in part]
            tok, mask, pool = self.text.get(self.text.ids(strings[s:s + bs], tm))
            out.append(flow_loss(model, x0, tok, mask, pool, ts, seed=s, bf16=self.bf16))
        return torch.cat(out, 1)                                                  # [T, N]

    def run(self, model, step, out, images=True):
        # sample sheets (small batches, launch-bound) replay CUDA graphs: measured bit-identical, 2.6x faster; the
        # batch-256 losses are GPU-bound and stay plain eager calls
        graphed = None
        if images and os.environ.get("SOLSTICE_EVAL_GRAPHS", "1") != "0" and next(model.parameters()).is_cuda:
            graphed = GraphedEval(model, self.bf16)
        try:
            return self._run(model, step, out, images, graphed or model)
        finally:
            if graphed is not None:
                graphed.reset()
                torch.cuda.empty_cache()   # the graphs' memory goes back for training

    def _run(self, model, step, out, images=True, sheet_model=None):
        m = {"step": step}
        for k, recs in self.sets.items():
            if not recs:
                continue
            # only holdout_design is scored at t = 1.0 too (its by_t list); L keeps the 0.1-0.9 rows for every mean
            Lt = self.losses(model, recs, [D.prompt(r["row"], r["cell"]) for r in recs],
                             EVAL_TS if k == "holdout_design" else MEAN_TS)
            L = Lt[:len(MEAN_TS)]
            m[f"loss/{k}"] = float(L.mean())
            if k in ("holdout_design", "train"):
                Le = self.losses(model, recs, [""] * len(recs), MEAN_TS)
                m[f"text_gain/{k}"] = float(Le.mean() - L.mean())
            if k == "holdout_design":
                m["loss/holdout_design_by_t"] = [round(float(v), 5) for v in Lt.mean(1)]
                m["text_gain/holdout_design_hi_t"] = float(Le[5:].mean() - L[5:].mean())
                if self.probes:   # by source, as the beta logged it: azyg0s rows and the rest ("ours")
                    az = torch.tensor([r.get("source", "").startswith("azyg0s") for r in recs], device=L.device)
                    if az.any():
                        m["loss/holdout_design_azyg0s"] = float(L[:, az].mean())
                    if (~az).any():
                        m["loss/holdout_design_ours"] = float(L[:, ~az].mean())
        m.update(self.swap_metrics(model))
        if images:
            m.update(self.sheets(sheet_model or model, step, Path(out)) or {})
        return m

    def swap_metrics(self, model):
        """--probes: loss with a colour word replaced (colour) or two colour words exchanged (order) minus the loss
        with the true caption; --term-probe: the same with one term swapped for its pair (probes.TERM_PAIRS)."""
        m, ts = {}, [0.5, 0.7, 0.9]
        for kind, rows in self.sw.items():
            if not rows:
                continue
            recs = [self.by_n[n] for _, _, n in rows]
            Lt = self.losses(model, recs, [x for x, _, _ in rows], ts, probe=True).mean(0)
            Le = self.losses(model, recs, [y for _, y, _ in rows], ts, probe=True).mean(0)
            d = Le - Lt
            m[f"swap/{kind}_delta"] = float(d.mean())
            m[f"swap/{kind}_rel"] = float((d / Lt).mean())
            m[f"swap/{kind}_win"] = float((d > 0).float().mean())
            m[f"swap/{kind}_n"] = len(rows)
        if self.term_sw:
            # rows whose two captions encode the same (term past the token cut) give exactly 0 and are left out
            recs = [self.by_n[r[2]] for r in self.term_sw]
            d = (self.losses(model, recs, [r[1] for r in self.term_sw], ts, probe=True).mean(0)
                 - self.losses(model, recs, [r[0] for r in self.term_sw], ts, probe=True).mean(0))
            live = d != 0
            m["swap/term_win"] = float((d[live] > 0).float().mean()) if live.any() else float("nan")
            m["swap/term_delta"] = float(d[live].mean()) if live.any() else float("nan")
            m["swap/term_n"] = int(live.sum())
            m["swap/term_cut"] = int((~live).sum())
            by = {}
            for (_, _, _, x, y), di in zip(self.term_sw, d.tolist()):
                if di != 0:
                    w = by.setdefault(f"{x}>{y}", [0, 0])
                    w[0] += di > 0
                    w[1] += 1
            m["swap/term_by_pair"] = {k: [round(w / n, 3), n] for k, (w, n) in by.items()}
        return m

    def probe_sheets(self, model, step, out, design_gens):
        """--probes: binding (16 prompts x 8 seeds, scored), accept and structure (8 seeds), bare names (4 seeds),
        judged by eye across checkpoints with fixed seeds; pixel statistics of the held-out design samples."""
        res, tm = {}, D.size_template(32)
        pp = P.pair_prompts()
        ids = self.text.ids([p for p, _, _ in pp], tm)
        gens = [D.decode(sample(model, self.text, ids, seed=100 + s, bf16=self.bf16)) for s in range(8)]
        cells, ok, total, hit_b = [], 0, 0, 0
        for i, (_, ca, cb) in enumerate(pp):
            for g in gens:
                bound, _, sb = P.score_binding(g[i], ca, cb)
                ok += bound
                hit_b += sb > 0.05
                total += 1
                cells.append(g[i])
        grid(cells, 16).save(out / f"binding_{step:06d}.png")
        res["binding/bound"] = ok / total
        res["binding/object_colour_present"] = hit_b / total
        for name, prompts, seed0, n in (("accept", P.ACCEPT, 200, 8), ("structure", P.STRUCTURE, 300, 8), ("bare", P.BARE, 400, 4)):
            ids = self.text.ids(prompts, tm)
            gens = [D.decode(sample(model, self.text, ids, seed=seed0 + s, bf16=self.bf16)) for s in range(n)]
            grid([g[i] for i in range(len(prompts)) for g in gens], 16).save(out / f"{name}_{step:06d}.png")
            (out / f"{name}_prompts.txt").write_text("\n".join(prompts))
        if design_gens is not None:
            g0 = design_gens[0]
            res["pixels/colours_per_sprite"] = float(np.mean([len(np.unique(x[x[..., 3] > 0][:, :3], axis=0)) for x in g0]))
            res |= {f"pixels/{k}": v for k, v in P.pixel_stats(g0).items()}
        return res

    def sheets(self, model, step, out):
        """heldout_designs / seen_designs: original | 5 generations for up to 24 designs; prompts: 8 seeds each;
        with --probes the probe sheets too. Returns the probe metrics ({} without --probes)."""
        design_gens = None
        for name, rows in (("heldout_designs", self.design_rows), ("seen_designs", self.seen_rows)):
            if not rows:
                continue
            strings = [D.prompt(r["row"], r["cell"]) for r in rows]
            ids = self.text.ids(strings, [D.size_template(r.get("native", 32)) for r in rows])
            gens = [D.decode(sample(model, self.text, ids, seed=s, bf16=self.bf16)) for s in range(5)]
            if name == "heldout_designs":
                design_gens = gens
            cells = []
            for i, r in enumerate(rows):
                cells.append(D.decode(self.pack.batch(torch.tensor([r["n"]], device=self.device)))[0])
                cells += [g[i] for g in gens]
            grid(cells, 12).save(out / f"{name}_{step:06d}.png")
            (out / f"{name}_{step:06d}.txt").write_text("\n".join(strings))
        if self.prompts:
            ids = self.text.ids(self.prompts, D.size_template(32))
            gens = [D.decode(sample(model, self.text, ids, seed=300 + s, bf16=self.bf16)) for s in range(8)]
            grid([g[i] for i in range(len(self.prompts)) for g in gens], 16).save(out / f"prompts_{step:06d}.png")
            (out / "prompts.txt").write_text("\n".join(self.prompts))
        return self.probe_sheets(model, step, out, design_gens) if self.probes else {}


# --- checkpoints --------------------------------------------------------------------------------------
def load_init(path):
    """Weights to start a fine-tune from: a .safetensors Regular model, or a .pt holding EMA weights under "ema"."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(path))
    saved = torch.load(path, map_location="cpu", weights_only=False)
    return {k.removeprefix("module."): v for k, v in saved["ema"].items() if k != "n_averaged"}


def save_ema(module, path, config, config_name, run, step, decay):
    """EMA weights as a Regular-model .safetensors that generate.py and train_lora.py --checkpoint load."""
    ctor, sampling = config["constructor"], config.get("sampling", {})
    sd = {k: v.detach().float().cpu().contiguous() for k, v in module.state_dict().items()}
    native = {"architecture": "SolsticeGenerator", "model_kind": "teacher", "weights": "ema", "guidance_distilled": "false",
              "pred": ctor.get("pred", "v"), "self_cond": "true" if ctor.get("self_cond") else "false",
              "config": config_name, "sampling_steps": str(sampling.get("teacher_steps", 30)),
              "sampler": sampling.get("solver", "heun"), "step": str(step), "run": run, "size": config.get("size"),
              "note": f"EMA {decay} at step {step}"}
    if module.size != 32:
        native["image_size"] = str(module.size)   # generate.py draws at this size
    SM.save_safetensors(sd, path, SM.checkpoint_metadata(native, title=f"{run} step {step}"))


def save_state(path, step, model, ema, ema2, opt_m, opt_a):
    """The full training state for --resume, written to a temporary file and renamed."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"step": step, "model": model.state_dict(), "ema": ema.state_dict(),
                "ema2": ema2.state_dict() if ema2 is not None else None,
                "opt_m": opt_m.state_dict(), "opt_a": opt_a.state_dict()}, tmp)
    os.replace(tmp, path)


def load_state(path, model, ema, ema2, opt_m, opt_a):
    """Restore a state file; returns its step. A state saved without a second EMA starts it from the first EMA."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(st["model"])
    ema.load_state_dict(st["ema"])
    if ema2 is not None:
        ema2.load_state_dict(st["ema2"] if st.get("ema2") is not None else st["ema"])
    opt_m.load_state_dict(st["opt_m"])
    opt_a.load_state_dict(st["opt_a"])
    return st["step"]


def save_sizes(model, a):
    """(bytes of one EMA file, bytes of the state file)."""
    n = sum(p.numel() for p in model.parameters())
    mu = sum(p.numel() for p in muon_params(model))
    emas = 2 if a.ema2 else 1
    return 4 * n, 4 * n * (1 + emas) + 4 * mu + 8 * (n - mu)


def count_saves(a):
    cool = cooldown_start(a)
    steps = range(a.start_step, a.steps)
    return 1 + sum(1 for s in steps if (a.save_every and s > 0 and s % a.save_every == 0)
                   or (a.save_every_cooldown and s >= cool and s % a.save_every_cooldown == 0))


def count_evals(a):
    cool = cooldown_start(a)
    return 1 + sum(1 for s in range(max(1, a.start_step), a.steps) if s % a.eval_every == 0
                   or (a.eval_every_cooldown and s >= cool and s % a.eval_every_cooldown == 0))


# --- hardware -----------------------------------------------------------------------------------------
# Peak GPU memory of a training step of the d62 layout against the micro-batch, bf16, measured: 5.0 / 8.8 / 16.2 /
# 30.9 GB at micro-batch 16 / 32 / 64 / 128 without torch.compile, 33.9 GB at 256 with it. Used only to pick a
# starting --accum; a step that still runs out of memory doubles --accum and retries.
GB_FIXED, GB_PER_SPRITE, GB_PER_SPRITE_COMPILED = 1.5, 0.23, 0.127


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_accum(batch, device, nparam=61.56e6, compiled=False, free_gb=None, size=32):
    """The smallest power-of-two split of `batch` whose micro-batch should fit the free GPU memory."""
    if device.type != "cuda" and free_gb is None:
        return 1
    free = torch.cuda.mem_get_info(device)[0] / 2**30 if free_gb is None else free_gb
    accum = 1
    per = (GB_PER_SPRITE_COMPILED if compiled else GB_PER_SPRITE) * max(0.25, nparam / 61.56e6) * (size / 32) ** 2
    while batch % (accum * 2) == 0 and GB_FIXED + per * (batch // accum) > 0.9 * free:
        accum *= 2
    return accum


def hours(seconds):
    return f"{seconds / 3600:.1f} h" if seconds >= 5400 else f"{seconds / 60:.0f} min"


# --- arguments ----------------------------------------------------------------------------------------
def parser():
    S = argparse.SUPPRESS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, argument_default=S)
    B = argparse.BooleanOptionalAction
    p.add_argument("--data", help="a folder of 32x32 RGBA PNGs with captions, or a pack (build_pack.py)")
    p.add_argument("--out", help="run folder")
    p.add_argument("--preset", choices=["finetune", "scratch", "d62-1211", "manual"],
                   help="default: finetune with --init, else scratch")
    p.add_argument("--resume", metavar="RUN_DIR", help="continue this run from its state.pt with its saved settings (flags given now still win)")
    p.add_argument("--dry-run", action="store_true", help="check the data, build the text cache, print the plan, time a few steps; no training")
    p.add_argument("--overwrite", action="store_true", help="start again in an --out folder that already holds a run")
    p.add_argument("--model", help="model config name in configs/ (default d62-1224, 1.0; finetune starts from its weights)")
    p.add_argument("--config", help="a model config file instead of --model")
    p.add_argument("--size", type=int, help="sprite size in pixels, a multiple of 4: stretches the model's 32x32 positions over a larger canvas [32]")
    p.add_argument("--cache", help="text cache folder (default: <data>/text_cache); built or topped up automatically")
    p.add_argument("--no-cache-build", action="store_true", help="never load the text encoder: a caption missing from the cache is an error")
    p.add_argument("--cache-batch", type=int, help="strings per text-encoder batch while building the cache (256)")
    p.add_argument("--cache-in-ram", action="store_true", help="read the text cache into RAM instead of memory-mapping it")
    p.add_argument("--device", help="auto (default), cuda, cuda:1, mps, cpu")
    p.add_argument("--precision", choices=["auto", "bf16", "fp32"], help="autocast precision of the model passes (auto: bf16 on CUDA, else fp32)")
    p.add_argument("--compile", action=B, help="torch.compile the model: faster steps after a slow first one (off, except in the d62-1211 preset)")
    p.add_argument("--ckpt", action="store_true", help="gradient checkpointing in the 8x8 core (less memory, slower)")
    p.add_argument("--accum", type=int, help="split each batch into this many micro-batches (default 0: picked from free GPU memory)")
    p.add_argument("--seed", type=int, help="model init, batch order, noise, held-out split (0)")
    g = p.add_argument_group("fine-tune and resume")
    g.add_argument("--init", help="start from these weights: a release name (d62-1224) or a .safetensors Regular model")
    g.add_argument("--init-drop-text", action="store_true", help="with --init: keep the fresh text projections and pooled-text MLP")
    g.add_argument("--rewarm", type=int, help="with --init: ramp the rate linearly over this many steps from --start-step, in place of --warmup")
    g.add_argument("--start-step", type=int, help="with --init: the step number to continue the schedule from")
    g.add_argument("--resume-state", help="a state.pt to resume exactly (weights, EMAs, optimizers, step); --resume RUN_DIR sets it for you")
    g = p.add_argument_group("optimizers and schedule (plain defaults in brackets; presets change them)")
    g.add_argument("--steps", type=int, help="[12000]")
    g.add_argument("--batch", type=int, help="sprites per optimizer step [256]")
    g.add_argument("--muon-lr", type=float, help="[0.015]")
    g.add_argument("--adamw-lr", type=float, help="[3e-4]")
    g.add_argument("--warmup", type=int, help="[1000]")
    g.add_argument("--cooldown-from", type=int, help="start the cooldown at this step and end it at --cooldown-floor [0: cosine over the last 15%% to 1/30]")
    g.add_argument("--cooldown-floor", type=float, help="with --cooldown-from: the final rate as a fraction of the full rate [1/30]")
    g.add_argument("--cooldown-shape", choices=["cosine", "restarts"], help="[cosine]")
    g.add_argument("--restart-cycles", type=int, help="[3]")
    g.add_argument("--restart-decay", type=float, help="[0.5]")
    g.add_argument("--wd-const", action="store_true", help="keep rate x weight decay at its full-rate value while the rate changes")
    g.add_argument("--ema", type=float, help="EMA decay; evals, sheets and ema_*.safetensors use these weights [0.999]")
    g.add_argument("--ema2", type=float, help="a second EMA decay kept alongside, saved as ema2_*.safetensors [0: off]")
    g.add_argument("--t-mean", type=float, help="logit-normal mean of t; > 0 = toward noise [0]")
    g.add_argument("--t-std", type=float, help="[1.0]")
    g.add_argument("--t-mean-until", type=int, help="step at which --t-mean switches to 0 [0: never]")
    g.add_argument("--t-mean-ramp", help="START,END: --t-mean ramps linearly to 0 between these steps")
    g = p.add_argument_group("data and captions")
    g.add_argument("--holdout", type=float, help="share of designs held out for evals when the data has no splits [0.02]; 0 = none")
    g.add_argument("--p-row", type=float, help="share of samples trained on the design row [0.2]")
    g.add_argument("--p-short", type=float, help="share trained on a short form of the caption [0]")
    g.add_argument("--p-reorder", type=float, help="share trained on a reordered variant of the caption [0]")
    g.add_argument("--reorder-variants", help=f"variants file for --p-reorder [<data>/{D.REORDER_FILE}]")
    g.add_argument("--p-empty", type=float, help="share trained on the empty caption, for guidance [0.1]")
    g.add_argument("--flip", choices=["aware", "all", "off"],
                   help="mirror sprites with p = 0.5 (and their captions): aware = not where the caption mentions writing [aware]")
    g.add_argument("--source-weights", help='sampling weight per record source prefix, e.g. "old-set=1,default=2"')
    g.add_argument("--upweight-ids", help="jsonl of {id}: train records with these ids are drawn --upweight times as often")
    g.add_argument("--upweight", type=float)
    g.add_argument("--design-frac", type=float, help="train on this share of the training designs (whole designs) [1]")
    g = p.add_argument_group("saving, evals and logs")
    g.add_argument("--save-every", type=int, help="every N steps: ema_<step>.safetensors and state.pt [0: only at the end]")
    g.add_argument("--save-every-cooldown", type=int, help="also save every N steps once the cooldown has started")
    g.add_argument("--eval-every", type=int, help="[3000]")
    g.add_argument("--eval-every-cooldown", type=int, help="also eval (with sheets) every N steps once the cooldown has started")
    g.add_argument("--images-every", type=int, help="sheets every N steps [every second eval]")
    g.add_argument("--no-sheets", action="store_true", help="evals without sample sheets")
    g.add_argument("--prompts", help='a text file of prompts for the prompt sheet, or "none" [a built-in list of 16]')
    g.add_argument("--probes", action=B, help="the d62-1211 evals as well: colour / word-order swap losses, held-out "
                   "loss by source, binding / accept / structure / bare-name sheets, pixel statistics (solstice_probes.py)")
    g.add_argument("--term-probe", action=B, help="with --probes: also score term swaps (solstice_probes.TERM_PAIRS); implies --probes")
    g.add_argument("--baseline", help="a metrics json (a dict of eval values); every eval also logs vs_base/<key> = ours minus it (re-read each eval)")
    g.add_argument("--log-every", type=int, help="[100]")
    g.add_argument("--wandb", action="store_true")
    g.add_argument("--wandb-project")
    return p


def resolve_args(argv=None):
    """(args, given): flags over the resumed run's settings or the preset, over the plain defaults. The preset's
    data-dependent values are filled in by apply_preset() once the data has been read."""
    given = vars(parser().parse_args(argv))
    base = dict(DEFAULTS)
    if given.get("resume"):
        run = Path(given["resume"])
        if not (run / "state.pt").exists() or not (run / "config.json").exists():
            raise SystemExit(f"--resume {run}: no state.pt + config.json there (a run saves them at its first --save-every step)")
        base |= json.loads((run / "config.json").read_text())
        base |= {"out": str(run), "resume_state": str(run / "state.pt"), "preset": "manual", "overwrite": False, "dry_run": False}
    a = argparse.Namespace(**(base | given))
    a.resume = given.get("resume", "")
    for k in ("data", "out"):
        if not getattr(a, k, None):
            raise SystemExit(f"--{k} is required")
    if not getattr(a, "preset", None):
        a.preset = "finetune" if a.init else "scratch"
    return a, given


def apply_preset(a, given, n_train):
    """Fill in the preset's values (never over a flag that was given); returns what the preset set."""
    vals = preset_values(a.preset, n_train, given.get("batch", 256))
    if a.preset == "finetune" and not a.init:
        vals["init"] = given.get("model", DEFAULTS["model"])
    used = {k: v for k, v in vals.items() if k not in given}
    for k, v in used.items():
        setattr(a, k, v)
    return used


# --- train --------------------------------------------------------------------------------------------
class Prefetch:
    """Runs make() over and over in one background thread, `depth` results ahead; next() returns them in order. The
    batch draws (generator g) happen in that thread, one batch after another, so the batch sequence is the same as
    drawing them inline; only the cpu work (picks, caption draws, text-cache reads into pinned memory) moves off the
    step's critical path."""

    def __init__(self, make, depth=3):
        self.make, self.q, self.done = make, queue.Queue(depth), False
        self.thread = threading.Thread(target=self._run, daemon=True, name="batch-prefetch")
        self.thread.start()

    def _run(self):
        while not self.done:
            try:
                item = self.make()
            except BaseException as e:   # handed to next(), which raises it in the training thread
                item = e
            while not self.done:
                try:
                    self.q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue
            if isinstance(item, BaseException):
                return

    def next(self):
        item = self.q.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self.done = True
        self.thread.join(timeout=10)


def train(a, given=None):
    given = given or {}
    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    if a.precision == "auto":
        a.precision = "bf16" if device.type == "cuda" else "fp32"
    bf16 = a.precision == "bf16"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out)
    if not a.resume_state and not a.overwrite and not a.dry_run and (out / "state.pt").exists():
        raise SystemExit(f"{out} already holds a run: continue it with --resume {out}, or pass --overwrite to start again")

    # 1. data: read, validate, split
    if a.size < 32 or a.size % 4:
        raise SystemExit(f"--size {a.size}: give a multiple of 4, 32 or more")
    if a.size != 32 and (a.probes or a.term_probe):
        raise SystemExit("--probes and --term-probe read 32x32 sprites; leave them out with --size")
    records, pack, info = D.load_data(a.data, device, a.seed, a.holdout, a.size)
    train_recs = [r for r in records if r["split"] == "train"]
    if a.design_frac < 1:
        train_recs = design_subset(train_recs, a.design_frac)
        print(f"design-frac {a.design_frac}: {len(train_recs)} sprites, {len({r['design'] for r in train_recs})} designs", flush=True)
    print(f"data: {info['sprites']} sprites ({info['kind']}), train {len(train_recs)} in {info['train_designs']} designs, "
          f"held-out designs {info['splits']['holdout_design']}, held-out sprites {info['splits']['holdout_sprite']}", flush=True)
    preset = apply_preset(a, given, len(train_recs)) if not a.resume_state or a.preset != "manual" else {}
    if a.init:
        a.init = str(resolve_weights(a.init))
    if a.batch > 4 * len(train_recs):
        print(f"note: batch {a.batch} is over four times the {len(train_recs)} training sprites; every step repeats sprites", flush=True)
    config, config_name = load_config(a)
    out.mkdir(parents=True, exist_ok=True)
    if info["kind"] == "folder":
        (out / "splits.json").write_text(json.dumps({r["file"]: r["split"] for r in records}, indent=0))

    # 2. text cache: build or top up, then the encoder is gone
    a.cache = a.cache or str(Path(a.data) / "text_cache")
    prompts = [] if a.prompts == "none" else ([x.strip() for x in open(a.prompts) if x.strip()] if a.prompts else DEFAULT_PROMPTS)
    cache_info = TC.ensure_cache(a.cache, needed_strings(records, a, prompts), device, a.cache_batch, build=not a.no_cache_build)
    text = TC.TextCache(a.cache, device, mmap=not a.cache_in_ram)

    # 3. model, EMAs, optimizers
    model = build_model(config, text).to(device)
    if a.init:
        sd = load_init(a.init)
        if a.init_drop_text:
            sd = {k: v for k, v in sd.items() if not k.startswith(("text_proj", "pool_mlp"))}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print("init from", Path(a.init).name, "missing", missing, "unexpected", unexpected, flush=True)
    if a.size != 32:
        model.resize(a.size)
    nparam = sum(p.numel() for p in model.parameters())
    report = param_report(model)
    model.checkpoint = a.ckpt
    ema = make_ema(model, a.ema)
    ema2 = make_ema(model, a.ema2) if a.ema2 else None
    opt_m, opt_a = make_optimizers(model, a)
    if a.rewarm_from is None:
        a.rewarm_from = a.start_step
    if a.resume_state:
        a.start_step = load_state(a.resume_state, model, ema, ema2, opt_m, opt_a) + 1
        print(f"resume: {Path(a.resume_state).name}, continuing at step {a.start_step}", flush=True)
    if not a.accum:
        a.accum = pick_accum(a.batch, device, nparam, a.compile, size=a.size)
    fwd = torch.compile(model) if a.compile else model

    # 4. the plan: every resolved value, printed and saved
    ema_bytes, state_bytes = save_sizes(model, a)
    saves, evals = count_saves(a), count_evals(a)
    disk = saves * ema_bytes * (2 if a.ema2 else 1) + state_bytes
    plan = {"preset": a.preset, "preset_set": preset, "device": str(device), "precision": a.precision,
            "params_m": report, "train_sprites": len(train_recs), "train_designs": len({r["design"] for r in train_recs}),
            "passes_over_data": round(a.steps * a.batch / max(1, len(train_recs)), 1), "micro_batch": a.batch // a.accum,
            "saves": saves, "evals": evals, "disk_gb_checkpoints": round(disk / 2**30, 2),
            "text_cache": {"folder": a.cache, "strings": cache_info["strings"], "added": cache_info["added"],
                           "build_min": round(cache_info["seconds"] / 60, 1),
                           "disk_gb": round(cache_info["strings"] * TC.BYTES_PER_STRING / 2**30, 2)}}
    cfg = {k: v for k, v in vars(a).items() if k not in ("resume", "dry_run", "overwrite")}
    print("settings:", json.dumps(cfg), flush=True)
    print("plan:", json.dumps(plan), flush=True)
    if not a.dry_run:
        (out / "config.json").write_text(json.dumps(cfg, indent=1))
        (out / "plan.json").write_text(json.dumps(plan, indent=1))
        (out / "model_config.json").write_text(json.dumps(config, indent=1))
        (out / "params.json").write_text(json.dumps(report))

    # 5. caption tables (strict lookups), flips, sampling weights, evaluator
    tr_n = torch.tensor([r["n"] for r in train_recs])
    tr_t = [D.size_template(r.get("native", 32)) for r in train_recs]
    variants = D.load_variants(a.data, a.reorder_variants) if a.p_reorder > 0 else {}
    caps = caption_ids(train_recs, text, tr_t, a.p_short, a.p_reorder, variants)
    print("example caption:", repr(text.strings[int(caps["prompt"][0])]), flush=True)
    tr_flip = torch.tensor([D.flip_ok(r, a.flip) for r in train_recs])
    print(f"flip ({a.flip}): {int(tr_flip.sum())} of {len(train_recs)} train sprites may be mirrored", flush=True)
    tr_src = [r.get("source", "") for r in train_recs]
    src_names = sorted(set(tr_src))
    tr_src_id = torch.tensor([src_names.index(x) for x in tr_src])
    src_seen = torch.zeros(len(src_names), dtype=torch.long)
    tr_weight = sample_weights(train_recs, a)
    ev = Evaluator(a, pack, text, records, device, train_recs, prompts)
    run = None
    if a.wandb and not a.dry_run:
        import wandb
        run = wandb.init(project=a.wandb_project, name=out.name, config={**cfg, "params": nparam}, dir=str(out))
    g = torch.Generator().manual_seed(a.seed + a.start_step)   # batch order and caption draws; a new stream on resume
    logf = None if a.dry_run else open(out / "log.jsonl", "a")
    cool = cooldown_start(a)
    last_eval = {}
    t0 = time.time()
    timed = [None, 0]          # (time, step) from which the speed is measured: after the first steps
    stop = min(a.steps, a.start_step + 4) if a.dry_run else a.steps

    def save(step, final=False):
        need = state_bytes + ema_bytes * (2 if a.ema2 else 1) * (2 if final else 1)
        free = shutil.disk_usage(out).free
        if free < 1.1 * need:
            print(f"WARNING: step {step} not saved: {free / 2**30:.1f} GB free in {out}, the save needs "
                  f"{need / 2**30:.1f} GB. Free some space; training continues.", flush=True)
            return False
        names = [f"ema_{step:06d}.safetensors"] + (["ema.safetensors"] if final else [])
        for name in names:
            save_ema(ema.module, out / name, config, config_name, out.name, step, a.ema)
            if ema2 is not None:
                save_ema(ema2.module, out / name.replace("ema", "ema2", 1), config, config_name, out.name, step, a.ema2)
        save_state(out / "state.pt", step, model, ema, ema2, opt_m, opt_a)
        return True

    def next_batch():
        # the step's draws from g, in the order of the inline loop this replaces: pick, then the caption draws
        if tr_weight is None:
            pick = torch.randint(len(train_recs), (a.batch,), generator=g)
        else:
            pick = torch.multinomial(tr_weight, a.batch, replacement=True, generator=g)
        sid, flip, _ = draw_captions(caps, pick, g, a.p_row, a.p_short, a.p_empty, tr_flip[pick], a.p_reorder)
        n_pick = tr_n[pick]
        return pick, flip.pin_memory() if device.type == "cuda" else flip, \
            n_pick.pin_memory() if device.type == "cuda" else n_pick, text.host(sid)

    batches = Prefetch(next_batch)
    step = a.start_step - 1
    while True:
        step += 1
        if step > stop:
            break
        dense_eval = bool(a.eval_every_cooldown) and step >= cool and step % a.eval_every_cooldown == 0
        if (step % a.eval_every == 0 or step == a.steps or dense_eval) and not a.dry_run:
            if step > 0 or a.init:
                images = not a.no_sheets and (step == a.steps or dense_eval or step % (a.images_every or 2 * a.eval_every) == 0)
                te = time.time()
                m = ev.run(ema.module, step, out, images=images)
                m["time_min"] = (time.time() - t0) / 60
                m["gates"] = [round(float(b.cross_gate.detach()), 3) for b in ema.module.dit_blocks()]
                if src_seen.sum() > 0:
                    m["sample_share"] = {n: round(float(c) / float(src_seen.sum()), 4) for n, c in zip(src_names, src_seen)}
                if a.baseline and Path(a.baseline).exists():
                    base = json.loads(Path(a.baseline).read_text())
                    for k in ("loss/holdout_design", "loss/holdout_design_ours", "loss/holdout_design_azyg0s",
                              "loss/holdout_sprite", "swap/colour_win", "swap/order_win", "binding/bound", "text_gain/holdout_design"):
                        if k in m and k in base:
                            m[f"vs_base/{k}"] = round(m[k] - base[k], 5)
                with open(out / "metrics.jsonl", "a") as fh:
                    fh.write(json.dumps(m) + "\n")
                last_eval = m
                print(f"eval {step}: " + "  ".join(f"{k.split('/')[1].replace('_', ' ')} {m[k]:.4f}" for k in
                                                   ("loss/holdout_design", "loss/holdout_sprite", "loss/train") if k in m)
                      + (f"  text gain {m['text_gain/holdout_design']:.4f}" if "text_gain/holdout_design" in m else "")
                      + f"  ({time.time() - te:.0f} s{', sheets written' if images else ''})", flush=True)
                if timed[0] is not None:
                    timed[0] += time.time() - te      # evals do not count toward the step speed
                if run:
                    import wandb
                    run.log(wandb_scalars(m), step=step)
                    for f in sorted(out.glob(f"*_{step:06d}.png")):
                        run.log({f.stem.rsplit("_", 1)[0]: wandb.Image(str(f))}, step=step)
        if step == stop:
            break
        f = lr_factor(step, a)
        for gr in opt_m.param_groups:
            gr["lr"] = a.muon_lr * f
            if a.wd_const:   # lr x weight decay held at its stable-phase value while the rate anneals
                gr["weight_decay"] = 0.01 / max(f, 1e-6)
        for gr in opt_a.param_groups:
            gr["lr"] = a.adamw_lr * f
            if a.wd_const:
                gr["weight_decay"] = 0.01 / max(f, 1e-6)
        pick, flip, n_pick, held = batches.next()
        src_seen += torch.bincount(tr_src_id[pick], minlength=len(src_names))
        flip = flip.to(device, non_blocking=True)   # pinned: no wait for the previous step's kernels
        x0 = pack.batch(n_pick.to(device, non_blocking=True), flip)
        tok, mask, pool = text.to_device(held)
        t = torch.sigmoid(t_mean_at(step, a) + a.t_std * torch.randn(a.batch, device=device)).clamp(1e-4, 1 - 1e-4)
        eps = torch.randn_like(x0)
        xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
        sc = None
        if model.self_cond:   # half the batch sees its own (no-grad) x0 estimate, the other half zeros
            with torch.no_grad(), autocast(device, bf16):
                v0 = fwd(xt, t, pool, tok, mask, sc=torch.zeros_like(xt))
            est = (xt - t[:, None, None, None] * v0.float()).clamp(-1, 1)
            use = (torch.rand(a.batch, device=device) < 0.5)[:, None, None, None]
            sc = torch.where(use, est, torch.zeros_like(est))
        while True:
            opt_m.zero_grad(set_to_none=True)
            opt_a.zero_grad(set_to_none=True)
            loss, v, l = 0.0, None, None
            try:
                for part in torch.arange(a.batch, device=device).chunk(a.accum):
                    # --accum k: the same step in k micro-batches (equal chunks: the mean of chunk means is the batch mean)
                    with autocast(device, bf16):
                        v = fwd(xt[part], t[part], pool[part], tok[part], mask[part], **({"sc": sc[part]} if sc is not None else {}))
                    l = (D.channel_weights(x0[part]) * (v.float() - (eps - x0)[part]) ** 2).mean() / a.accum
                    l.backward()
                    loss = loss + l.detach()
                break
            except OOM:
                if "accum" in given or a.batch % (a.accum * 2) or step - a.start_step > 20:
                    raise
                v = l = None
                a.accum *= 2
                torch.cuda.empty_cache()
                print(f"out of GPU memory: retrying with --accum {a.accum} (micro-batch {a.batch // a.accum})", flush=True)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        loss_f, gn_f = float(loss), float(gn)
        if not (math.isfinite(loss_f) and math.isfinite(gn_f)):
            # stop before the optimizers apply it: weights and state.pt stay as they were at the last save
            print(f"STOPPED at step {step}: the loss or its gradient is not finite (loss {loss_f}, gradient norm {gn_f}). "
                  f"Nothing was saved from this step; state.pt holds the last good save"
                  + (f" (continue with --resume {out}, e.g. at lower rates)" if (out / "state.pt").exists() else "") + ".", flush=True)
            if logf:
                logf.close()
            batches.close()
            raise SystemExit(2)
        opt_m.step()
        opt_a.step()
        ema_update(ema, model, a.ema)
        if ema2 is not None:
            ema_update(ema2, model, a.ema2)
        if a.dry_run:
            if step == a.start_step + 1:
                timed[:] = [time.time(), step]
            continue
        dense = a.save_every_cooldown and step >= cool and step % a.save_every_cooldown == 0
        if (a.save_every and step > 0 and step % a.save_every == 0) or dense:
            save(step)
        if timed[0] is None and step >= a.start_step + (20 if a.compile else 2):
            timed[:] = [time.time(), step]
        if step % a.log_every == 0:
            row = {"step": step, "loss": loss_f, "grad_norm": gn_f, "lr": f}
            sps = (time.time() - timed[0]) / (step - timed[1]) if timed[0] is not None and step > timed[1] else None
            if sps:
                row["s_per_step"] = round(sps, 4)
            logf.write(json.dumps(row) + "\n")
            logf.flush()
            mem = f"  {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB" if device.type == "cuda" else ""
            held = f"  held-out {last_eval['loss/holdout_design']:.4f} @{last_eval['step']}" if "loss/holdout_design" in last_eval else ""
            speed = f"  {sps:.2f} s/step  ETA {hours(sps * (a.steps - step))}" if sps else ""
            print(f"step {step}/{a.steps}  loss {loss_f:.4f}  grad {gn_f:.2f}  lr x{f:.3f}{held}{speed}{mem}", flush=True)
            if run:
                run.log({"train/loss": loss_f, "train/grad_norm": gn_f, "train/lr": f}, step=step)

    batches.close()
    if a.dry_run:
        dt = (time.time() - timed[0]) / max(1, step - 1 - timed[1]) if timed[0] is not None and step - 1 > timed[1] else None
        mem = f", peak GPU memory {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB" if device.type == "cuda" else ""
        print(f"\ndry run OK: data and text cache are ready; {step - a.start_step} trial steps ran at micro-batch "
              f"{a.batch // a.accum}{mem}.", flush=True)
        if dt:
            print(f"about {dt:.2f} s/step without torch.compile -> about {hours(dt * (a.steps - a.start_step))} for the "
                  f"{a.steps - a.start_step} steps, plus {evals} evals; checkpoints need about {disk / 2**30:.1f} GB in {out}.", flush=True)
        return plan
    # the last step evaluates and ends the run: write the final EMA (also under its step) and a resumable state
    saved = save(step, final=True)
    logf.close()
    if run:
        run.finish()
    print(f"\ndone: {step} steps in {hours(time.time() - t0)}."
          + (f" Held-out design loss {last_eval['loss/holdout_design']:.4f}." if "loss/holdout_design" in last_eval else ""), flush=True)
    if saved:
        extra = "" if config_name.startswith("configs/") or config_name == "config.json" else (
            f"\n(generate.py finds a model config by the name in the file's metadata, {config_name}: keep your config under configs/)")
        print(f"The model is {out / 'ema.safetensors'} (EMA weights; earlier saves are ema_<step>.safetensors).\n"
              f"  generate:      python generate.py {out / 'ema.safetensors'} --prompt \"red potion bottle\" --output potion.png\n"
              f"  train a LoRA:  python train_lora.py train --checkpoint {out / 'ema.safetensors'} --data my-style --out runs/my-lora\n"
              f"  pick a save:   compare the sheets and metrics.jsonl across steps; the last save is not always the best{extra}", flush=True)
    return plan


def main(argv=None):
    a, given = resolve_args(argv)
    return train(a, given)


if __name__ == "__main__":
    main()
    sys.exit(0)
