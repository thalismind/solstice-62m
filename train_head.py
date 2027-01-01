"""Train a size head for a Solstice teacher: a small network around the frozen 32x32 model that draws another size.

A 64 px head redraws a 32x32 sprite at 64x64 and keeps its design; a 16 px head draws 16x16 sprites from text. The
32x32 model and the text encoder stay frozen and only the new layers train (about 2.5M parameters, a 10 MB file).

    # 1. 64 px: a folder with pairs.jsonl, one line per picture (paths inside the folder):
    #    {"target": "64/apple.png", "sprite": "32/apple.png", "caption": "red apple, front view"}
    python train_head.py train --data my-pairs --out runs/my-head64 --val-frac 0.02 --compile reduce-overhead

    # 2. look at it: 32x32 sprite, the head's 64x64, and the 64x64 from the set
    python train_head.py sheet --head runs/my-head64/head.safetensors --data my-pairs --out sheet.png

    # 3. 16 px: the same, with 16x16 targets ("sprite" is not needed)
    python train_head.py train --size 16 --data my-16px --out runs/my-head16 --val-frac 0.02

How it works. The noisy 64x64 picture, averaged 2x2, is a valid noisy 32x32 picture at a lower noise level, so the
frozen model runs on it unchanged. The head reads the 64x64 picture with a few convolution blocks, adds what it sees
to the model's first layer, and turns the model's last 32x32 features into a correction on top of its enlarged
estimate. A 16x16 picture goes the other way: enlarged 2x, with noise added inside each 2x2 block, it is a valid noisy
32x32 picture at a higher noise level.

Anchoring (64 px). When a 64 px head draws, the 2x2 averages of its estimate are held to the 32x32 sprite while
t >= 0.25, which keeps the design. Training does the same with the pair's 32x32 sprite, so the head learns the detail
above it. --no-anchor trains without it.

Every picture of a design (other seeds, other versions) belongs on the same side of the validation split: list the
keys of the held-out pairs in a file and pass it as --val-list when the set has more than one picture per design.

The saved files hold the head's layers only (an EMA of the weights) and use the same names as the published heads, so
those repositories' sampling scripts load them, and --init-head continues from a published or an earlier head.
16 px training (--size 16) has so far been tested only on the CPU with a toy model, not in a full run. The published
16 px head came from a separate script.

There is no resume of a stopped run. Dependencies: the same as train_lora.py.
"""
import argparse
import json
import math
import os as _os
import sys as _sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:   # as in train_lora.py
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import generate as G
import solstice_colours as SC
import solstice_metadata as SM
import train_lora as TL
from model import ConvResBlock, PhaseConv, sinusoidal

SIZES = (64, 16)
SHIFTS = {64: 1.0, 16: 0.5}   # default flow shift of the training t


# --- the heads --------------------------------------------------------------------------------------
def up2(x):
    return F.interpolate(x, scale_factor=2, mode="nearest")


def block_noise(shape16, device=None, generator=None):
    """[B, C, 2H, 2W] normal noise minus its 2x2 block mean: what a 16 px picture's noise lacks at 32 px."""
    b, c, h, w = shape16
    n = torch.randn((b, c, 2 * h, 2 * w), device=device, generator=generator)
    return n - up2(F.avg_pool2d(n, 2))


class SizeHead(nn.Module):
    """New layers around the frozen 32x32 model (`trunk`). The subclasses say how a picture gets to 32x32 and back."""

    def __init__(self, trunk, width, blocks):
        super().__init__()
        self.trunk = trunk.requires_grad_(False)
        cd, st = trunk.time_mlp[-1].out_features, trunk.stem_conv.out_channels
        self.t_mlp = nn.Sequential(nn.Linear(256, cd), nn.SiLU(), nn.Linear(cd, cd))
        self.stem = nn.Conv2d(8, width, 3, padding=1)
        self.enc = nn.ModuleList([ConvResBlock(width, cd) for _ in range(blocks)])
        self.resamplers(width, st)   # self.down and self.up
        self.fuse = nn.Conv2d(2 * width, width, 1)
        self.dec = nn.ModuleList([ConvResBlock(width, cd) for _ in range(blocks)])
        self.norm = nn.GroupNorm(8, width)
        self.out = nn.Conv2d(width, 4, 3, padding=1)
        for m in self.zero_layers():   # a fresh head changes nothing: it returns the model's own estimate, resized
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def head_items(self):
        return [(n, p) for n, p in self.named_parameters() if not n.startswith("trunk.")]

    def train(self, mode=True):
        super().train(mode)
        self.trunk.eval()
        return self

    def forward(self, x, t, pool, tokens, mask, sc=None, z=None):
        T = self.trunk
        sc = torch.zeros_like(x) if sc is None else sc.to(x.dtype)
        x32, sc32, t32 = self.to_32(x, sc, t.float(), z)
        mask = mask.clone()
        mask[:, 0] = True
        cond = T.time_mlp(sinusoidal(t32).to(x.dtype))
        if T.pool_dim:
            cond = cond + T.pool_mlp(T.pool_norm(pool))
        cond_h = cond + self.t_mlp(sinusoidal(t).to(x.dtype))
        a = self.stem(torch.cat([x, sc], 1))
        for blk in self.enc:
            a = blk(a, cond_h)
        h, x0_32 = trunk_features(T, torch.cat([x32, sc32], 1), self.into(a), cond, tokens, mask)
        u = self.fuse(torch.cat([self.outof(h), a], 1))
        for blk in self.dec:
            u = blk(u, cond_h)
        x0 = self.resize(x0_32) + self.out(F.silu(self.norm(u)))
        return (x - x0) / t.float().clamp(min=0.05).to(x0.dtype)[:, None, None, None]


def trunk_features(T, x, add, cond, tokens, mask):
    """SolsticeGenerator.forward with `add` added to its first layer: (the last 32x32 features, its x0 estimate)."""
    b = x.shape[0]
    tok = T.text_norm(tokens)
    ctx_o, ctx_i = T.text_proj_outer(tok), T.text_proj_inner(tok)
    h = T.stem_conv(x) + add
    for blk in T.stem_blocks:
        h = blk(h, cond)
    skip_32 = h
    q = T.down_32(h).flatten(2).transpose(1, 2)
    for blk in T.outer_encoder:
        q = blk(q, cond, T.rope_16, ctx_o, mask, None)
    skip_16 = q.transpose(1, 2).reshape(b, T.outer_dim, 16, 16)
    q = T.down_16(skip_16).flatten(2).transpose(1, 2)
    for loop in range(T.core_loops):
        c = cond if T.loop_emb is None else cond + T.loop_emb.weight[loop]
        for blk in T.bottleneck:
            q = blk(q, c, T.rope_8, ctx_i, mask, None)
    h = T.up_16(q.transpose(1, 2).reshape(b, T.core_dim, 8, 8))
    q = T.fuse_16(torch.cat([h, skip_16], 1)).flatten(2).transpose(1, 2)
    for loop in range(T.dec_loops):
        c = cond if T.dec_loop_emb is None else cond + T.dec_loop_emb.weight[loop]
        for blk in T.outer_decoder:
            q = blk(q, c, T.rope_16, ctx_o, mask, None)
    h = T.up_32(q.transpose(1, 2).reshape(b, T.outer_dim, 16, 16))
    h = T.fuse_32(torch.cat([h, skip_32], 1))
    if len(T.pix_blocks):
        q = h.flatten(2).transpose(1, 2)
        ctx_p = T.text_proj_pix(tok)
        for blk in T.pix_blocks:
            q = blk(q, cond, T.rope_32, ctx_p, mask)
        h = q.transpose(1, 2).reshape(b, -1, 32, 32)
    for blk in T.out_blocks:
        h = blk(h, cond)
    return h, T.out_conv(F.silu(T.out_norm(h)))


class Head64(SizeHead):
    size, factor = 64, "2"

    def resamplers(self, width, st):
        self.down = nn.Conv2d(width, st, 2, stride=2)
        self.up = PhaseConv(st, width, False)

    def zero_layers(self):
        return self.down, self.out, self.t_mlp[2]

    def to_32(self, x, sc, t, z):
        """The 2x2 mean of (1 - t) x0 + t eps has noise std t/2: scaled by 2 / (2 - t), it is the 32x32 state at
        t' = t / (2 - t)."""
        k = (2 / (2 - t)).to(x.dtype)[:, None, None, None]
        return F.avg_pool2d(x, 2) * k, F.avg_pool2d(sc, 2), t / (2 - t)

    def into(self, a):
        return self.down(a)

    def outof(self, h):
        return self.up(h)

    def resize(self, x0_32):
        return up2(x0_32)


class Head16(SizeHead):
    size, factor = 16, "0.5"

    def resamplers(self, width, st):
        self.up = PhaseConv(width, st, False)
        self.down = nn.Conv2d(st, width, 2, stride=2)

    def zero_layers(self):
        return self.up, self.out

    def to_32(self, x, sc, t, z):
        """up(x_t) / 2 + t z, with z the noise missing inside each 2x2 block, scaled by 2 / (1 + t): the 32x32 state
        of the enlarged picture at t' = 2t / (1 + t). z stays the same through a picture's sampling."""
        z = block_noise(x.shape, x.device) if z is None else z
        tt = t[:, None, None, None]
        x32 = (up2(x.float()) / 2 + tt * z.float()) * 2 / (1 + tt)
        return x32.to(x.dtype), up2(sc), 2 * t / (1 + t)

    def into(self, a):
        return self.up(a)

    def outof(self, h):
        return self.down(h)

    def resize(self, x0_32):
        return F.avg_pool2d(x0_32, 2)


HEADS = {64: Head64, 16: Head16}


def check_trunk(model):
    """Heads run the model's layers themselves, so the model has to be one they know: a plain Regular teacher."""
    if getattr(model, "ada_rank", 0) or getattr(model, "w_mlp", None) is not None:
        raise SystemExit("heads train on a Regular teacher (this model has shared modulation or a guidance input)")
    return model


def read_head(path, size=None):
    """(tensors as fp32, size, width, blocks) of a head file. Its metadata gives the size; `size` is for files without."""
    from safetensors.torch import load_file
    header, _ = SM.read_header(Path(path))
    meta, state = header.get("__metadata__") or {}, load_file(path)
    if "stem.weight" not in state or "t_mlp.0.weight" not in state:
        raise SystemExit(f"{path}: not a size head")
    width = state["stem.weight"].shape[0]
    size = int(meta.get("output_size") or size or 0)
    if size not in SIZES:
        raise SystemExit(f"{path} does not say which size it draws: give --size")
    blocks = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("enc."))
    return {k: v.float() for k, v in state.items()}, size, width, blocks


def load_head(model, state, path):
    missing = [n for n, _ in model.head_items() if n not in state]
    extra = [n for n in state if n not in dict(model.head_items())]
    if missing or extra:
        raise SystemExit(f"{path}: does not fit this head (missing {missing[:3]}, unknown {extra[:3]}); check --size, "
                         "--width and --blocks")
    model.load_state_dict(state, strict=False)


# --- data -------------------------------------------------------------------------------------------
def read_pairs(folder, size):
    """pairs.jsonl -> (targets [N,size,size,4] uint8, sprites [N,32,32,4] or None, captions, keys, flips). A line is
    {"target", "sprite", "caption", optional "key" (default: the target's file stem), optional "flip"}; flip false:
    never mirrored, true: always may be, absent: unless the caption mentions writing. 16 px needs no "sprite"."""
    folder = Path(folder)
    if not (folder / "pairs.jsonl").is_file():
        raise SystemExit(f"{folder}: no pairs.jsonl")
    rows = [json.loads(line) for line in open(folder / "pairs.jsonl") if line.strip()]
    if not rows:
        raise SystemExit(f"{folder}: no pairs")
    for i, r in enumerate(rows, 1):
        need = ("target", "sprite", "caption") if size == 64 else ("target", "caption")
        gone = [k for k in need if not str(r.get(k) or "").strip()]
        if gone:
            raise SystemExit(f"{folder / 'pairs.jsonl'}: entry {i} has no {', '.join(gone)}")
    keys = [r.get("key") or Path(r["target"]).stem for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{folder}: pair keys repeat (give each line its own \"key\")")

    def load(rel, n):
        p = folder / rel
        if not p.is_file():
            raise SystemExit(f"{p}: missing")
        with Image.open(p) as im:
            if im.size != (n, n):
                raise SystemExit(f"{p}: {im.size[0]}x{im.size[1]}, expected {n}x{n}")
            return np.asarray(im.convert("RGBA"))
    targets = np.stack([load(r["target"], size) for r in rows])
    sprites = np.stack([load(r["sprite"], 32) for r in rows]) if size == 64 else None
    texts = [r["caption"].strip() for r in rows]
    flips = [bool(r["flip"]) if r.get("flip") is not None else not TL._NO_FLIP.search(c) for r, c in zip(rows, texts)]
    return targets, sprites, texts, keys, flips


# --- training ---------------------------------------------------------------------------------------
def anchored(model, a32, until):
    """`model` with the 2x2 averages of its x0 estimate replaced by the 32x32 sprite a32, for rows with t >= until."""
    def fn(x, t, pool, tokens, mask, sc=None, z=None):
        v = model(x, t, pool, tokens, mask, sc=sc).float()
        tt = t.float()[:, None, None, None]
        x0 = x.float() - tt * v
        x0 = torch.where(tt >= until, x0 + up2(a32 - F.avg_pool2d(x0, 2)), x0)
        return (x.float() - x0) / tt.clamp(min=1e-4)
    return fn


def lr_at(step, a):
    """Linear warmup times a cosine over the whole run, from 1 down to --floor."""
    return a.lr * min(1, step / max(1, a.warmup)) * (
        a.floor + (1 - a.floor) * 0.5 * (1 + math.cos(math.pi * step / a.steps)))


def head_meta(model, a, step, decay):
    """File metadata: what the head is and how it was trained. Never a path or the name of a data set."""
    meta = {"model_kind": f"head{model.size}", "base_model": f"Solstice 62M {TL.BASE}", "factor": model.factor,
            "output_size": str(model.size), "width": str(a.width), "blocks": str(a.blocks),
            "text_encoders": TL.format_encoders(TL.ENCODERS), "weights": f"EMA {decay:g} at step {step} of {a.steps}",
            "train_batch": str(a.batch), "train_lr": f"{a.lr:g}", "train_lr_floor": f"{a.floor:g}",
            "train_flow_shift": f"{a.shift:g}"}
    if model.size == 64:
        meta["train_anchor_until"] = "off" if a.no_anchor else f"{a.anchor_until:g}"
    if TL.BASE_HASH:
        meta["base_model_hash"] = TL.BASE_HASH
    return SM.module_metadata(meta, "head", title=f"Solstice {model.size} px head")


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and TL.PRECISION == "bf16")


def train(a):
    for k in ("steps", "batch", "eval_every", "save_every"):
        if getattr(a, k) < 1:
            raise SystemExit(f"--{k.replace('_', '-')}: at least 1")
    a.shift = SHIFTS[a.size] if a.shift is None else a.shift
    device = G.resolve_device(a.device)
    torch.manual_seed(a.seed)
    targets, sprites, texts, keys, flips = read_pairs(a.data, a.size)
    keep, held = TL.split_val(keys, a)
    if not len(keep):
        raise SystemExit("every pair is held out")
    state = None
    if a.init_head:
        state, size, a.width, a.blocks = read_head(a.init_head, a.size)
        if size != a.size:
            raise SystemExit(f"--init-head {a.init_head} is a {size} px head, not {a.size} px (--size)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: v for k, v in vars(a).items() if k != "fn"}, indent=1))
    caps = [TL.template(t) for t in texts]
    caps_m = [TL.template(TL.mirror_text(t)) if f else c for t, f, c in zip(texts, flips, caps)]
    text = TL.Texts(caps + caps_m, device)
    sid, sid_m, flip_ok = text.ids(caps), text.ids(caps_m), torch.tensor(flips)
    model = HEADS[a.size](check_trunk(TL.load_teacher(device)), a.width, a.blocks).to(device)
    if state:
        load_head(model, state, a.init_head)
    names, params = zip(*model.head_items())
    print(f"{len(keep)} pairs to train on, {len(held)} held out; {a.size} px head, "
          f"{sum(p.numel() for p in params) / 1e6:.2f}M parameters", flush=True)
    X, X32 = TL.to_x0(targets, device), None if sprites is None else TL.to_x0(sprites, device)
    anchor = a.size == 64 and not a.no_anchor
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.99))
    emas = {a.ema: [p.detach().clone() for p in params]}
    if a.ema2:
        emas[a.ema2] = [p.detach().clone() for p in params]

    # validation: the held-out pairs at nine noise levels, with the same noise every time
    vg = torch.Generator(device=device).manual_seed(123)
    v_idx = torch.as_tensor(held)
    v_x = X[v_idx.to(device)]
    v_t = torch.linspace(0.1, 0.9, 9, device=device)
    v_eps = torch.randn((9,) + tuple(v_x.shape), generator=vg, device=device) if len(held) else None
    v_z = ([block_noise(v_x.shape, device, vg) for _ in v_t] if a.size == 16 and len(held) else [None] * 9)

    @torch.no_grad()
    def validate():
        sums = {}
        for i in range(0, len(held), a.batch):
            s = slice(i, i + a.batch)
            tok, mask, pool = text.get(sid[v_idx[s]])
            x0 = v_x[s]
            fns = {"val": model}
            if a.size == 64:
                fns["val_anchored"] = anchored(model, X32[v_idx[s].to(device)], a.anchor_until)
            for k, t in enumerate(v_t):
                eps = v_eps[k][s]
                xt = (1 - t) * x0 + t * eps
                for name, fn in fns.items():
                    with autocast(device):
                        v = fn(xt, t.expand(len(x0)), pool, tok, mask, z=None if v_z[k] is None else v_z[k][s]).float()
                    loss = float((TL.loss_weights(x0) * (v - (eps - x0)) ** 2).mean()) * len(x0) / len(held)
                    band = "t<.25" if t < 0.25 else "t.25-.5" if t <= 0.5 else "t>.5"
                    for key in (name, f"{name} {band}"):
                        sums.setdefault(key, []).append(loss)
        parts = math.ceil(len(held) / a.batch)   # (each loss above is already its batch's share of the whole set)
        return {k: round(sum(v) * parts / len(v), 6) for k, v in sums.items()}

    def with_weights(weights, f):
        live = [p.detach().clone() for p in params]
        for p, w in zip(params, weights):
            p.data.copy_(w)
        model.eval()
        r = f()
        model.train()
        for p, w in zip(params, live):
            p.data.copy_(w)
        return r

    def save(step):
        for decay, weights in emas.items():
            tensors = {n: w.detach().cpu().contiguous() for n, w in zip(names, weights)}
            meta = head_meta(model, a, step, decay)
            tag = "" if decay == a.ema else "ema2_"
            SM.save_safetensors(tensors, out / f"head_{tag}{step:06d}.safetensors", meta)
            if not tag and step == a.steps:
                SM.save_safetensors(tensors, out / "head.safetensors", meta)

    log = open(out / "log.jsonl", "w")

    def evaluate(step, t0):
        rec = {"step": step, **with_weights(emas[a.ema], validate)}
        if a.ema2:
            rec["ema2"] = with_weights(emas[a.ema2], validate)
        rec["minutes"] = round((time.time() - t0) / 60, 1)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    run_model = model if a.compile == "off" else torch.compile(model, mode=None if a.compile == "default" else a.compile)
    gen = torch.Generator().manual_seed(a.seed)   # pairs, mirroring, caption dropout; t and noise use the device's own
    rows = torch.as_tensor(keep)
    model.train()
    t0 = t_log = time.time()
    if len(held):
        evaluate(0, t0)
    total = 0.0
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        pick = rows[torch.randint(len(rows), (a.batch,), generator=gen)]
        flip = flip_ok[pick] & (torch.rand(a.batch, generator=gen) < 0.5)
        ids = torch.where(flip, sid_m[pick], sid[pick])
        ids = torch.where(torch.rand(a.batch, generator=gen) < a.p_empty, torch.zeros_like(ids), ids)
        on_dev, f = pick.to(device), flip.to(device)[:, None, None, None]
        x0 = torch.where(f, X[on_dev].flip(-1), X[on_dev])
        tok, mask, pool = text.get(ids)
        t = TL.shift_t(torch.sigmoid(torch.randn(a.batch, device=device)), a.shift).clamp(1e-4, 1 - 1e-4)
        eps = torch.randn_like(x0)
        z = block_noise(x0.shape, device) if a.size == 16 else None
        tt = t[:, None, None, None]
        xt = (1 - tt) * x0 + tt * eps
        fn = anchored(run_model, torch.where(f, X32[on_dev].flip(-1), X32[on_dev]), a.anchor_until) if anchor else run_model
        extra = {} if z is None else {"z": z}
        zero = {} if a.size == 64 else {"sc": torch.zeros_like(xt)}
        with torch.no_grad(), autocast(device):   # self-conditioning on half the batch
            v0 = fn(xt, t, pool, tok, mask, **zero, **extra)
        est = (xt - tt * v0.float()).clamp(-1, 1)
        sc = torch.where((torch.rand(a.batch, device=device) < 0.5)[:, None, None, None], est, torch.zeros_like(est))
        with autocast(device):
            v = fn(xt, t, pool, tok, mask, sc=sc, **extra)
        loss = (TL.loss_weights(x0) * (v.float() - (eps - x0)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        with torch.no_grad():
            for decay, weights in emas.items():
                # the first EMA ramps up; the second follows the live weights to the end of the warmup, then is fixed
                d = min(decay, (1 + step) / (10 + step)) if decay == a.ema else decay if step > a.warmup else 0.0
                for p, w in zip(params, weights):
                    w.lerp_(p.detach(), 1 - d)
        total += loss.item()
        if step % a.log_every == 0:
            now = time.time()
            print(json.dumps({"step": step, "loss": round(total / a.log_every, 5), "lr": float(f"{lr_at(step, a):.3g}"),
                              "steps_s": round(a.log_every / (now - t_log), 2), "minutes": round((now - t0) / 60, 1)}),
                  flush=True)
            total, t_log = 0.0, now
        if len(held) and (step % a.eval_every == 0 or step == a.steps):
            evaluate(step, t0)
        if (step % a.save_every == 0 and step >= a.save_from) or step == a.steps:
            save(step)
    log.close()
    print(f"done: {out / 'head.safetensors'}", flush=True)
    return out / "head.safetensors"


# --- drawing ----------------------------------------------------------------------------------------
@torch.inference_mode()
def sample(model, text, ids, seeds, device, cfg, sprites=None, until=0.25):
    """The teacher's steps and guidance (train_lora.sample_batch) for a head, one noise seed per picture. 64 px:
    `sprites` [B, 4, 32, 32] holds the 2x2 averages of the estimate to the sprite while t >= until."""
    steps, sampler = G.teacher_sampling(G.CONFIG)
    gens = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    shape = (1, 4, model.size, model.size)
    noise = [(torch.randn(shape, generator=g, device=device), block_noise(shape, device, g) if model.size == 16 else None)
             for g in gens]
    x = torch.cat([n for n, _ in noise])
    z = torch.cat([n for _, n in noise]) if model.size == 16 else None
    cond, unc = text.get(ids), text.get(torch.zeros_like(ids))
    state = {"sc": torch.zeros_like(x)}

    def velocity(x, t):
        tt = torch.full((len(x),), t, device=device)
        with autocast(device):
            if t > 0.75 + 1e-5:
                v = model(x, tt, cond[2], cond[0], cond[1], sc=state["sc"], z=z).float()
            else:
                two = [torch.cat([c, u]) for c, u in zip(cond, unc)]
                c, u = model(torch.cat([x, x]), torch.cat([tt, tt]), two[2], two[0], two[1],
                             sc=torch.cat([state["sc"]] * 2), z=None if z is None else torch.cat([z, z])).float().chunk(2)
                v = u + cfg * (c - u)
        if sprites is not None and t >= until:
            x0 = x - t * v
            v = (x - x0 - up2(sprites - F.avg_pool2d(x0, 2))) / max(t, 1e-4)
        state["sc"] = (x - t * v).clamp(-1, 1)
        return v

    ts = torch.linspace(1, 0, steps + 1).tolist()
    for i, (t0, t1) in enumerate(zip(ts, ts[1:])):
        v = velocity(x, t0)
        if sampler == "heun" and i < steps - 1:
            v = 0.5 * (v + velocity(x + (t1 - t0) * v, t1))
        x = x + (t1 - t0) * v
    return x


def to_rgba(x):
    """Model space -> RGBA uint8 [B, H, W, 4], transparent or opaque."""
    x = x.float().clamp(-1, 1).cpu()
    op = (x[:, 3:] > 0).float()
    return torch.cat([((x[:, :3] + 1) * 127.5).round() * op, op * 255], 1).permute(0, 2, 3, 1).byte().numpy()


def merge_colours(a):
    """Near-duplicate colours merged, as the training sprites of the base model are (solstice_colours.py)."""
    g = SC.reduce(a, spill=False, merge=True) if (a[..., 3] > 0).any() else None
    return a if g is None else SC.to_rgba(*g)


def sheet(a):
    state, size, width, blocks = read_head(a.head, a.size)
    device = G.resolve_device(a.device)
    targets, sprites, texts, keys, _ = read_pairs(a.data, size)
    _, held = TL.split_val(keys, a)
    idx = (held if len(held) else np.arange(len(keys)))[:a.n]
    caps = [TL.template(texts[i]) for i in idx]
    text = TL.Texts(caps, device)
    model = HEADS[size](check_trunk(TL.load_teacher(device)), width, blocks).to(device)
    load_head(model, state, a.head)
    model.eval()
    cfg = a.cfg if a.cfg is not None else 3.0 if size == 64 else 4.0
    made = []
    for i in range(0, len(idx), a.batch):
        s = slice(i, i + a.batch)
        x = sample(model, text, text.ids(caps[s]), [a.seed + int(k) for k in idx[s]], device, cfg,
                   None if size == 16 else TL.to_x0(sprites[idx[s]], device), a.anchor_until)
        made += [merge_colours(r) for r in to_rgba(x)]
    cols = [("head", made), ("from the set", targets[idx])]
    if size == 64:
        cols.insert(0, ("32x32 sprite", sprites[idx]))
    cell, pad, top = 192, 6, 18
    im = Image.new("RGB", (len(cols) * (cell + pad) + pad, top + len(idx) * (cell + pad + 14)), (112, 118, 132))
    draw = ImageDraw.Draw(im)
    for c, (name, pics) in enumerate(cols):
        draw.text((pad + c * (cell + pad), 3), name, fill="white")
        for r, pic in enumerate(pics):
            p = Image.fromarray(np.asarray(pic), "RGBA").resize((cell, cell), Image.NEAREST)
            im.paste(p, (pad + c * (cell + pad), top + r * (cell + pad + 14)), p)
    for r, k in enumerate(idx):
        draw.text((pad, top + r * (cell + pad + 14) + cell), texts[k][:100], fill="white")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    im.save(a.out)
    print(a.out, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train a head on a folder of captioned pairs")
    t.add_argument("--size", type=int, choices=SIZES, default=64, help="size the head draws [64]")
    t.add_argument("--init-head", default="", help="start from this head file (its width and blocks are used)")
    t.add_argument("--width", type=int, default=128, help="channels of the new layers [128]")
    t.add_argument("--blocks", type=int, default=4, help="convolution blocks on each side [4]")
    t.add_argument("--steps", type=int, default=5000, help="training steps [5000]")
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate [1e-4]")
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--floor", type=float, default=0.2, help="final lr as a fraction of --lr (cosine) [0.2]")
    t.add_argument("--wd", type=float, default=0.01, help="AdamW weight decay [0.01]")
    t.add_argument("--ema", type=float, default=0.999, help="EMA of the saved weights [0.999]")
    t.add_argument("--ema2", type=float, default=0.9995, help="a second, slower EMA, saved as head_ema2_<step>; 0: off "
                   "[0.9995]")
    t.add_argument("--p-empty", type=float, default=0.1, help="share of captions replaced by the empty one [0.1]")
    t.add_argument("--shift", type=float, default=None, help="flow shift of the training t, below 1 = less noise, more "
                   "texture [64 px: 1, 16 px: 0.5]")
    t.add_argument("--no-anchor", action="store_true", help="64 px: train without the anchor")
    t.add_argument("--compile", choices=("off", "default", "reduce-overhead"), default="off", help="torch.compile for the "
                   "training step: a few minutes of warm-up, then faster steps")
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--eval-every", type=int, default=250, help="steps between validation losses [250]")
    t.add_argument("--save-every", type=int, default=500, help="steps between saved heads [500]")
    t.add_argument("--save-from", type=int, default=0, help="first step to save at")
    t.add_argument("--text-cache", default="", help="folder that keeps the encoded captions for the next run")
    s = sub.add_parser("sheet", help="draw pairs with a head: sprite, head, picture from the set")
    s.add_argument("--head", required=True, help="a head file from train, or a published one")
    s.add_argument("--size", type=int, choices=SIZES, default=None, help="only for a head file that does not record it")
    s.add_argument("--n", type=int, default=16, help="pairs to draw: the held-out ones when a split is given [16]")
    s.add_argument("--cfg", type=float, default=None, help="guidance [64 px: 3, 16 px: 4]")
    s.add_argument("--batch", type=int, default=16)
    for c, what in ((t, "run folder"), (s, "sheet, a PNG file")):
        c.add_argument("--data", required=True, help="folder with pairs.jsonl")
        c.add_argument("--out", required=True, help=what)
        c.add_argument("--val-list", default="", help="file with the keys of the held-out pairs, one per line")
        c.add_argument("--val-frac", type=float, default=0.0, help="instead: a random share to hold out")
        c.add_argument("--anchor-until", type=float, default=0.25, help="64 px: hold the estimate to the 32x32 sprite "
                       "down to this t [0.25]")
        c.add_argument("--seed", type=int, default=0)
        c.add_argument("--device", default="auto")
        TL.add_teacher_args(c, "teacher the head is for")
        c.set_defaults(fn={"train": train, "sheet": sheet}[c.prog.split()[-1]])
    a = p.parse_args(argv)
    a.text_encoder = a.text_encoder or "t5gemma"   # (one encoder; train_lora.py's default is a mix of three)
    TL.use_teacher(a)
    if len(TL.ENCODERS) > 1:
        raise SystemExit("train_head.py uses one text encoder: give --text-encoder one name")
    return a.fn(a)


if __name__ == "__main__":
    main()
