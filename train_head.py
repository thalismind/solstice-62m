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

Captions are encoded once, before training, and stay in RAM (about 0.3 MB each). --live-text is for sets with too many
captions for that: the text encoder stays loaded and encodes each batch's captions as they are needed.

Speed options: train_lora.py's for the frozen model (--fast-bf16, --triton-train, --share-kv, --trim-prompt, --sparse-sc,
--prefetch-sc; docs/lora-blackwell.md), --compile, --fused-adam and --tf32. All are off by default.

--save-state keeps what a run needs to go on (state.pt, rewritten at every save); --resume goes on from it.

Dependencies: the same as train_lora.py.
"""
import argparse
import copy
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
    kv = {}   # --share-kv, as in SolsticeGenerator.forward: looped blocks see the same caption on every pass
    if getattr(T, "share_kv", False):
        kv = {blk: blk.cross_attn.project_kv(ctx) for blocks, ctx, loops in (
            (T.bottleneck, ctx_i, T.core_loops), (T.outer_decoder, ctx_o, T.dec_loops)) if loops > 1 for blk in blocks}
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
            q = blk(q, c, T.rope_8, ctx_i, mask, None, kv=kv.get(blk))
    h = T.up_16(q.transpose(1, 2).reshape(b, T.core_dim, 8, 8))
    q = T.fuse_16(torch.cat([h, skip_16], 1)).flatten(2).transpose(1, 2)
    for loop in range(T.dec_loops):
        c = cond if T.dec_loop_emb is None else cond + T.dec_loop_emb.weight[loop]
        for blk in T.outer_decoder:
            q = blk(q, c, T.rope_16, ctx_o, mask, None, kv=kv.get(blk))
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


def to_x0(pics, device, chunk=16384):
    """TL.to_x0 a part at a time: its working copies are several times the result, too much at once for a large set."""
    out = torch.empty((len(pics), 4, *pics.shape[1:3]), device=device)
    for i in range(0, len(pics), chunk):
        out[i:i + chunk] = TL.to_x0(pics[i:i + chunk], device)
    return out


class LiveTexts(TL.Texts):
    """--live-text: what TL.Texts gives for a batch, encoded when it is asked for. Only the captions' token numbers are
    kept (about 0.3 KB each), and the encoder stays loaded, next to the model or on --text-device."""

    def __init__(self, captions, device):
        self.strings = [""] + sorted(set(captions) - {""})
        self.where = {s: i for i, s in enumerate(self.strings)}
        self.device, self.width = device, 64
        self.on = torch.device(TL.TEXT_DEVICE) if TL.TEXT_DEVICE else device
        name = TL.ENCODERS[0][0]
        try:
            self.enc = G.TextEncoder(name, self.on, TL.TEXT_DTYPE)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(TL.encoder_error(name, e))
        words, masks = [], []
        for i in range(0, len(self.strings), 8192):
            b = self.enc.tokenizer(self.strings[i:i + 8192], padding="max_length", max_length=64, truncation=True,
                                   return_tensors="pt")
            words.append(b.input_ids.int())
            masks.append(b.attention_mask.bool())
        self.words = torch.cat(words)
        self.sets = [(None, torch.cat(masks), None)]   # (the masks where TL.Texts has them; no encodings)
        print(f"text encoder {Path(name).name}: {len(self.strings)} captions, encoded during training", flush=True)

    def trimmed(self, width):
        """The same captions and encoder, `width` positions wide. No caption may be longer."""
        if self.sets[0][1][:, width:].any():
            raise SystemExit(f"--trim-prompt: some captions do not fit in {width} tokens")
        cut = copy.copy(self)
        cut.width = width
        return cut

    @torch.no_grad()   # (not inference_mode: training saves these tensors for its backward pass)
    def get(self, ids, enc=None):
        """(tokens, mask, pool) of a batch on the device, rounded as in TL.Texts.encode. The encoder runs at the length
        of the batch's longest caption (in steps of 8 tokens); the positions after it are padding, which is zero."""
        mask = self.sets[0][1][ids]
        n = min(64, -(-max(1, int(mask.sum(1).max())) // 8) * 8)
        words, mask = TL.to_device(self.words[ids, :n].long(), self.on), TL.to_device(mask, self.on)
        out = self.enc.encoder(input_ids=words, attention_mask=mask[:, :n].long())
        hidden = (out.tokens if self.enc.prism else out.last_hidden_state).float()
        tok = F.pad(torch.where(mask[:, :n, None], hidden, 0.0).half().float(), (0, 0, 0, 64 - n))
        pool = out.pool.float() if self.enc.prism else tok.sum(1) / mask.sum(1).clamp(min=1)[:, None]
        cut = (tok[:, :self.width].contiguous(), mask[:, :self.width].contiguous(), pool)
        return tuple(TL.to_device(x, self.device) for x in cut)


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


def autocast_args(device):
    return {"device_type": "cuda", "dtype": torch.bfloat16, "enabled": device.type == "cuda" and TL.PRECISION == "bf16"}


def autocast(device):
    return torch.autocast(**autocast_args(device))


OPTIMIZATIONS = ("fast_bf16", "trim_prompt", "share_kv", "sparse_sc", "prefetch_sc")


def check_optimizations(a, device):
    """The optimizations of train_lora.py that a head can use (docs/lora-blackwell.md), with the same limits. Returns
    (the Triton fusions, the names of everything that is on)."""
    fusions = TL.triton_fusions(a)
    if (fusions or a.sparse_sc) and a.compile not in ("off", "reduce-overhead"):
        raise SystemExit("--triton-train and --sparse-sc require --compile off or --compile reduce-overhead")
    if a.prefetch_sc and not a.sparse_sc:
        raise SystemExit("--prefetch-sc requires --sparse-sc")
    if a.sparse_sc and a.compile != "off" and not TL.sc_bucket_sizes(a.batch):
        raise SystemExit("compiled --sparse-sc requires --batch 3 or larger")
    if fusions and device.type != "cuda":
        raise SystemExit("--triton-train requires CUDA")
    if a.fast_bf16 and (device.type != "cuda" or TL.PRECISION != "bf16"):
        raise SystemExit("--fast-bf16 requires CUDA and --precision bf16")
    return fusions, [k for k in OPTIMIZATIONS if getattr(a, k)] + [f"triton_{k}" for k in fusions]


def carry(pool, extra):
    """The pooled captions with a head's own 32x32 input per picture (the 16 px z, the 64 px anchor) behind them, so
    that TL._compact_sc picks the rows of both."""
    return pool if extra is None else torch.cat([pool, extra.flatten(1)], 1)


def carried(model, size, until):
    """`model` for inputs made by carry()."""
    def fn(x, t, packed, tokens, mask, sc=None, lora_prompt=None):   # (TL._compact_sc passes lora_prompt; unused)
        n = getattr(model, "_orig_mod", model).trunk.pool_dim
        if packed.shape[1] == n:
            return model(x, t, packed, tokens, mask, sc=sc)
        pool, extra = packed[:, :n].contiguous(), packed[:, n:].reshape(len(x), 4, 32, 32).contiguous()
        if size == 16:
            return model(x, t, pool, tokens, mask, sc=sc, z=extra)
        return anchored(model, extra, until)(x, t, pool, tokens, mask, sc=sc)
    return fn


def train(a):
    for k in ("steps", "batch", "eval_every", "save_every"):
        if getattr(a, k) < 1:
            raise SystemExit(f"--{k.replace('_', '-')}: at least 1")
    if a.live_text and a.text_cache:
        raise SystemExit("--live-text keeps no encoded captions: leave out --text-cache")
    if a.resume and a.init_head:
        raise SystemExit("give --resume or --init-head, not both")
    a.shift = SHIFTS[a.size] if a.shift is None else a.shift
    device = G.resolve_device(a.device)
    if a.tf32 and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    fusions, enabled = check_optimizations(a, device)
    print(f"training: compile={a.compile} optimizations={','.join(enabled) or 'off'}", flush=True)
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
    start, old = 0, None
    if a.resume:
        old = torch.load(a.resume, map_location="cpu", weights_only=True)
        start, same = old["step"], {k: getattr(a, k) for k in ("size", "batch", "ema", "ema2")}
        if old["run"] != same:
            raise SystemExit(f"--resume: that run had {old['run']}, this one has {same}")
        if a.steps <= start:
            raise SystemExit(f"--resume: that run is at step {start}; --steps is the new end and must be above it")
        a.width, a.blocks = old["width"], old["blocks"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: v for k, v in vars(a).items() if k != "fn"}, indent=1))
    caps = [TL.template(t) for t in texts]
    caps_m = [TL.template(TL.mirror_text(t)) if f else c for t, f, c in zip(texts, flips, caps)]
    text = (LiveTexts if a.live_text else TL.Texts)(caps + caps_m, device)
    sid, sid_m, flip_ok = text.ids(caps), text.ids(caps_m), torch.tensor(flips)
    train_text = text   # the captions as training reads them; validation reads `text`
    if a.trim_prompt:
        train_text = text.trimmed(TL.trim_width(*(s[1] for s in text.sets)))
        if not a.live_text:   # (live captions: trimmed() itself checks the lengths)
            TL.check_trim(text, train_text, torch.cat([sid, sid_m, torch.zeros(1, dtype=sid.dtype)]))
        print(f"training prompt width: {TL.trim_width(*(s[1] for s in text.sets))} of {text.sets[0][1].shape[1]}", flush=True)
    model = HEADS[a.size](check_trunk(TL.load_teacher(device)), a.width, a.blocks).to(device)
    if state:
        load_head(model, state, a.init_head)
    names, params = zip(*model.head_items())
    print(f"{len(keep)} pairs to train on, {len(held)} held out; {a.size} px head, "
          f"{sum(p.numel() for p in params) / 1e6:.2f}M parameters", flush=True)
    X, X32 = to_x0(targets, device), None if sprites is None else to_x0(sprites, device)
    anchor = a.size == 64 and not a.no_anchor
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.99),
                            **({"fused": True} if a.fused_adam else {}))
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

    def save_state(step):
        path = out / "state.pt"
        part = path.with_name("state.pt.part")
        torch.save({"step": step, "run": {k: getattr(a, k) for k in ("size", "batch", "ema", "ema2")}, "width": a.width,
                    "blocks": a.blocks, "params": [p.detach() for p in params], "emas": list(emas.values()),
                    "opt": opt.state_dict(), "gen": gen.get_state(), "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}, part)
        part.replace(path)

    log = open(out / "log.jsonl", "a" if a.resume else "w")

    def evaluate(step, t0):
        rec = {"step": step, **with_weights(emas[a.ema], validate)}
        if a.ema2:
            rec["ema2"] = with_weights(emas[a.ema2], validate)
        rec["minutes"] = round((time.time() - t0) / 60, 1)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    buckets = TL.sc_bucket_sizes(a.batch) if a.sparse_sc and a.compile != "off" else ()
    if a.fast_bf16:
        print(f"precast {TL.precast_frozen(model):,} frozen linear/conv values for BF16 autocast", flush=True)
    model.trunk.share_kv = bool(a.share_kv)
    if fusions:
        from lora_triton import install
        install(model.trunk, fusions)
        if a.compile != "off":
            import triton_cache
            triton_cache.install()   # shorter compile, same kernels
    options = {**({"fullgraph": True} if fusions else {}), **({"dynamic": False} if buckets else {})}
    run_model = model if a.compile == "off" else torch.compile(
        model, mode=None if a.compile == "default" else a.compile, **options)

    def validated(step):
        """evaluate() on the plain blocks, as train_lora.py does, then the kernels on again."""
        if fusions:
            install(model.trunk, "off")
        evaluate(step, t0)
        if fusions:
            install(model.trunk, fusions)

    def same_as_plain():
        """Loss and gradient of one small batch with the optimizations off and on, uncompiled; stops if they differ."""
        idx = rows[TL.check_rows(text, sid[rows], min(a.batch, 8))]
        g = torch.Generator().manual_seed(1234)   # its own draws: the run's random numbers do not move
        x0 = X[idx.to(device)]
        eps, t = torch.randn(x0.shape, generator=g).to(device), torch.linspace(0.15, 0.85, len(idx), device=device)
        extra = (block_noise(x0.shape, generator=g).to(device) if a.size == 16 else X32[idx.to(device)] if anchor else None)
        ids = sid[idx].clone()
        if len(ids) > 1:
            ids[-1] = 0   # one dropped caption, as in training
        use, tt = torch.arange(len(idx), device=device) % 2 == 0, t[:, None, None, None]
        xt, fn = (1 - tt) * x0 + tt * eps, carried(model, a.size, a.anchor_until)

        def one(on):
            model.trunk.share_kv = "share_kv" in on
            if fusions:
                install(model.trunk, tuple(k for k in fusions if f"triton_{k}" in on) or "off")
            tok, mask, pool = (train_text if "trim_prompt" in on else text).get(ids)
            inputs = (xt, t, carry(pool, extra), tok, mask)
            few = TL.sc_bucket_sizes(len(idx)) if buckets else ()
            if "sparse_sc" in on:
                sc = TL._compact_sc(fn, inputs, None, use, None, None, autocast_args(device), few)
            else:
                with torch.no_grad(), autocast(device):
                    v0 = fn(*inputs, sc=torch.zeros_like(xt))
                sc = torch.where(use[:, None, None, None], (xt - tt * v0.float()).clamp(-1, 1), 0.0)
            with autocast(device):
                v = fn(*inputs, sc=sc)
            loss = (TL.loss_weights(x0) * (v.float() - (eps - x0)) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            return loss.detach(), torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).flatten() for p in params])
        try:
            names = tuple(k for k in enabled if k not in ("fast_bf16", "prefetch_sc"))
            if names:
                print(f"optimizations match plain training on {len(ids)} rows of this data: {TL.compare_batch(one, names)}",
                      flush=True)
        finally:
            opt.zero_grad(set_to_none=True)
            model.trunk.share_kv = bool(a.share_kv)
            if fusions:
                install(model.trunk, fusions)
    gen = torch.Generator().manual_seed(a.seed)   # pairs, mirroring, caption dropout; t and noise use the device's own
    rows = torch.as_tensor(keep)
    if old:
        with torch.no_grad():
            for mine, theirs in zip([params, *emas.values()], [old["params"], *old["emas"]]):
                for p, q in zip(mine, theirs):
                    p.copy_(q)
        opt.load_state_dict(old["opt"])
        gen.set_state(old["gen"])
        torch.set_rng_state(old["rng"])
        if device.type == "cuda" and old["cuda_rng"] is not None:
            torch.cuda.set_rng_state(old["cuda_rng"], device)
        print(f"going on from step {start}", flush=True)
    model.train()
    if enabled and a.check_optimizations:
        same_as_plain()
    t0 = t_log = time.time()
    if len(held) and not old:
        validated(0)
    total, ahead = 0.0, []
    for step in range(start + 1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        pick = rows[torch.randint(len(rows), (a.batch,), generator=gen)]
        flip = flip_ok[pick] & (torch.rand(a.batch, generator=gen) < 0.5)
        ids = torch.where(flip, sid_m[pick], sid[pick])
        ids = torch.where(torch.rand(a.batch, generator=gen) < a.p_empty, torch.zeros_like(ids), ids)
        on_dev, f = pick.to(device), flip.to(device)[:, None, None, None]
        x0 = torch.where(f, X[on_dev].flip(-1), X[on_dev])
        tok, mask, pool = train_text.get(ids)
        use_sc = sc_rows = None
        if a.prefetch_sc:
            if not ahead:   # (a window ends where the state is saved, so a resumed run draws the same numbers)
                ahead = list(TL.sc_draws(x0, a.shift, min(50, a.steps - step + 1, a.save_every - (step - 1) % a.save_every)))
            t, eps, use_sc, sc_rows = ahead.pop(0)
        else:
            t = TL.shift_t(torch.sigmoid(torch.randn(a.batch, device=device)), a.shift).clamp(1e-4, 1 - 1e-4)
            eps = torch.randn_like(x0)
        z = block_noise(x0.shape, device) if a.size == 16 else None
        tt = t[:, None, None, None]
        xt = (1 - tt) * x0 + tt * eps
        a32 = torch.where(f, X32[on_dev].flip(-1), X32[on_dev]) if anchor else None
        fn = anchored(run_model, a32, a.anchor_until) if anchor else run_model
        extra = {} if z is None else {"z": z}
        zero = {} if a.size == 64 else {"sc": torch.zeros_like(xt)}
        if a.sparse_sc:   # self-conditioning on half the batch: only those rows, or
            use_sc = torch.rand(a.batch, device=device) < 0.5 if use_sc is None else use_sc
            sc = TL._compact_sc(carried(run_model, a.size, a.anchor_until),
                                (xt, t, carry(pool, z if a.size == 16 else a32), tok, mask), None, use_sc, None, None,
                                autocast_args(device), buckets, sc_rows)
        else:             # every row, and half of them used
            with torch.no_grad(), autocast(device):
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
            validated(step)
        if (step % a.save_every == 0 and step >= a.save_from) or step == a.steps:
            save(step)
            if a.save_state:
                save_state(step)
    log.close()
    print(f"done: {out / 'head.safetensors'}", flush=True)
    return out / "head.safetensors"


# --- drawing ----------------------------------------------------------------------------------------
@torch.inference_mode()
def sample(model, text, ids, seeds, device, cfg, sprites=None, until=0.25, steps=None):
    """The teacher's steps and guidance (train_lora.sample_batch) for a head, one noise seed per picture. 64 px:
    `sprites` [B, 4, 32, 32] holds the 2x2 averages of the estimate to the sprite while t >= until."""
    own, sampler = G.teacher_sampling(G.CONFIG)
    steps = steps or own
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
    t.add_argument("--compile", choices=("off", "default", "reduce-overhead", "max-autotune-no-cudagraphs"),
                   default="off", help="torch.compile for the training step: a few minutes of warm-up, then faster steps")
    t.add_argument("--fused-adam", action="store_true", help="AdamW's fused kernel: a little faster on a GPU")
    t.add_argument("--tf32", action="store_true", help="NVIDIA GPUs: faster, slightly less exact fp32 matrix products")
    flag = argparse.BooleanOptionalAction   # the same names as in train_lora.py, see docs/lora-blackwell.md
    t.add_argument("--fast-bf16", action=flag, help="precast the frozen model's linear and conv weights for CUDA BF16")
    t.add_argument("--trim-prompt", action=flag, help="skip trailing text positions that no caption of the set uses")
    t.add_argument("--share-kv", action=flag, help="project caption K/V once per looped block and forward")
    t.add_argument("--sparse-sc", action=flag, help="self-conditioning estimate only for the rows that use it")
    t.add_argument("--prefetch-sc", action=flag, help="pick those rows for 50 steps at once (needs --sparse-sc)")
    t.add_argument("--triton-train", choices=("off", "qk", "norm", "gate", "all"), default="off",
                   help="fused kernels for the frozen model's blocks (CUDA and Triton)")
    for name in TL.TRITON_FUSIONS:
        t.add_argument(f"--triton-{name}", action=flag, default=None, help=f"override the {name} fusion in --triton-train")
    t.add_argument("--check-optimizations", action=flag, default=True, help="before training, compare these optimizations "
                   "with plain training on one small batch and stop if they disagree")
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--eval-every", type=int, default=250, help="steps between validation losses [250]")
    t.add_argument("--save-every", type=int, default=500, help="steps between saved heads [500]")
    t.add_argument("--save-from", type=int, default=0, help="first step to save at")
    t.add_argument("--text-cache", default="", help="folder that keeps the encoded captions for the next run")
    t.add_argument("--live-text", action="store_true", help="encode each batch's captions during training instead of all "
                   "of them before it, for sets with very many captions: saves about 0.3 MB of RAM per caption, costs "
                   "time per step and GPU memory for the encoder")
    t.add_argument("--save-state", action="store_true", help="keep state.pt in the run folder, rewritten at every save: "
                   "weights, both EMAs, optimizer and random state, for --resume")
    t.add_argument("--resume", default="", metavar="STATE.PT", help="go on from a --save-state file to --steps, the new "
                   "total. The learning rate is the one these options give at each step, so a larger --steps raises it "
                   "again; the same --steps finishes a stopped run as it would have ended")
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
