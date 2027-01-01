# Modified for optional Solstice LoRA training optimizations. See FAST_LORA.md.
"""Train a LoRA for a Solstice teacher (default: d62-1224, Solstice 62M 1.0), and draw comparison sheets.

A LoRA adds small low-rank adapters to the teacher's linear layers and trains only those; the teacher and the
text encoders stay frozen. A fresh LoRA changes nothing (its B matrices start at zero), and a trained one is a
~12 MB file that generate.py merges into the teacher with --lora.

    # 1. a folder of 32x32 RGBA PNGs and their captions (captions.jsonl, or one .txt per image)
    python train_lora.py train --data my-sprites --trigger "my style" --out runs/my-style

    # 2. compare: rows = prompts, columns = base / LoRA at each strength
    python train_lora.py sheet --lora runs/my-style/lora.safetensors --prompts prompts.txt --out sheet.png

    # 3. use it
    python generate.py pytorch/d62-1224/student-20-step.safetensors --lora runs/my-style/lora.safetensors \\
        --prompt "my style, red apple" --output apple.png

    # 4. base drift: does the LoRA change prompts without the trigger? (a folder of ordinary captioned sprites)
    python train_lora.py leak --data other-sprites --lora runs/my-style/lora.safetensors

    # 5. a smaller file: activation-weighted error per layer, then one rank everywhere or a rank per layer
    python train_lora.py reduce --lora runs/my-style/lora.safetensors --data my-sprites --trigger "my style" --report
    python train_lora.py reduce --lora runs/my-style/lora.safetensors --data my-sprites --trigger "my style" \\
        --rank 16 --out runs/my-style/lora_r16.safetensors

    # 6. a double-ended slider: two folders with the same file names and captions, one per end of a look
    python train_lora.py train --data light --neg-dir dark --slider-names dark,light --out runs/dark-light
    python generate.py ... --lora runs/dark-light/lora.safetensors --lora-strength -1   # the --neg-dir end

Captions describe what is drawn ("red apple with a green leaf, front view"); the trigger is put in front of each
one during training, and the template adds "pixel art, 32px, ". Sprites are also trained mirrored, with
left/right swapped in their captions, unless the caption mentions writing (letters, digits, text).

Text encoders (--text-encoder): by default a new LoRA trains on three at once, "mixed": T5Gemma-2b in fp8 for half of
the training rows, Prism 60M for a quarter and Prism 140M for a quarter, drawn at random for each row. Every caption is
encoded once by each of them, one encoder in memory at a time, and none of the three is gated. A LoRA trained on
T5Gemma alone can lose a character when it is drawn with Prism, which reads names differently; trained on the mix, the
characters we compared held with every encoder. Some styles gain too. --text-encoder t5gemma trains on the original
encoder alone, exactly as before the option; NAME=SHARE,... is your own mix, whose first encoder also encodes for the
validation loss and the drawn priors (val_by_encoder in the log has the validation loss on each).
--text-encoder-dtype without --text-encoder also means t5gemma alone.

Prior preservation (on by default): half of every batch is ordinary sprites with their own captions and no
trigger, so prompts without the trigger stay as they were. By default (--prior-dataset auto) that is the published
prior drawn by the base you train on, downloaded once (1.0: ThalisAI/solstice-prior-d62-1224-dataset, 1,000
sprites; the beta: its 400). For a base without one, or with --prior-dataset none, the teacher draws the first
--prior-n lines of --prior-prompts (default: prior_prompts.txt next to this file) itself, once, into <out>/prior/.
--prior-dir uses a folder of your own sprites instead (same layout as --data). --prior-frac 0 turns it off.
--prior-dataset matched: the teacher draws the training set's own captions (each distinct caption once, without the
trigger) into <out>/prior-matched-<hash>/. Use it for long runs (2,500+ steps), above all characters: it held drift
down far better than the generic prior at 5,000 steps (character 13.8% vs 35.5%, style 19.1% vs 26.7%), with the
same likeness; at 1,000 steps they were equal, so short style runs keep the default. When the name is part of the
captions (character sets train with --trigger ""), name it with --prior-strip "Name" so the prior never shows it.

Sliders (--neg-dir): one adapter trained at +1 on the --data sprites and at -1 on the matching --neg-dir sprites
(the same subjects, pushed to the other end), so its strength runs through zero: +1 one end, -1 the other, 0 the
base. No trigger is needed; each batch is half plus, half minus sprites of the same subjects with the same noise,
and the prior is not used (it would run with the adapter off and teach it nothing).

Longer runs on large sets (each is off by default):
--epoch-shuffle goes through the set in shuffled passes, so every sprite is seen once before any is seen again;
without it each batch is drawn at random. --caption-mix trains each sprite on several wordings of its caption:
--caption-forms FILE has one JSON line per sprite, {"file": "001.png", "short": "red apple", "shuffled": "front view,
red apple"}, and --caption-mix "caption=0.75,short=0.15,shuffled=0.1" gives the shares ("caption" is the set's own
caption). With --epoch-shuffle a sprite's wordings rotate from pass to pass; without it they are drawn at random.
Validation always uses the set's own captions. --text-cache DIR keeps the encoded captions on disk, so a restart or
another run with the same captions skips the text encoders. --extend-to N lets a run that is still learning go on:
at --steps the last three validation losses are compared with the three before them, and training continues to N
only when their mean is lower and one of them is the lowest so far.

Experimental (both off by default): --score-images measures the loss of every training sprite at the start, every
--score-every steps and at the end, and writes a report that flags likely wrong captions, stuck images, odd ones out and
exact copies. It reports only: no sprite is dropped and no caption changed, and the training is the same as without it.
--adaptive-repeats adds hard example mining: after each scoring the sprites with the highest loss are shown more often until the next
one, 1 to 3 times as often as the others by default. The number of steps stays the same.

Data: --data is a folder of PNGs, used as they are, or a pack (pack_32.npz + sprites.jsonl, as build_pack.py writes),
whose stored pixels are used as they are; --data-ids FILE trains on some of a pack's rows. --reduce-colours merge (or
despill+merge) trains a PNG folder after the colour preparation the base model's sprites had (solstice_colours.py:
near-duplicate colours merged within each sprite, optionally magenta-key spill cleared first); the prepared sprites
are cached in <data>/.reduced (--reduce-cache), keyed by file content and settings.

Paired image-to-image training (e.g. a doodle -> sprite LoRA): when --data holds pairs (pairs.jsonl {"key",
"doodle", "sprite", "caption"}, or a metadata.jsonl whose rows add "doodle_file_name" next to "file_name"), every
pair row trains the sprite as the target with the doodle as the input. --pair-mode img2img starts half of the doodle
rows from the doodle itself, x_t = (1 - t) doodle + t noise with t in [--t-lo, --t-hi], and the target velocity
(x_t - sprite) / t, as an image-to-image sampler starts from a picture; ref feeds the doodle through the
self-conditioning input (sc, where the model reads its previous estimate); both (the default) does both. --p-ref is
the share of pair rows that get the doodle at all; the rest, and the prior rows, train as usual.

Hugging Face datasets: --data hf:OWNER/NAME[@REVISION] downloads a dataset repo (into the Hugging Face cache; HF_TOKEN
for private repos, HF_HUB_OFFLINE=1 to use the cached copy) and trains on it: an imagefolder layout, PNGs with a
metadata.jsonl ({"file_name", "text"}, optional "flip") in data/train/ (or train/, or the repo root), data/validation/
held out as the validation set unless --val-list or --val-frac is given, and data/prior/ as --prior-dir when present.
A dataset_info.json "trigger" is the default --trigger. The LoRA's metadata records the repo and its commit
(dataset_repo, dataset_revision). `sheet --prompts hf:OWNER/NAME` uses the repo's prompts.txt. A slider dataset
(data/plus/ and data/minus/, each with train/ and validation/) trains as a slider: plus at +1, minus as the --neg-dir
at -1, and dataset_info.json's "slider_names" as the default --slider-names. A pair dataset is data/train/ with
sprite/ and doodle/ subfolders and a metadata.jsonl of {"file_name": "sprite/...", "doodle_file_name": "doodle/...",
"text"}.

`flip-slider` writes a slider with its two ends swapped (every B matrix negated): strength +x of the new file is
exactly strength -x of the old one.

Teachers: --model d62-1224 (default; 1.0), or an earlier release: d62-1211 (the beta), l62-1204 or r80-1202
(--blocks all+pix adapts the 32x32 pixel blocks of the d62 and l62 teachers). A release's teacher weights are
read from pytorch/<release>/ next to this script, and downloaded from the model repository when they are not there. A LoRA records its teacher in the file's metadata; use it with the same teacher's weights in generate.py.
--checkpoint FILE trains (or scans, sheets, leak-checks) on any Solstice teacher .safetensors instead, e.g. one you
fine-tuned; its config comes from the file's "config" metadata or --config, and the LoRA's metadata names the teacher
from the file's own metadata (release, or run and step), never its path.

Dependencies: torch transformers safetensors numpy pillow (the same as generate.py). Tested on an RTX A6000:
drawing the 400 prior sprites takes about 2 minutes the first time, and 2,000 steps at batch 16 about 9 minutes.
"""

import argparse
import copy
import gc
import hashlib
import json
import math
import re
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# python puts the *real* folder of a symlinked script on sys.path; keep the visible one, so the sibling modules
# resolve inside a Hugging Face cache snapshot (files there are symlinks into blobs/)
import os as _os
import sys as _sys
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import generate as G
import solstice_hub
import solstice_metadata as SM
from lora_checks import check_rows, check_trim, compare_batch

ROOT = Path(__file__).absolute().parent
DEFAULT_MODEL = "d62-1224"   # 1.0; --model picks an earlier release
HF_REPO = "ThalisAI/solstice-62m-pixel-art"
TEACHER = ROOT / "pytorch/d62-1224/teacher.safetensors"
# --model picks the teacher and its config (2026-12-08: l62 support). l62 adds a weight-tied looped core (the
# bottleneck runs 3 times, with a loop embedding) and two 32x32 "pix" DiT blocks; a LoRA on the bottleneck applies
# on every loop. Both heads predict x0 and forward() returns velocity, so the training loss is the same.
MODELS = {
    "r80-1202": ("pytorch/r80-1202/teacher.safetensors", "config.json"),
    "l62-1204": ("pytorch/l62-1204/teacher.safetensors", "configs/l62-1204.json"),
    # d62-1211: l62's layout with the 16x16 decoder run twice (dec_loops 2); a LoRA on outer_decoder applies on both passes
    "d62-1211": ("pytorch/d62-1211/teacher.safetensors", "configs/d62-1211.json"),
    # d62-1224 (1.0, Christmas edition): same layout as d62-1211, trained from scratch on the Christmas pack
    "d62-1224": ("pytorch/d62-1224/teacher.safetensors", "configs/d62-1224.json"),
}
PRIOR_PROMPTS = ROOT / "prior_prompts.txt"
BASE = "d62-1224 teacher"   # the teacher's name in LoRA metadata; main() sets it from --model or --checkpoint
BASE_HASH = None            # --checkpoint: the teacher file's sshs_model_hash, recorded as ss_new_sd_model_hash
LEAK_TS = (0.2, 0.4, 0.6, 0.8)
# where and how the text encoder runs for its one encoding pass (--text-device, --text-encoder-dtype); None = the
# training device and that device's default dtype (bf16 on a GPU, fp32 on the CPU)
TEXT_DEVICE = None
TEXT_DTYPE = None
TEXT_CACHE = None   # --text-cache: folder of encoded captions
# --text-encoder: [(encoder, share of the training rows)], names as in generate.py (generate.TEXT_ENCODERS). The first
# one also encodes for the evaluations, the drawn priors and scan / sheet / leak / reduce.
ENCODERS = [("t5gemma", 1.0)]
MIXED = "t5gemma-fp8=0.5,prism-60m=0.25,prism-140m=0.25"   # --text-encoder mixed, the default for new LoRAs
# arithmetic for every model forward (--precision): "bf16" = bf16 autocast on a GPU (the default; weights stay fp32),
# "fp32" = no autocast. The CPU always computes in fp32.
PRECISION = "bf16"
# tensor dtype of the files a run writes: --save-dtype for the final lora.safetensors, --numbered-save-dtype for the
# numbered lora_NNNNNN.safetensors saves (fp32 by default: they are what --init-lora continues from)
SAVE_DTYPE = "fp32"
NUMBERED_DTYPE = "fp32"

# Which linear layers get adapters. The released LoRAs use all blocks and attn+mlp.
BLOCKS = {
    "all": ("outer_encoder", "bottleneck", "outer_decoder"),
    "outer": ("outer_encoder", "outer_decoder"),  # 16x16 tokens: outlines, shading, palette, texture
    "core": ("bottleneck",),                       # 8x8 tokens: shape, proportions, subject
    "all+pix": ("outer_encoder", "bottleneck", "outer_decoder", "pix_blocks"),  # l62: also the 32x32 pixel blocks
}
LAYERS = {
    "attn+mlp": ("self_attn.qkv", "self_attn.proj", "cross_attn.q", "cross_attn.k", "cross_attn.v",
                 "cross_attn.proj", "mlp.w12", "mlp.w3"),
    "cross": ("cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.proj"),
    # cross-attention in every chosen stack, plus every attn+mlp layer of the 32x32 pixel blocks (sweep 12-17)
    "cross+pixfull": ("cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.proj"),
}
FULL_STACKS = {"cross+pixfull": ("pix_blocks",)}   # stacks that get the whole attn+mlp set under that layer choice

# Mirrored training: side words swap; sprites with drawn writing are never mirrored.
_SIDE = {"left": "right", "right": "left", "leftward": "rightward", "rightward": "leftward",
         "leftwards": "rightwards", "rightwards": "leftwards", "clockwise": "anticlockwise",
         "anticlockwise": "clockwise", "counterclockwise": "clockwise", "counter-clockwise": "clockwise"}
_SIDE_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, _SIDE), key=len, reverse=True)) + r")\b", re.I)
_NO_FLIP = re.compile(r"\b(letter|letters|digit|digits|number \d|numeral|text|word|words|written|reading|"
                      r"lettering|alphabet|initials?|monogram|label(?:led)? with|[a-z]-shaped)\b", re.I)


def shift_t(t, shift):
    """SD3 / Flux timestep shift for t in [0, 1] with t = 1 pure noise: t' = s t / (1 + (s - 1) t). s > 1 moves
    training toward the noisier end (layout, composition), s < 1 toward the clean end (texture); s = 1 returns t
    unchanged. Endpoints stay fixed and the map is monotone."""
    if shift == 1.0:
        return t
    return shift * t / (1 + (shift - 1) * t)


def mirror_text(s):
    def swap(m):
        w = _SIDE[m.group(0).lower()]
        return w.capitalize() if m.group(0)[0].isupper() else w
    return _SIDE_RE.sub(swap, s)


# --- adapters ---------------------------------------------------------------------------------------
PLAN_SEED_OFFSET = 15485863   # --epoch-shuffle and --caption-mix draws, likewise
REPEAT_SEED_OFFSET = 32452843   # --adaptive-repeats: where each sprite's extra views fall, likewise
ENC_SEED_OFFSET = 104729   # the text encoder draws have their own generator (run seed + this)
B_SEED_OFFSET = 7919   # --init-b draws B from its own generator (run seed + this), so A's draws are unchanged


class LoRALinear(nn.Module):
    """y = W x + (alpha / rank) * B (A x). A ~ N(0, 1 / in_features). B starts at zero by default, so a fresh adapter
    is the base layer. init_b > 0 draws B ~ N(0, (init_b * sigma_A)^2) with sigma_A = 1 / sqrt(in_features) (A's std,
    from the init rule) from `gen` (Li et al. 2025, "Beyond Zero Initialization"). compensate keeps the initial A0,
    B0 as frozen buffers and trains delta = scale * (B A - B0 A0), so step 0 is still exactly the base layer."""

    def __init__(self, base, rank, alpha, init_b=0.0, compensate=False, gen=None):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        # sliders: a per-sample sign [B] (+1, -1 or 0) multiplying the adapter output; None = the plain forward
        self.sign = None
        self.A = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        if init_b:
            sigma_a = 1 / math.sqrt(base.in_features)
            self.B = nn.Parameter(torch.randn(base.out_features, rank, generator=gen) * (init_b * sigma_a))
        else:
            self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.compensate = bool(compensate)
        if self.compensate:
            self.register_buffer("A0", self.A.detach().clone())
            self.register_buffer("B0", self.B.detach().clone())

    def forward(self, x):
        if getattr(self, 'fuse_ab', False):
            from fused_adapter import eligible, fused
            if eligible(self, x):
                return fused(self, x)
        if self.sign is not None:   # y = W x + sign * scale * B (A x), one sign per sample (set_sign)
            d = F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale
            if self.compensate:
                d = d - F.linear(F.linear(x, self.A0.to(x.dtype)), self.B0.to(x.dtype)) * self.scale
            return self.base(x) + d * self.sign.to(d.dtype).view(-1, *([1] * (x.dim() - 1)))
        y = self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale
        if self.compensate:
            y = y - F.linear(F.linear(x, self.A0.to(x.dtype)), self.B0.to(x.dtype)) * self.scale
        return y

    def delta(self):
        """The weight change this adapter adds, [out, in] fp32."""
        d = self.B.detach().float() @ self.A.detach().float()
        if self.compensate:
            d = d - self.B0.float() @ self.A0.float()
        return d * self.scale

    def export(self):
        """(A, B) for the file. With compensation, the exact rank-2r equivalent A' = [A; A0], B' = [B, -B0]: then
        B' A' = B A - B0 A0, and saving alpha' = 2 alpha keeps alpha / rank, so every loader (W += strength * alpha /
        rank * B @ A) merges the same delta with no code change."""
        A, B = self.A.detach().float().cpu(), self.B.detach().float().cpu()
        if self.compensate:
            A = torch.cat([A, self.A0.float().cpu()], 0)
            B = torch.cat([B, -self.B0.float().cpu()], 1)
        return A.contiguous(), B.contiguous()


def set_sign(model, sign):
    """Sliders: every adapter in `model` multiplies its output by sign ([B] tensor, one value per sample: +1 one end,
    -1 the other, 0 adapter off); None restores the plain forward. All adapters share the one tensor."""
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.sign = sign


def add_adapters(model, rank, alpha, blocks, layers, init_b=0.0, compensate=False, seed=0):
    stacks, names = BLOCKS[blocks], LAYERS[layers]
    full = FULL_STACKS.get(layers, ())
    targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.split(".")[0] in stacks
               and any(n.endswith("." + k) for k in (LAYERS["attn+mlp"] if n.split(".")[0] in full else names))]
    gen = torch.Generator().manual_seed(seed + B_SEED_OFFSET) if init_b else None
    for n in targets:
        parent, child = n.rsplit(".", 1)
        p = model.get_submodule(parent)
        setattr(p, child, LoRALinear(getattr(p, child), rank, alpha, init_b, compensate, gen))
    return {n: model.get_submodule(n) for n in targets}


def save_lora(adapters, path, meta, dtype="fp32"):
    """Save the adapters with solstice_metadata.lora_metadata(**meta): the keys generate.py reads (rank, alpha, ...),
    kohya-style ss_* training keys, modelspec.* keys and the tensor-data hash; never local paths. Compensated
    adapters are written as their rank-2r equivalent (rank and alpha doubled; trained_rank records r)."""
    state = {}
    for n, m in adapters.items():
        state[f"{n}.A"], state[f"{n}.B"] = m.export()
    if any(m.compensate for m in adapters.values()):
        meta = {**meta, "rank": 2 * meta["rank"], "alpha": 2 * meta["alpha"], "trained_rank": meta["rank"]}
    if dtype == "bf16":   # half the file size; every loader converts A and B to fp32 on load
        state = {k: v.to(torch.bfloat16) for k, v in state.items()}
        meta = {**meta, "save_dtype": "bf16"}
    SM.save_safetensors(state, path, SM.lora_metadata(**meta))


def lora_alpha(a):
    """The alpha the adapters use and the file records. Plain LoRA: --alpha (default: the rank), scale alpha / rank.
    --rslora (rank-stabilised LoRA, Kalajdzievski 2023, arXiv 2312.03732): scale alpha / sqrt(rank), stored as the
    equivalent alpha' = alpha * sqrt(rank), so alpha' / rank = alpha / sqrt(rank) and every loader (W += strength *
    alpha / rank * B @ A) merges the same delta with no code change; rslora / rslora_alpha record the choice."""
    if getattr(a, "rslora", False):
        if not a.alpha:
            raise SystemExit("--rslora needs an explicit --alpha (the scale is alpha / sqrt(rank))")
        return float(a.alpha) * math.sqrt(a.rank)
    return a.alpha or a.rank


def load_init_lora(adapters, path, rank, alpha, blocks, layers, compensate):
    """--init-lora: copy a saved LoRA's A / B into fresh adapters (warm start). Its rank, alpha, blocks, layers and
    adapted layer names must match this run's flags. A compensated file (saved as rank 2r: A' = [A; A0],
    B' = [B, -B0]) is split back exactly and needs --init-compensate with the trained rank r. Returns its metadata."""
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        m = dict(f.metadata() or {})
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    try:
        net = json.loads(m.get("ss_network_args") or "{}")
    except ValueError:
        net = {}
    f_rank, f_alpha = int(m.get("rank", 0)), float(m.get("alpha", 0))
    comp = bool(net.get("init_compensate")) or "trained_rank" in net
    if comp:
        if not compensate:
            raise SystemExit(f"{path} is a compensated adapter saved at rank {f_rank}: continue it with "
                             f"--init-compensate --rank {f_rank // 2} --alpha {f_alpha / 2:g}")
        if (f_rank, f_alpha) != (2 * rank, 2 * float(alpha)):
            raise SystemExit(f"{path}: rank {f_rank} / alpha {f_alpha:g} (compensated) does not match --rank {rank} "
                             f"--alpha {alpha:g} (expected rank {2 * rank}, alpha {2 * float(alpha):g} in the file)")
    else:
        if compensate:
            raise SystemExit(f"{path} is not a compensated adapter: drop --init-compensate to continue it")
        if (f_rank, f_alpha) != (rank, float(alpha)):
            hint = (f" (an rsLoRA file: continue it with --rslora --rank {f_rank} --alpha {m['rslora_alpha']})"
                    if m.get("rslora_alpha") else "")
            raise SystemExit(f"{path}: rank {f_rank} / alpha {f_alpha:g} does not match --rank {rank} --alpha {alpha:g}"
                             f"{hint}")
    if (m.get("blocks"), m.get("layers")) != (blocks, layers):
        raise SystemExit(f"{path}: blocks {m.get('blocks')} / layers {m.get('layers')} do not match --blocks {blocks} "
                         f"--layers {layers}")
    names = {k.rsplit(".", 1)[0] for k in tensors}
    if names != set(adapters):
        raise SystemExit(f"{path} adapts {len(names)} layers, this run {len(adapters)}: not the same model / targets")
    with torch.no_grad():
        for n, mod in adapters.items():
            A, B = tensors[f"{n}.A"].float(), tensors[f"{n}.B"].float()
            if comp:
                mod.A.copy_(A[:rank]); mod.B.copy_(B[:, :rank])
                mod.A0.copy_(A[rank:]); mod.B0.copy_(-B[:, rank:])
            else:
                mod.A.copy_(A); mod.B.copy_(B)
    return m, net


def rel_delta(adapters, w0_sq):
    """||delta W||_F / ||W0||_F over all adapted layers: sqrt(sum of squared delta norms) / sqrt(sum of squared base
    weight norms)."""
    d = sum(float(m.delta().pow(2).sum()) for m in adapters.values())
    return math.sqrt(d / w0_sq)


# --- data -------------------------------------------------------------------------------------------
def read_captions(folder):
    """{file name: record} from a folder's captions.jsonl ({"file", "caption"} per line) or, as in a Hugging Face
    imagefolder, metadata.jsonl ({"file_name", "text"}); either may add per-file fields such as "flip". Each record
    gets "file" and "caption" (stripped). Empty when the folder has neither file."""
    folder = Path(folder)
    for name, key, cap in (("captions.jsonl", "file", "caption"), ("metadata.jsonl", "file_name", "text")):
        if (folder / name).exists():
            recs = {}
            for line in open(folder / name):
                if line.strip():
                    r = json.loads(line)
                    if key not in r or cap not in r:
                        raise SystemExit(f"{folder / name}: every line needs \"{key}\" and \"{cap}\"")
                    recs[r[key]] = {**r, "file": r[key], "caption": (r[cap] or "").strip()}
            return recs
    return {}


def png_names(folder, recs):
    """The folder's PNGs (sorted): every *.png in it, plus any metadata file names in subfolders ("images/a.png")."""
    folder = Path(folder)
    names = {p.name for p in folder.glob("*.png")} | {f for f in recs if f.lower().endswith(".png") and "/" in f}
    missing = [f for f in names if not (folder / f).is_file()]
    if missing:
        raise SystemExit(f"{folder}: {len(missing)} listed images are missing, e.g. {missing[0]}")
    return sorted(names)


def read_folder(folder, names=False, reduce="", cache=""):
    """32x32 PNGs with captions from captions.jsonl ({"file", "caption"} per line), metadata.jsonl ({"file_name",
    "text"}, a Hugging Face imagefolder) or <name>.txt sidecars. names=True also returns the file names (for
    --val-list). reduce (--reduce-colours: "merge" or "despill+merge") returns the sprites after the training pack's
    colour preparation (solstice_colours.py), through the cache in `cache` (default <folder>/.reduced); a caption
    record's "reduce" ("merge", "despill+merge" or "off") overrides the mode for that file."""
    folder = Path(folder)
    recs = read_captions(folder)
    caps = {f: r["caption"] for f, r in recs.items()}
    modes = {f: r["reduce"] for f, r in recs.items() if r.get("reduce")}
    images, texts, files = [], [], []
    for p in (folder / f for f in png_names(folder, caps)):
        text = caps.get(p.relative_to(folder).as_posix())
        if text is None and p.with_suffix(".txt").exists():
            text = p.with_suffix(".txt").read_text().strip()
        if text is None:   # an empty caption in captions.jsonl is allowed (caption-free / trigger-only LoRAs)
            raise SystemExit(f"{p}: no caption (add it to captions.jsonl or {p.with_suffix('.txt').name})")
        im = Image.open(p)
        if im.size != (32, 32):
            raise SystemExit(f"{p}: {im.size[0]}x{im.size[1]}; Solstice sprites are 32x32 (draw or pick native "
                             "32 px art; downscaled images teach blurry pixels)")
        images.append(p if reduce else np.asarray(im.convert("RGBA")))   # reduce: read through the cache below
        texts.append(text)
        files.append(p.relative_to(folder).as_posix())
    if not images:
        raise SystemExit(f"{folder}: no .png files")
    if reduce:
        import solstice_colours as C
        images, info = C.reduce_folder(images, texts, [modes.get(f, reduce) for f in files], cache or folder / ".reduced")
        print(f"colour reduction ({reduce}) of {folder}: {info['cached']} sprites from the cache, {info['prepared']} "
              f"prepared now, {info['unchanged']} left as read (\"reduce\": \"off\"); cache {info['cache']}", flush=True)
        return (images, texts, files) if names else (images, texts)
    return (np.stack(images), texts, files) if names else (np.stack(images), texts)


def is_pack(folder):
    return (Path(folder) / "pack_32.npz").exists() and (Path(folder) / "sprites.jsonl").exists()


def read_pack(folder, ids=""):
    """--data on a pack (pack_32.npz + sprites.jsonl, as build_pack.py writes): the stored palette-indexed pixels as they
    are -> (RGBA uint8 [N, 32, 32, 4], captions, names, flips). The caption is each row's "cell", the name its "id" (for
    --val-list), flips its "flip". ids (--data-ids): a file choosing rows, in its order, one per line: a plain id, or a
    JSON object {"id": ..., "caption": ..., "flip": ...} whose caption / flip (when given) replace the pack's."""
    folder = Path(folder)
    want = None
    if ids:
        want = {}
        for line in open(ids):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            r = json.loads(line) if line.startswith("{") else {"id": line}
            if r["id"] in want:
                raise SystemExit(f"--data-ids {ids}: id {r['id']} is listed twice")
            want[r["id"]] = r
    rows, total = {}, 0
    with open(folder / "sprites.jsonl") as fh:
        for n, line in enumerate(fh):
            total += 1
            r = json.loads(line)
            if want is None or r["id"] in want:
                rows[str(r["id"])] = (n, r)
    if want is not None:
        missing = [i for i in want if i not in rows]
        if missing:
            raise SystemExit(f"--data-ids {ids}: {len(missing)} of {len(want)} ids are not in {folder / 'sprites.jsonl'}, "
                             f"e.g. {missing[:3]}")
        order = list(want)
    else:
        order = list(rows)
    if not order:
        raise SystemExit(f"{folder}: no sprites")
    z = np.load(folder / "pack_32.npz")
    index, palette = z["index"], z["palette"]
    if len(index) != total:
        raise SystemExit(f"{folder}: pack_32.npz holds {len(index)} sprites, sprites.jsonl {total} lines")
    pick = np.array([rows[i][0] for i in order])
    index, palette = index[pick], palette[pick]
    pal = np.concatenate([np.zeros((len(pick), 1, 3), np.uint8), palette], 1)     # [N, 256, 3], entry 0 = transparent
    images = np.zeros((len(pick), 32, 32, 4), np.uint8)
    images[..., :3] = np.take_along_axis(pal, index.reshape(len(pick), -1, 1).astype(np.int64), 1).reshape(len(pick), 32, 32, 3)
    images[..., 3] = np.where(index > 0, 255, 0)
    texts, flips = [], []
    for i in order:
        r, o = rows[i][1], (want[i] if want is not None else {})
        text = o["caption"] if o.get("caption") is not None else r.get("cell", r.get("caption"))
        if text is None:
            raise SystemExit(f"{folder}: sprite {i} has no caption (\"cell\")")
        texts.append(text.strip())
        flips.append(bool(o["flip"] if "flip" in o else r.get("flip", True)))
    print(f"pack {folder}: {len(order)} of {total} sprites" + (f" (--data-ids {ids})" if ids else "")
          + ", pixels as stored", flush=True)
    return images, texts, order, flips


def read_data(a):
    """--data -> (RGBA images, captions, names, per-sprite mirror permission): a pack as it is stored (read_pack), or
    a folder of PNGs (read_folder), with --reduce-colours after the pack's colour preparation."""
    reduce, ids = getattr(a, "reduce_colours", "") or "", getattr(a, "data_ids", "") or ""
    if is_pack(a.data):
        if reduce:
            raise SystemExit("--reduce-colours prepares PNG folders; a pack's pixels are used as they are stored")
        return read_pack(a.data, ids)
    if ids:
        raise SystemExit("--data-ids chooses rows of a pack (pack_32.npz + sprites.jsonl); --data is a folder of PNGs")
    images, texts, files = read_folder(a.data, names=True, reduce=reduce, cache=getattr(a, "reduce_cache", "") or "")
    return with_val_split(a, images, texts, files, read_flips(a.data, files))


def read_flips(folder, files):
    """Per-file mirror permission from captions.jsonl: a record's "flip": false keeps that sprite unmirrored (e.g.
    a dataset that marks drawn text or asymmetric designs). Files without the field (or with .txt sidecars) may be
    mirrored; the caption check (_NO_FLIP) applies on top in every case."""
    flags = {f: bool(r["flip"]) for f, r in read_captions(folder).items() if r.get("flip") is not None}
    return [flags.get(f, True) for f in files]


# --- paired data (image-to-image: doodle -> sprite) ------------------------------------------------------
def is_pair_folder(folder):
    """A pair folder: pairs.jsonl, or a metadata.jsonl / captions.jsonl whose records carry "doodle_file_name"."""
    folder = Path(folder)
    if (folder / "pairs.jsonl").exists():
        return True
    recs = read_captions(folder) if folder.is_dir() else {}
    return bool(recs) and all("doodle_file_name" in r for r in recs.values())


def read_pairs(folder):
    """A pair folder -> (sprites [N,32,32,4] uint8, doodles [N,32,32,4], captions, keys, flips). pairs.jsonl rows are
    {"key", "doodle", "sprite", "caption"} (paths relative to the folder); metadata.jsonl rows (a Hugging Face
    imagefolder) are {"file_name" (the sprite), "doodle_file_name", "text", optional "key"} (key default: the
    sprite's file stem). Either may add "flip": false. --val-list names pair keys."""
    folder = Path(folder)
    if (folder / "pairs.jsonl").exists():
        rows = []
        for line in open(folder / "pairs.jsonl"):
            if line.strip():
                r = json.loads(line)
                if "doodle" not in r or "sprite" not in r:
                    raise SystemExit(f"{folder / 'pairs.jsonl'}: every line needs \"doodle\" and \"sprite\"")
                rows.append({"key": r.get("key") or Path(r["sprite"]).stem, "doodle": r["doodle"],
                             "sprite": r["sprite"], "caption": (r.get("caption") or "").strip(), "flip": r.get("flip")})
    else:
        rows = [{"key": r.get("key") or Path(f).stem, "doodle": r["doodle_file_name"], "sprite": f,
                 "caption": r["caption"], "flip": r.get("flip")} for f, r in sorted(read_captions(folder).items())]
    if not rows:
        raise SystemExit(f"{folder}: no pairs")
    keys = [r["key"] for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{folder}: pair keys repeat")

    def load(rel):
        p = folder / rel
        if not p.is_file():
            raise SystemExit(f"{p}: missing")
        im = Image.open(p).convert("RGBA")
        if im.size != (32, 32):
            raise SystemExit(f"{p}: {im.size[0]}x{im.size[1]}; pairs are 32x32 (draw the doodle on the sprite grid)")
        return np.asarray(im)
    sprites = np.stack([load(r["sprite"]) for r in rows])
    doodles = np.stack([load(r["doodle"]) for r in rows])
    flips = [r["flip"] is None or bool(r["flip"]) for r in rows]
    return sprites, doodles, [r["caption"] for r in rows], keys, flips


def read_pair_data(a):
    """--data pairs -> (sprites, captions, keys, flips, doodles), with a Hugging Face dataset's validation pairs
    appended (their keys as the held-out list, as with_val_split does for sprites)."""
    sprites, doodles, texts, keys, flips = read_pairs(a.data)
    if getattr(a, "data_val", ""):
        v_s, v_d, v_t, v_k, v_f = read_pairs(a.data_val)
        clash = sorted(set(keys) & set(v_k))
        if clash:
            raise SystemExit(f"{a.data_val}: {len(clash)} pair keys also in the training folder, e.g. {clash[0]}")
        a.val_names = set(v_k)
        sprites, doodles = np.concatenate([sprites, v_s]), np.concatenate([doodles, v_d])
        texts, keys, flips = texts + v_t, keys + v_k, flips + v_f
    return sprites, texts, keys, flips, doodles


PAIR_MODES = ("img2img", "ref", "both")


def pair_rows(idx, gen, x0_dd, x0_all, sid, sid_m, flip_ok, a, eval_mode=False):
    """Paired training rows (the published doodle recipe). idx (CPU LongTensor) indexes x0_dd (doodles) and x0_all
    (sprites); sid / sid_m are the caption ids (mirrored captions for sid_m), flip_ok the rows that may be mirrored,
    a the run's options (pair_mode, p_ref, p_empty, t_lo, t_hi, flow_shift). Returns x_t, t, caption ids, target
    velocity, sprite x0 (loss weights), doodle x0 and which rows read the doodle through sc. A bridge (img2img) row
    starts from the doodle: x_t = (1 - t) doodle + t eps, t uniform in [--t-lo, --t-hi], target (x_t - sprite) / t
    (= eps - sprite on the other rows). eval_mode: every row gets the doodle (and bridges in img2img/both), no
    mirroring, no caption dropout."""
    b, device = len(idx), x0_all.device
    dd, ss = x0_dd[idx.to(device)], x0_all[idx.to(device)]
    flip = torch.zeros(b, dtype=torch.bool) if eval_mode else flip_ok[idx] & (torch.rand(b, generator=gen) < 0.5)
    f = flip.to(device)[:, None, None, None]
    dd, ss = torch.where(f, dd.flip(-1), dd), torch.where(f, ss.flip(-1), ss)
    ids = torch.where(flip, sid_m[idx], sid[idx])
    ref = torch.rand(b, generator=gen) < (1.0 if eval_mode else a.p_ref)
    bridge = torch.zeros(b, dtype=torch.bool)
    if a.pair_mode in ("img2img", "both"):
        bridge = torch.ones(b, dtype=torch.bool) if eval_mode else ref & (torch.rand(b, generator=gen) < 0.5)
    if not eval_mode:
        ids = torch.where(torch.rand(b, generator=gen) < a.p_empty, torch.zeros_like(ids), ids)
    t = shift_t(torch.sigmoid(torch.randn(b, generator=gen)), a.flow_shift).clamp(1e-4, 1 - 1e-4)
    tb = a.t_lo + (a.t_hi - a.t_lo) * torch.rand(b, generator=gen)
    t = torch.where(bridge, tb, t).to(device)
    eps = torch.randn(ss.shape, generator=gen).to(device)
    tt = t[:, None, None, None]
    xt = (1 - tt) * torch.where(bridge.to(device)[:, None, None, None], dd, ss) + tt * eps
    target = (xt - ss) / tt
    use_ref = ref.to(device) if a.pair_mode in ("ref", "both") else torch.zeros(b, dtype=torch.bool, device=device)
    return xt, t, ids, target, ss, dd, use_ref


def pair_meta(a):
    """Paired-training metadata: how the doodle went in, so a card (and a retrain) can say exactly what was done."""
    return {"pair_mode": a.pair_mode, "pair_t_lo": f"{a.t_lo:g}", "pair_t_hi": f"{a.t_hi:g}",
            "pair_p_ref": f"{a.p_ref:g}"}


# --- Hugging Face datasets ----------------------------------------------------------------------------
HF = "hf:"


def hf_snapshot(spec):
    """hf:OWNER/NAME[@REVISION] -> (local folder, repo id, commit sha). snapshot_download keeps the files in the
    Hugging Face cache (HF_HOME), reads HF_TOKEN (or a saved login) for private repos and, with HF_HUB_OFFLINE=1,
    uses the cached copy without asking the Hub."""
    repo, _, rev = spec[len(HF):].partition("@")
    if not repo or repo.count("/") != 1:
        raise SystemExit(f"{spec}: give a dataset repo as hf:OWNER/NAME, optionally @REVISION (branch, tag or commit)")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("hf: datasets need huggingface_hub (pip install huggingface_hub)")
    root = Path(snapshot_download(repo_id=repo, repo_type="dataset", revision=rev or None))
    return root, repo, root.name   # the cache's snapshots/<commit sha> folder


def hf_layout(root):
    """A downloaded imagefolder dataset -> {"train", "validation", "prior"} folders (None when absent): data/train/
    (or train/) with its siblings validation/ (or val/) and prior/, else the repo root as the training set. A slider
    repo (data/plus/train/ and data/minus/train/) also gives "neg" and "neg_validation" (the minus end)."""
    root = Path(root)
    for base in (root / "data", root):   # slider repo: plus/ and minus/ configs, each with train/ (+ validation/)
        if (base / "plus" / "train").is_dir() and (base / "minus" / "train").is_dir():
            pick = lambda side, *names: next((base / side / n for n in names if (base / side / n).is_dir()), None)  # noqa: E731
            return {"train": base / "plus" / "train", "validation": pick("plus", "validation", "val"), "prior": None,
                    "neg": base / "minus" / "train", "neg_validation": pick("minus", "validation", "val")}
    for base in (root / "data", root):
        if (base / "train").is_dir():
            pick = lambda *names: next((base / n for n in names if (base / n).is_dir()), None)  # noqa: E731
            return {"train": base / "train", "validation": pick("validation", "val"), "prior": pick("prior")}
    if any(root.glob("*.png")):
        return {"train": root, "validation": None, "prior": None}
    raise SystemExit(f"{root}: no data/train/, train/ or PNGs at the top. train_lora.py reads imagefolder datasets "
                     "(PNGs with metadata.jsonl, {\"file_name\", \"text\"}); Parquet-only datasets are not supported")


def open_data(a, splits=True):
    """--data hf:OWNER/NAME[@REVISION]: download the dataset and point a.data at its training folder; with splits,
    its validation folder is held out (unless --val-list or --val-frac is given), its prior folder is the default
    --prior-dir, and dataset_info.json's "trigger" the default --trigger. Records a.dataset_meta (repo, commit) for
    the LoRA's metadata. A slider dataset sets --neg-dir to its minus end (with its validation folder) and
    --slider-names from dataset_info.json "slider_names" when they are not given. A plain folder is left as it is.
    Either way a --trigger left unset becomes ""."""
    trigger_given = getattr(a, "trigger", None) is not None
    a.dataset_meta, a.data_val, a.neg_val = {}, "", ""
    if str(a.data).startswith(HF):
        root, repo, sha = hf_snapshot(a.data)
        lay = hf_layout(root)
        a.data, a.dataset_meta = str(lay["train"]), {"dataset_repo": repo, "dataset_revision": sha}
        where = lay["train"].relative_to(root).as_posix()
        print(f"dataset {repo} at {sha[:12]}: {where} for training", flush=True)
        if splits:
            info = json.loads((root / "dataset_info.json").read_text()) if (root / "dataset_info.json").exists() else {}
            if lay["validation"] and not getattr(a, "val_list", "") and not getattr(a, "val_frac", 0):
                a.data_val = str(lay["validation"])
                print(f"validation: {lay['validation'].relative_to(root).as_posix()} held out", flush=True)
            if lay.get("neg") and hasattr(a, "neg_dir") and not a.neg_dir:
                a.neg_dir = str(lay["neg"])
                print(f"slider dataset: {lay['neg'].relative_to(root).as_posix()} as --neg-dir (the minus end)", flush=True)
                if a.data_val:
                    if not lay["neg_validation"]:
                        raise SystemExit(f"{repo}: plus/ has a validation split but minus/ has none")
                    a.neg_val = str(lay["neg_validation"])
                names = info.get("slider_names") or {}
                if hasattr(a, "slider_names") and not a.slider_names and names.get("minus") and names.get("plus"):
                    a.slider_names = f"{names['minus']},{names['plus']}"
                    print(f"slider names: {a.slider_names} (minus,plus, from dataset_info.json)", flush=True)
            if lay["prior"] and hasattr(a, "prior_dir") and not a.prior_dir and getattr(a, "prior_frac", 0) > 0:
                a.prior_dir = str(lay["prior"])
                print(f"prior: {lay['prior'].relative_to(root).as_posix()} as --prior-dir", flush=True)
            if hasattr(a, "trigger") and not trigger_given:
                a.trigger = info.get("trigger") or ""
                print(f"trigger: {a.trigger!r} (from the dataset's dataset_info.json; --trigger to change it)"
                      if a.trigger else "trigger: none (the dataset names none)", flush=True)
            elif hasattr(a, "trigger"):
                print(f"trigger: {a.trigger!r} (--trigger)", flush=True)
    if hasattr(a, "trigger") and a.trigger is None:
        a.trigger = ""


PRIOR_N = 400   # --prior-n when it is not given: the teacher draws the first 400 prior prompts
# --prior-dataset auto (the default): the published prior drawn by the base being trained, when there is one
PRIOR_SETS = {
    "d62-1224 teacher": "ThalisAI/solstice-prior-d62-1224-dataset",   # 1.0: 1,000 sprites
    "d62-1211 teacher": "ThalisAI/solstice-prior-d62-1211-dataset",   # beta: 400 sprites
}


def strip_words(text, words):
    """text with every phrase in words removed (case-insensitive, whole words), then the commas tidied."""
    for w in words:
        if w.strip():
            text = re.sub(r"(?i)(?<!\w)" + re.escape(w.strip()) + r"(?!\w)", "", text)
    text = re.sub(r"\s*,\s*(,\s*)+", ", ", text)
    return re.sub(r"\s{2,}", " ", text).strip(" ,")


def matched_prompts(a, texts):
    """--prior-dataset matched: the training captions as the teacher should draw them (distinct, first-seen order),
    with the trigger and every --prior-strip phrase removed; --prior-n keeps a seeded random N of them."""
    words = [w for w in [a.trigger or ""] + list(getattr(a, "prior_strip", None) or []) if w.strip()]
    prompts = [p for p in dict.fromkeys(strip_words(t, words) for t in texts) if p]
    left = [w for w in words if any(re.search(r"(?i)(?<!\w)" + re.escape(w.strip()) + r"(?!\w)", p) for p in prompts)]
    if left:
        raise SystemExit(f"--prior-dataset matched: {left} still in some prompts")
    n = getattr(a, "prior_n", None)
    if n is not None and n < len(prompts):
        keep = sorted(np.random.default_rng(a.seed).choice(len(prompts), n, replace=False))
        prompts = [prompts[i] for i in keep]
    return prompts


def read_prior(a, out, device, texts=None):
    """The prior-preservation set -> (images, texts, flips). --prior-dir reads a folder of captioned sprites.
    Otherwise --prior-dataset: "auto" (the default) downloads the published prior drawn by the base being trained
    (PRIOR_SETS: 1,000 sprites for d62-1224), OWNER/NAME[@REVISION] (or hf:...) a given one, and every row of its
    training split is used unless --prior-n is given. With "none", or "auto" on a base without a published set,
    the teacher draws the first --prior-n (default 400) lines of --prior-prompts into <out>/prior/. Records
    a.prior_meta (repo, commit) for the LoRA's metadata."""
    a.prior_meta = {}
    n = getattr(a, "prior_n", None)
    spec = "" if a.prior_dir else (getattr(a, "prior_dataset", "") or "")
    if spec == "matched":   # the teacher's own drawings of this training set's captions, trigger removed
        import hashlib
        prompts = matched_prompts(a, texts or [])
        if not prompts:
            raise SystemExit("--prior-dataset matched: no training captions to draw")
        drawn_with = [] if "t5gemma" in ENCODERS[0][0] else [ENCODERS[0][0]]   # (T5Gemma in any precision: one key)
        key = hashlib.sha256("\n".join(prompts + [BASE, str(a.seed)] + drawn_with).encode()).hexdigest()[:10]
        print(f"prior: matched, the teacher draws {len(prompts)} distinct training captions without the trigger"
              + (f" (removed: {', '.join(repr(w) for w in a.prior_strip)})" if getattr(a, "prior_strip", None) else ""),
              flush=True)
        p_images, p_texts = draw_prior(prompts, out / f"prior-matched-{key}", device, a.seed)
        a.prior_meta = {"prior_dataset": "matched", "prior_matched_n": str(len(prompts))}
        return p_images, p_texts, [True] * len(p_texts)
    auto = spec == "auto"
    if auto:   # an explicit --prior-prompts means: draw those
        spec = "" if getattr(a, "prior_prompts", None) else PRIOR_SETS.get(BASE, "")
        if not spec and not getattr(a, "prior_prompts", None):
            print(f"prior: no published set for the {BASE}; the teacher draws one", flush=True)
    if spec == "none":
        spec = ""
    snap = None
    if spec:
        try:
            snap = hf_snapshot(spec if spec.startswith(HF) else HF + spec)
        except (SystemExit, Exception) as e:
            if not auto:
                raise
            print(f"prior: could not download {spec} ({type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}); "
                  "the teacher draws one instead", flush=True)
    if snap:
        root, repo, sha = snap
        folder = hf_layout(root)["train"]
        p_images, p_texts, p_files = read_folder(folder, names=True)
        p_flip = read_flips(folder, p_files)
        if n is not None:
            if n > len(p_texts):
                raise SystemExit(f"--prior-n {n}: {repo} has {len(p_texts)} sprites")
            p_images, p_texts, p_flip = p_images[:n], p_texts[:n], p_flip[:n]
        a.prior_meta = {"prior_dataset": repo, "prior_dataset_revision": sha}
        print(f"prior: {len(p_texts)} sprites from {repo} at {sha[:12]}", flush=True)
    elif a.prior_dir:
        p_images, p_texts, p_files = read_folder(a.prior_dir, names=True)
        p_flip = read_flips(a.prior_dir, p_files)
    else:
        prompts = [l.strip() for l in open(getattr(a, "prior_prompts", None) or PRIOR_PROMPTS)
                   if l.strip() and not l.startswith("#")]
        p_images, p_texts = draw_prior(prompts[:PRIOR_N if n is None else n], out / "prior", device, a.seed)
        p_flip = [True] * len(p_texts)
    return p_images, p_texts, p_flip


def with_val_split(a, images, texts, files, flips):
    """A Hugging Face dataset's validation folder (open_data: a.data_val) appended to the set, its names as the
    held-out list (split_val reads a.val_names)."""
    if not getattr(a, "data_val", ""):
        return images, texts, files, flips
    if getattr(a, "neg_dir", "") and not getattr(a, "neg_val", ""):
        raise SystemExit("--neg-dir (sliders) needs matching file names: pass --val-frac or --val-list with an hf: "
                         "dataset that has a validation split (or leave --neg-dir out with a slider dataset: its "
                         "minus end and its validation split are used)")
    cache = getattr(a, "reduce_cache", "") or ""
    v_images, v_texts, v_files = read_folder(a.data_val, names=True, reduce=getattr(a, "reduce_colours", "") or "",
                                             cache=str(Path(cache) / "validation") if cache else "")
    clash = sorted(set(files) & set(v_files))
    if clash:
        raise SystemExit(f"{a.data_val}: {len(clash)} file names also in the training folder, e.g. {clash[0]}")
    a.val_names = set(v_files)
    return (np.concatenate([images, v_images]), texts + v_texts, files + v_files,
            flips + read_flips(a.data_val, v_files))


def hf_prompts(spec):
    """sheet --prompts hf:OWNER/NAME[@REVISION]: the dataset repo's prompts.txt; a file path as it is."""
    if not str(spec).startswith(HF):
        return spec
    root, repo, sha = hf_snapshot(spec)
    if not (root / "prompts.txt").exists():
        raise SystemExit(f"{repo}: no prompts.txt in the dataset")
    print(f"prompts: prompts.txt of {repo} at {sha[:12]}", flush=True)
    return root / "prompts.txt"


_TILE = re.compile(r"^(.+?)[_.-]*tile(\d+)\.png$", re.I)


def tile_sets(files):
    """--set-batch: [S, 16] indices of the complete 16-tile sets, from file names <set>__tile<N>.png (N 0..15; tile15
    is all terrain A, tile0 all terrain B). Incomplete sets are left out of the set batches."""
    groups = {}
    for k, f in enumerate(files):
        m = _TILE.match(f)
        if m and int(m.group(2)) < 16:
            groups.setdefault(m.group(1), {})[int(m.group(2))] = k
    return torch.tensor([[g[i] for i in range(16)] for g in groups.values() if len(g) == 16], dtype=torch.long)


def read_neg(folder, files, texts, reduce="", cache=""):
    """--neg-dir (sliders): the minus-end sprites, which must have exactly the --data folder's file names and
    captions (the same subjects pushed to the other end). Returns the images in the same order."""
    images, n_texts, n_files = read_folder(folder, names=True, reduce=reduce, cache=cache)
    if n_files != files:
        miss = sorted(set(files) ^ set(n_files))
        raise SystemExit(f"--neg-dir {folder}: file names differ from --data ({len(miss)} not in both, e.g. {miss[:3]})")
    bad = [f for f, x, y in zip(files, texts, n_texts) if x != y]
    if bad:
        raise SystemExit(f"--neg-dir {folder}: {len(bad)} captions differ from --data, e.g. {bad[0]}")
    return images


def read_neg_data(a, files, texts):
    """The minus-end sprites for --data's files (read_neg), with an hf: slider dataset's minus validation folder
    (a.neg_val) read for the validation names with_val_split appended at the end."""
    reduce, cache = getattr(a, "reduce_colours", "") or "", getattr(a, "reduce_cache", "") or ""
    if not getattr(a, "neg_val", ""):
        return read_neg(a.neg_dir, files, texts, reduce, cache)
    nv = len(a.val_names)
    return np.concatenate([read_neg(a.neg_dir, files[:-nv], texts[:-nv], reduce, cache),
                           read_neg(a.neg_val, files[-nv:], texts[-nv:], reduce,
                                    str(Path(cache) / "neg_validation") if cache else "")])


def flip_slider(a):
    """flip-slider: the same slider with its ends swapped. Every B matrix is negated, so strength +x of the new file
    is exactly strength -x of the old; slider_minus / slider_plus swap and the range is mirrored (or --range)."""
    from safetensors import safe_open
    with safe_open(str(a.lora), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        state = {k: f.get_tensor(k).clone() for k in f.keys()}
    if meta.get("slider") != "true":
        raise SystemExit(f"{a.lora}: not a slider (metadata slider != true)")
    n = 0
    for k in state:
        if k.endswith(".B"):
            state[k] = -state[k]
            n += 1
    if not n:
        raise SystemExit(f"{a.lora}: no .B tensors")
    lo, hi = (float(x) for x in (meta.get("slider_range") or "-1,1").split(","))
    if a.range:
        lo, hi = (float(x) for x in a.range.split(","))
    else:
        lo, hi = -hi, -lo
    meta.update({"slider_minus": meta.get("slider_plus", "plus"), "slider_plus": meta.get("slider_minus", "minus"),
                 "slider_range": f"{lo:g},{hi:g}", "slider_flipped": "true"})
    if a.name:
        meta["ss_output_name"] = a.name
    SM.save_safetensors(state, a.out, meta)
    print(f"{a.out}: {n} B matrices negated; minus = {meta['slider_minus']}, plus = {meta['slider_plus']}, "
          f"range {meta['slider_range']}", flush=True)


# --- reduce -----------------------------------------------------------------------------------------
REDUCE_LADDER = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)


def lora_factors(path):
    """A LoRA file's deltas as SVD factors: {module: (U, S, V)} with dW = U diag(S) V^T = (alpha / rank) * B @ A,
    computed exactly in float64 from the thin factors (QR of B and A^T, then the SVD of a small rank x rank core).
    alpha and rank come from the file's metadata, which covers every file train_lora.py writes: an rsLoRA file stores
    alpha * sqrt(rank) as its alpha, so alpha / rank is already its alpha / sqrt(rank) scale, and a compensated file
    (rank 2r, B' = [B, -B0]) gives B A - B0 A0. Returns (metadata, factors)."""
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        names = sorted({k.rsplit(".", 1)[0] for k in f.keys() if k.endswith(".A")})
        scale = float(meta.get("alpha", 16)) / float(meta.get("rank", 16))
        out = {}
        for n in names:
            A, B = f.get_tensor(f"{n}.A").double(), f.get_tensor(f"{n}.B").double()
            qb, rb = torch.linalg.qr(B)
            qa, ra = torch.linalg.qr(A.T)
            u, s, vh = torch.linalg.svd(scale * rb @ ra.T)
            out[n] = (qb @ u, s, qa @ vh.T)
    return meta, out


# --- shared -----------------------------------------------------------------------------------------
def lora_scale(meta):
    """alpha / rank from a LoRA file's metadata (the same rule as lora_factors: rsLoRA files store alpha * sqrt(rank))."""
    return float(meta.get("alpha", 16)) / float(meta.get("rank", 16))


def shared_component(gram):
    """Top principal component of a set of deltas from their Gram matrix (uncentred: each delta scaled to unit norm, so
    every LoRA weighs the same). Returns (lam, v, share): lam = top eigenvalue of the cosine matrix (1 = no shared
    direction, N = all identical), v = its unit eigenvector and share[i] = lam * v[i]^2, the fraction of LoRA i's
    energy along the shared direction d = sum_j v_j n_j / sqrt(lam). The shares always average lam / N >= 1 / N, so
    compare sets of the same size, or use excess = (lam - 1) / (N - 1)."""
    d = gram.diagonal().clamp(min=1e-300).sqrt()
    c = gram / d[:, None] / d[None, :]
    lam, vec = torch.linalg.eigh(c)
    lam, v = float(lam[-1]), vec[:, -1]
    if float(v.sum()) < 0:
        v = -v
    return lam, v, lam * v ** 2


def probe_share(cross, gram_diag_set, probe_sq, lam, v):
    """Fraction of each probe delta's energy along a set's shared direction: cross[p, j] = <probe p, set delta j>."""
    n = cross / gram_diag_set.clamp(min=1e-300).sqrt()[None, :]
    return (n @ v) ** 2 / lam / probe_sq.clamp(min=1e-300)


def shared_lora(a):
    """shared: the direction a set of LoRAs has in common (see the subcommand help)."""
    from safetensors import safe_open
    files = list(a.lora) + list(a.probe)
    labels = list(a.labels) or [Path(p).stem if Path(p).stem not in ("lora",) else Path(p).parent.name for p in a.lora]
    if len(labels) != len(a.lora):
        raise SystemExit("--labels: one per --lora file")
    plabels = list(a.probe_labels) or [Path(p).stem for p in a.probe]
    if len(plabels) != len(a.probe):
        raise SystemExit("--probe-labels: one per --probe file")
    if len(a.lora) < 2:
        raise SystemExit("shared needs at least two --lora files")
    handles = [safe_open(str(p), framework="pt", device="cpu") for p in files]
    metas = [dict(h.metadata() or {}) for h in handles]
    scales = [lora_scale(m) for m in metas]
    mods = [{k.rsplit(".", 1)[0] for k in h.keys() if k.endswith(".A")} for h in handles]
    n, total = len(a.lora), len(files)
    names = sorted(set.intersection(*mods[:n]))   # the set's common layers; a probe without one counts as zero there
    if not names:
        raise SystemExit("the files share no adapted layers")
    skipped = sorted(set.union(*mods[:n]) - set(names))
    probe_missing = {lb: sum(nm not in m for nm in names) for lb, m in zip(plabels, mods[n:])}
    layers = {}
    e_set = torch.zeros(n, dtype=torch.float64)
    sh_e = torch.zeros(n, dtype=torch.float64)
    p_e = torch.zeros(total - n, dtype=torch.float64)
    p_sh = torch.zeros(total - n, dtype=torch.float64)
    g_global = torch.zeros(total, total, dtype=torch.float64)
    for name in names:
        rows = [(s * h.get_tensor(f"{name}.B").double() @ h.get_tensor(f"{name}.A").double()).flatten()
                if name in m else None for h, s, m in zip(handles, scales, mods)]
        x = torch.stack([r if r is not None else torch.zeros_like(rows[0]) for r in rows])
        del rows
        g = x @ x.T
        del x
        g_global += g
        lam, v, share = shared_component(g[:n, :n])
        e = g.diagonal()
        layers[name] = {"lam": lam, "excess": (lam - 1) / (n - 1), "share": share.tolist(), "energy": e[:n].tolist()}
        e_set += e[:n]
        sh_e += e[:n] * share
        if total > n:
            ps = probe_share(g[n:, :n], e[:n], e[n:], lam, v)
            layers[name]["probe_share"] = ps.tolist()
            layers[name]["probe_energy"] = e[n:].tolist()
            p_e += e[n:]
            p_sh += e[n:] * ps
    lam_g, v_g, share_g = shared_component(g_global[:n, :n])
    d = g_global.diagonal().sqrt()
    cos = g_global / d[:, None] / d[None, :]
    off = cos[:n, :n][~torch.eye(n, dtype=torch.bool)]
    pooled = sh_e / e_set
    out = {"files": [str(p) for p in a.lora], "labels": labels, "n": n, "layers_used": len(names),
           "layers_skipped": skipped,
           "global": {"lam": lam_g, "excess": (lam_g - 1) / (n - 1), "share": dict(zip(labels, share_g.tolist())),
                      "mean_share": float(share_g.mean()), "mean_pairwise_cos": float(off.mean())},
           "per_layer_pooled": {"share": dict(zip(labels, pooled.tolist())), "mean_share": float(pooled.mean()),
                                "mean_lam": sum(ly["lam"] for ly in layers.values()) / len(layers),
                                "mean_excess": sum(ly["excess"] for ly in layers.values()) / len(layers)},
           "pairwise_cos": cos[:n, :n].tolist(), "layers": layers}
    if total > n:
        pg = probe_share(g_global[n:, :n], g_global.diagonal()[:n], g_global.diagonal()[n:], lam_g, v_g)
        out["probes"] = {"files": [str(p) for p in a.probe], "labels": plabels, "layers_missing": probe_missing,
                         "global_share": dict(zip(plabels, pg.tolist())),
                         "per_layer_pooled_share": dict(zip(plabels, (p_sh / p_e).tolist())),
                         "cos_to_set": {lb: dict(zip(labels, cos[n + i, :n].tolist())) for i, lb in enumerate(plabels)}}
    # by layer kind (the module path without its block number), energy-weighted over the set
    kinds = {}
    for name, ly in layers.items():
        k = re.sub(r"\.\d+\.", ".", name)
        e = torch.tensor(ly["energy"])
        acc = kinds.setdefault(k, [0.0, 0.0, 0])
        acc[0] += float((e * torch.tensor(ly["share"])).sum())
        acc[1] += float(e.sum())
        acc[2] += 1
    out["by_kind"] = {k: {"share": s / t if t > 0 else 0.0, "layers": c} for k, (s, t, c) in sorted(kinds.items())}
    w = max(len(s) for s in labels + plabels + ["LoRA"])
    print(f"{n} LoRAs, {len(names)} shared layers" + (f" ({len(skipped)} skipped: not in every file)" if skipped else ""))
    print(f"global: lam {lam_g:.3f} of {n} (excess {(lam_g - 1) / (n - 1):.3f}), mean share {share_g.mean():.4f}, "
          f"mean pairwise cos {off.mean():.4f}")
    print(f"per layer: mean lam {out['per_layer_pooled']['mean_lam']:.3f}, mean excess "
          f"{out['per_layer_pooled']['mean_excess']:.3f}, pooled mean share {pooled.mean():.4f}")
    print(f"{'LoRA':{w}s}  global  per-layer")
    for i, lb in enumerate(labels):
        print(f"{lb:{w}s}  {share_g[i]:.4f}  {pooled[i]:.4f}")
    if total > n:
        print("probes (share along the set's shared direction):")
        for i, lb in enumerate(plabels):
            miss = f"  ({probe_missing[lb]} of the set's layers absent: zero there)" if probe_missing[lb] else ""
            print(f"{lb:{w}s}  {out['probes']['global_share'][lb]:.4f}  {out['probes']['per_layer_pooled_share'][lb]:.4f}"
                  + miss)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
        print(f"wrote {a.out}")
    return out


@torch.no_grad()
def capture_inputs(model, adapters, text, x0, caps, ts, device, seed=0, batch=32):
    """Second moments C = sum x x^T of the inputs each adapted layer sees, with the LoRA applied: every sprite in x0
    noised at each t (fixed noise from `seed`), with its caption and with the empty caption (both halves of CFG),
    self-conditioning from a first pass as in sampling. Returns {module: C (in x in, float64, CPU)}, rows seen."""
    covs, hooks = {}, []

    def hook(name):
        def fn(mod, inp):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            c = x.T @ x
            covs[name] = covs[name] + c if name in covs else c
        return fn

    autocast = dict(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and PRECISION == "bf16")
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = text.ids(caps)
    rows = 0
    for i in range(0, len(x0), batch):
        xb, ib = x0[i:i + batch], ids[i:i + batch]
        for ib_ in (ib, torch.zeros_like(ib)):
            tok, mask, pool = text.get(ib_)
            for t in ts:
                eps = torch.randn(xb.shape, generator=g).to(device)
                xt = (1 - t) * xb + t * eps
                tt = torch.full((len(xb),), float(t), device=device)
                with torch.autocast(**autocast):
                    v = model(xt, tt, pool, tok, mask, sc=torch.zeros_like(xt)).float()
                    sc = (xt - t * v).clamp(-1, 1)
                    hooks = [m.register_forward_pre_hook(hook(n)) for n, m in adapters.items()]
                    model(xt, tt, pool, tok, mask, sc=sc)
                for h in hooks:
                    h.remove()
                rows += len(xb)
    return {n: c.double().cpu() for n, c in covs.items()}, rows


def act_weights(factors, covs):
    """Per module and singular direction i, its share of the output change on the captured inputs:
    w_i = s_i^2 * v_i^T C v_i = ||s_i X v_i||^2. The left vectors are orthonormal, so the output error of a rank-k
    cut is exactly ||(dW - dW_k) X^T||^2 = sum_{i >= k} w_i: no cross terms."""
    out = {}
    for n, (u, s, v) in factors.items():
        q = ((covs[n] @ v) * v).sum(0).clamp(min=0)
        out[n] = (s ** 2) * q
    return out


def act_error(w, k):
    """Activation-weighted truncation error of a rank-k cut: ||(dW - dW_k) X|| / ||dW X|| (0 = lossless)."""
    tot = float(w.sum())
    return math.sqrt(max(float(w[k:].sum()), 0.0) / tot) if tot > 0 else 0.0


def pooled_error(weights, ranks):
    """The same over every layer at once: sqrt(sum of dropped output energy / sum of all output energy)."""
    tot = sum(float(w.sum()) for w in weights.values())
    lost = sum(float(w[ranks[n]:].sum()) for n, w in weights.items())
    return math.sqrt(max(lost, 0.0) / tot) if tot > 0 else 0.0


def choose_ranks(weights, full_rank, rank=0, target=0.0, per_layer=False, floor=4, cap=0):
    """{module: rank}. rank: one rank everywhere. target + per_layer: each layer its lowest rank whose own error is
    <= target. target alone: the lowest single rank whose pooled error is <= target. Always within [floor, cap]
    (cap 0 = the file's rank) and never above a layer's own rank."""
    cap = min(cap or full_rank, full_rank)
    floor = min(floor, cap)
    lim = {n: len(w) for n, w in weights.items()}
    if rank:
        r = max(floor, min(rank, cap))
        return {n: min(r, lim[n]) for n in weights}
    if not target:
        raise SystemExit("give --rank N or --target E")
    if per_layer:
        out = {}
        for n, w in weights.items():
            k = next((k for k in range(floor, cap + 1) if act_error(w, k) <= target), cap)
            out[n] = min(k, lim[n])
        return out
    for r in range(floor, cap + 1):
        ranks = {n: min(r, lim[n]) for n in weights}
        if pooled_error(weights, ranks) <= target:
            return ranks
    return {n: min(cap, lim[n]) for n in weights}


def reduced_state(factors, ranks):
    """B_k = U_k sqrt(S_k), A_k = sqrt(S_k) V_k^T: the scale and singular values are absorbed, so the file is used
    at alpha / rank = 1."""
    state = {}
    for n, (u, s, v) in factors.items():
        k = ranks[n]
        sq = s[:k].sqrt()
        state[f"{n}.B"] = (u[:, :k] * sq).float().contiguous()
        state[f"{n}.A"] = (v[:, :k] * sq).T.float().contiguous()
    return state


def reduced_meta(meta, ranks, info):
    """Metadata of a reduced file: rank = alpha = the largest layer rank (scale 1 in every loader that reads
    alpha / rank from the metadata); per-layer files also list each layer's rank (rank_pattern, JSON)."""
    hi = max(ranks.values())
    m = {k: v for k, v in meta.items() if k not in ("rslora", "rslora_alpha", "trained_rank", "modelspec.hash_sha256",
                                                    "sshs_model_hash")}
    m.update(rank=str(hi), alpha=str(hi), ss_network_dim=str(hi), ss_network_alpha=str(hi),
             reduced_from_rank=meta.get("rank", ""), reduced_from_alpha=meta.get("alpha", ""),
             reduced_from_rslora=meta.get("rslora", "false"), **{f"reduce_{k}": str(v) for k, v in info.items()})
    if len(set(ranks.values())) > 1:
        m["rank_pattern"] = json.dumps(ranks, separators=(",", ":"))
    return m


def reduce_lora(a):
    """reduce: rank analysis and SVD rank reduction of a LoRA file (see the subcommand help)."""
    device = G.resolve_device(a.device)
    meta, factors = lora_factors(a.lora)
    full_rank = int(meta.get("rank", 16))
    # activations: the LoRA's own sprites (--data, optional --trigger) and/or sprites it draws from --prompts
    model, _ = teacher_with_adapters(device, a.lora)
    adapters = {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    caps, imgs = [], []
    if a.data:
        images, texts = read_folder(a.data)
        idx = np.random.default_rng(a.seed).permutation(len(images))[:a.n]
        caps += [template(with_trigger(a.trigger, texts[i])) for i in idx]
        imgs.append(images[idx])
    prompts = [l.strip() for l in open(hf_prompts(a.prompts)) if l.strip() and not l.startswith("#")] \
        if a.prompts else []
    p_caps = [template(p) for p in prompts for _ in range(a.seeds)]
    if not caps and not p_caps:
        raise SystemExit("reduce needs --data and/or --prompts for the activation capture")
    text = Texts(caps + p_caps, device)
    x0 = [to_x0(np.concatenate(imgs), device)] if imgs else []
    if p_caps:   # the LoRA's own drawings at strength 1 (teacher sampling)
        x0.append(sample_batch(model, text, text.ids(p_caps), [s for _ in prompts for s in range(a.seeds)], device))
    x0 = torch.cat(x0)
    covs, n_rows = capture_inputs(model, adapters, text, x0, caps + p_caps, a.t, device, a.seed)
    # how strong the LoRA is where it acts: ||dW X|| / ||W X|| per layer and pooled (W = the base layer's weight)
    base_sq = {n: float(((covs[n] @ (w := adapters[n].base.weight.detach().double().cpu()).T) * w.T).sum())
               for n in factors}
    del model, text
    weights = act_weights(factors, covs)
    strength = {n: math.sqrt(float(weights[n].sum()) / base_sq[n]) if base_sq[n] > 0 else 0.0 for n in factors}
    ladder = [r for r in REDUCE_LADDER if r <= full_rank]
    jobs = [(r, 0.0) for r in a.rank] + [(0, t) for t in a.target]   # one output file per --rank / --target value
    ranks = choose_ranks(weights, full_rank, jobs[0][0], jobs[0][1], a.per_layer, a.floor, a.cap) \
        if len(jobs) == 1 else None
    report = {"lora": Path(a.lora).name, "rank": full_rank, "alpha": float(meta.get("alpha", 16)),
              "rslora": meta.get("rslora") == "true", "sprites": len(x0), "t": a.t,
              "strength": math.sqrt(sum(float(w.sum()) for w in weights.values()) / sum(base_sq.values())),
              "pooled_error": {r: pooled_error(weights, {n: min(r, len(w)) for n, w in weights.items()})
                               for r in ladder},
              "layers": {n: {"shape": list(factors[n][0].shape[:1]) + list(factors[n][2].shape[:1]),
                             "strength": strength[n], "error": {r: act_error(w, r) for r in ladder},
                             **({"rank": ranks[n]} if ranks else {})} for n, w in weights.items()}}
    for tgt in a.report_targets:
        pl = choose_ranks(weights, full_rank, 0, tgt, True, a.floor, a.cap)
        un = choose_ranks(weights, full_rank, 0, tgt, False, a.floor, a.cap)
        report.setdefault("targets", {})[f"{tgt:g}"] = {
            "uniform_rank": max(un.values()), "uniform_pooled_error": pooled_error(weights, un),
            "per_layer_mean_rank": sum(pl.values()) / len(pl), "per_layer_max_rank": max(pl.values()),
            "per_layer_pooled_error": pooled_error(weights, pl),
            "per_layer_params": sum(k * sum(factors[n][0].shape[:1] + factors[n][2].shape[:1]) for n, k in pl.items()),
            "uniform_params": sum(k * sum(factors[n][0].shape[:1] + factors[n][2].shape[:1]) for n, k in un.items())}
    # the table
    show = [r for r in (4, 8, 16, 32, 64) if r <= full_rank]
    print(f"{Path(a.lora).name}: rank {full_rank}, alpha {report['alpha']:g}"
          f"{' (rsLoRA)' if report['rslora'] else ''}, {len(weights)} layers, activations from {len(x0)} sprites x "
          f"{len(a.t)} t x 2 (caption / empty)", flush=True)
    print(f"{'layer':44s} {'out x in':>11s} " + " ".join(f"err@{r:<4d}" for r in show) + ("  rank" if ranks else ""))
    for n, L in report["layers"].items():
        print(f"{n:44s} {L['shape'][0]:>5d}x{L['shape'][1]:<5d} " + " ".join(f"{L['error'][r]:8.4f}" for r in show)
              + (f"  {L['rank']:4d}" if ranks else ""))
    print(f"{'pooled (all layers)':44s} {'':11s} " + " ".join(f"{report['pooled_error'][r]:8.4f}" for r in show))
    print(f"strength ||dW X|| / ||W X|| over all layers: {report['strength']:.4f}")
    for tgt, T_ in report.get("targets", {}).items():
        print(f"target {tgt}: uniform rank {T_['uniform_rank']} (pooled {T_['uniform_pooled_error']:.4f}); per-layer "
              f"mean {T_['per_layer_mean_rank']:.1f} / max {T_['per_layer_max_rank']} (pooled "
              f"{T_['per_layer_pooled_error']:.4f}), params {T_['per_layer_params']} vs {T_['uniform_params']}")
    if a.report_json:
        Path(a.report_json).write_text(json.dumps(report, indent=1) + "\n")
    if a.report or not jobs:
        if not a.report:
            print("(no --rank or --target: report only)")
        return report
    if len(jobs) > 1 and "{}" not in str(a.out):
        raise SystemExit("several --rank / --target values: put {} in --out (replaced by the rank or target)")
    report["written"] = []
    for r, tgt in jobs:
        ranks = choose_ranks(weights, full_rank, r, tgt, a.per_layer, a.floor, a.cap)
        out = Path(str(a.out).replace("{}", str(r) if r else f"{tgt:g}"))
        err = pooled_error(weights, ranks)
        info = {"layout": "per-layer" if a.per_layer and not r else "uniform", "target": f"{tgt:g}",
                "floor": a.floor, "pooled_error": f"{err:.6f}", "source": Path(a.lora).name}
        SM.save_safetensors(reduced_state(factors, ranks), out, reduced_meta(meta, ranks, info))
        rec = {"out": str(out), "layout": info["layout"], "rank": r, "target": tgt, "pooled_error": err,
               "max_rank": max(ranks.values()), "mean_rank": sum(ranks.values()) / len(ranks), "ranks": ranks}
        report["written"].append(rec)
        print(f"saved {out}: {info['layout']} rank {rec['max_rank']} (mean {rec['mean_rank']:.1f}), pooled activation "
              f"error {err:.4f}", flush=True)
    if a.report_json:
        Path(a.report_json).write_text(json.dumps(report, indent=1) + "\n")
    return report


def slider_meta(a):
    """Slider metadata: slider = true, the two ends' names (minus = strength -1, the --neg-dir sprites; plus = +1)
    and the usable strength range, so cards and loaders can show a range through zero."""
    minus, plus = (a.slider_names.split(",") + ["", ""])[:2] if a.slider_names else ("minus", "plus")
    lo, hi = (float(x) for x in a.slider_range.split(","))
    return {"slider": "true", "slider_minus": minus.strip() or "minus", "slider_plus": plus.strip() or "plus",
            "slider_range": f"{lo:g},{hi:g}"}


def pair(z):
    """Sliders: the same draws for each subject's plus and minus sprite (batch = [plus half; minus half])."""
    return torch.cat([z, z])


SCHEDULES = ("constant", "cosine", "hold-decay", "wsd")
# the ss_lr_scheduler name each --schedule writes (constant and cosine keep their earlier names)
SCHEDULER_NAMES = {"constant": "constant_with_warmup", "cosine": "cosine_with_min_lr",
                   "hold-decay": "hold_cosine_with_min_lr", "wsd": "warmup_stable_decay"}
# default --cooldown-floor per schedule: 0.1x for cosine / hold-decay (the earlier --cosine and train_lora_uni.py
# defaults), 1/30 for wsd (train_model.py's DEFAULT_FLOOR); --decay-frac default = train_model.py's DEFAULT_COOLDOWN
SCHEDULE_FLOORS = {"cosine": 0.1, "hold-decay": 0.1, "wsd": 1e-5 / 3e-4}
DEFAULT_DECAY_FRAC = 0.15


def schedule_name(a):
    """The --schedule in effect: --schedule, else cosine for the --cosine alias, else constant."""
    sched = getattr(a, "schedule", None)
    if getattr(a, "cosine", False):
        if sched not in (None, "cosine"):
            raise SystemExit(f"--cosine is an alias of --schedule cosine; it does not combine with --schedule {sched}")
        return "cosine"
    return sched or "constant"


def schedule_floor(a):
    f = getattr(a, "cooldown_floor", None)
    return SCHEDULE_FLOORS.get(schedule_name(a), 0.0) if f is None else f


def decay_start(start, a):
    """Steps after the start step at which the decay begins (never inside the warmup):
    cosine: the end of the warmup; hold-decay: --hold-frac of the run; wsd: --cooldown-from (an absolute step, as in
    train_model.py), else the last --decay-frac of the run."""
    n, sched = a.steps - start, schedule_name(a)
    if sched == "hold-decay":
        return max(a.warmup, int(getattr(a, "hold_frac", 0.0) * n))
    if sched == "wsd":
        cf = getattr(a, "cooldown_from", None)
        df = getattr(a, "decay_frac", None)
        h = cf - start if cf else n - int(n * (DEFAULT_DECAY_FRAC if df is None else df))
        return max(a.warmup, h)
    return a.warmup


def lr_factor(step, start, a):
    """The lr factor at `step`. Linear warmup over --warmup steps from the start step, then by --schedule:
    constant: 1; cosine (or --cosine): decay to --cooldown-floor [0.1] at --steps; hold-decay: 1 until --hold-frac of
    the run, then decay to the floor [0.1] (train_lora_uni.py's UNI_HOLD / UNI_FLOOR); wsd: 1 until --cooldown-from
    or the last --decay-frac [0.15] of the run, then decay to the floor [1/30] (train_model.py's cooldown).
    --cooldown-shape picks the decay curve: cosine [default] or linear."""
    s = step - start
    sched = schedule_name(a)
    if s <= a.warmup or sched == "constant":
        return min(1.0, s / a.warmup)
    h = decay_start(start, a)
    if s <= h:
        return 1.0
    floor = schedule_floor(a)
    n = max(1, a.steps - start - h)
    if getattr(a, "cooldown_shape", "cosine") == "linear":
        return floor + (1 - floor) * (1 - min(1.0, (s - h) / n))
    # written as pi * (s - h) / n, as the earlier --cosine and train_lora_uni.py were, so the floats match bit for bit
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (s - h) / n))


def schedule_meta(a):
    """LoRA metadata for the lr schedule: ss_lr_scheduler plus the knobs that shaped it (constant: none)."""
    sched = schedule_name(a)
    meta = dict(scheduler=SCHEDULER_NAMES[sched])
    if sched == "constant":
        return meta
    meta.update(lr_schedule=sched, lr_floor=f"{schedule_floor(a):g}",
                lr_decay_shape=getattr(a, "cooldown_shape", "cosine") or "cosine")
    if sched == "hold-decay":
        meta["lr_hold_frac"] = f"{getattr(a, 'hold_frac', 0.0):g}"
    if sched == "wsd":
        cf, df = getattr(a, "cooldown_from", None), getattr(a, "decay_frac", None)
        if cf:
            meta["lr_cooldown_from"] = str(cf)
        else:
            meta["lr_decay_frac"] = f"{DEFAULT_DECAY_FRAC if df is None else df:g}"
    return meta


def consistency_loss(xt, t, v, cons_a, cons_b):
    """--consistency: each tile's predicted x0 should equal tile15's (terrain A) / tile0's (terrain B) wherever the
    training tiles are identical to them. xt, v: [S*16, 4, 32, 32]; cons_a / cons_b: [S, 16, 32, 32] bool masks."""
    ns = len(cons_a)
    xh = (xt - t[:, None, None, None] * v.float()).reshape(ns, 16, *xt.shape[1:])
    ma, mb = cons_a.unsqueeze(2).float(), cons_b.unsqueeze(2).float()
    da, db = (xh - xh[:, 15:16]) ** 2 * ma, (xh - xh[:, 0:1]) ** 2 * mb
    return (da.sum() + db.sum()) / ((ma.sum() + mb.sum()) * xh.shape[2] + 1)


def split_val(files, a):
    """Indices of the held-out sprites: the names in --val-list (grouped splits: whole designs, characters or
    tilesets), else an hf: dataset's validation split, else a random --val-frac share drawn with --seed. Returns
    (train_idx, val_idx), both sorted."""
    n = len(files)
    if getattr(a, "val_list", ""):
        want = {Path(l.strip()).name for l in open(a.val_list) if l.strip() and not l.startswith("#")}
        val_idx = np.array([i for i, f in enumerate(files) if f in want], dtype=int)
        missing = want - set(files)
        if missing:
            print(f"--val-list: {len(missing)} names not in the set (ignored), e.g. {sorted(missing)[:3]}", flush=True)
        if not len(val_idx):
            raise SystemExit(f"--val-list {a.val_list}: none of its names are in the set")
    elif getattr(a, "val_names", None):   # an hf: dataset's validation split (with_val_split)
        val_idx = np.array([i for i, f in enumerate(files) if f in a.val_names], dtype=int)
    elif a.val_frac > 0:
        perm = np.random.default_rng(a.seed).permutation(n)
        val_idx = np.sort(perm[:max(8, int(round(n * a.val_frac)))])
    else:
        return np.arange(n), np.array([], dtype=int)
    return np.setdiff1d(np.arange(n), val_idx), val_idx


def fixed_eval(model, text, x0s, ids_, device, by_t=False, sign=None):
    """Loss on fixed sprites, fixed noise and all nine t in 0.1..0.9 (no self-conditioning, no caption dropout), so
    every evaluation sees exactly the same problems and the curve is comparable step to step (and across runs and
    strengths: `scan` uses the same function). by_t=True also returns the loss at each t ({"0.1": ..., ...}).
    sign (sliders): run every sprite with the adapters at this sign (+1, -1, 0); None leaves them as they are."""
    if not len(ids_):
        return (None, {}) if by_t else None
    tk = {}
    autocast = dict(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and PRECISION == "bf16")
    ge = torch.Generator(device="cpu").manual_seed(1234)
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids_), 64):
            for k in range(1, 10):   # every sprite at all nine t in 0.1..0.9: lower noise in the curve
                xb = x0s[i:i + 64]
                b = len(xb)
                t = torch.full((b,), k / 10.0, device=device)
                eps = torch.randn(xb.shape, generator=ge).to(device)
                tt = t[:, None, None, None]
                xt = (1 - tt) * xb + tt * eps
                tok, mask, pool = text.get(ids_[i:i + b])
                if sign is not None:
                    set_sign(model, torch.full((b,), float(sign), device=device))
                with torch.autocast(**autocast):
                    v = model(xt, t, pool, tok, mask, sc=torch.zeros_like(xt))
                l = (loss_weights(xb) * (v.float() - (eps - xb)) ** 2).mean().item() * b
                tot += l
                n += b
                s, c = tk.get(k, (0.0, 0))
                tk[k] = (s + l, c + b)
    if sign is not None:
        set_sign(model, None)
    if by_t:
        return tot / n, {f"{k / 10:.1f}": s / c for k, (s, c) in sorted(tk.items())}
    return tot / n


def score_images(model, text, ids, x0s, names, levels, draws, device, sign=None, batch=256):
    """The loss of every sprite on its own (the training loss, without self-conditioning or caption dropout), [n, levels,
    draws]. The noise is seeded by the sprite's name, the level and the draw, so a sprite meets the same noise at every
    scoring, with every caption and in every set, and no other random draw moves. sign: as in fixed_eval."""
    autocast = dict(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and PRECISION == "bf16")
    out = torch.zeros(len(ids), len(levels), draws)
    with torch.no_grad():
        for i in range(0, len(ids), batch):
            xb, part = x0s[i:i + batch], names[i:i + batch]
            tok, mask, pool = text.get(ids[i:i + batch])
            if sign is not None:
                set_sign(model, torch.full((len(xb),), float(sign), device=device))
            for j, level in enumerate(levels):
                for d in range(draws):
                    eps = torch.stack([torch.randn(xb.shape[1:], generator=torch.Generator().manual_seed(
                        zlib.crc32(f"{n}|{level:g}|{d}".encode()))) for n in part]).to(device)
                    t = torch.full((len(xb),), float(level), device=device)
                    tt = t[:, None, None, None]
                    xt = (1 - tt) * xb + tt * eps
                    with torch.autocast(**autocast):
                        v = model(xt, t, pool, tok, mask, sc=torch.zeros_like(xt))
                    out[i:i + len(xb), j, d] = (loss_weights(xb) * (v.float() - (eps - xb)) ** 2).mean((1, 2, 3)).cpu()
    if sign is not None:
        set_sign(model, None)
    return out.numpy()


def image_detail(rgba):
    """What makes a sprite's loss high however well it is learned: [n, 4] = 1, log colours, log edges, opaque share."""
    opaque = rgba[..., 3] > 127
    colours = [len(np.unique(x[m][:, :3], axis=0)) for x, m in zip(rgba, opaque)]
    grey = (rgba[..., :3].astype(np.float64) @ [0.299, 0.587, 0.114]) * opaque
    edges = np.abs(np.diff(grey, axis=1)).mean((1, 2)) + np.abs(np.diff(grey, axis=2)).mean((1, 2))
    return np.stack([np.ones(len(rgba)), np.log1p(colours), np.log1p(edges), opaque.mean((1, 2))], 1)


def beyond_detail(loss, detail):
    """log loss minus what the sprite's detail predicts (a least-squares fit over the set): above 0 = harder than
    sprites as detailed."""
    y = np.log(loss)
    return y - detail @ np.linalg.lstsq(detail, y, rcond=None)[0]


def exact_copies(rgba):
    """{index: [indexes with the same pixels, mirrored or not]} for sprites that occur more than once."""
    px = np.where(rgba[..., 3:] > 127, rgba, 0)
    groups = {}
    for i, x in enumerate(px):
        groups.setdefault(min(x.tobytes(), x[:, ::-1].tobytes()), []).append(i)
    return {i: [j for j in g if j != i] for g in groups.values() if len(g) > 1 for i in g}


def caption_reference(trigger, texts):
    """What a caption is compared with: the trigger alone, or without one the first words every caption shares (often a
    character's name). "" when there are none: then the empty prompt."""
    if trigger:
        return trigger
    rows = [t.split(", ") for t in texts]
    k = 0
    while all(len(r) > k + 1 and r[k] == rows[0][k] for r in rows):
        k += 1
    return ", ".join(rows[0][:k])


FLAGS = {   # flag: (what it means, what to do)
    "wrong-caption": ("the caption helps less than the others do, compared with the trigger alone",
                      "check the caption against the image"),
    "stuck-image": ("the loss fell less than for the others, though the caption fits and the base did not already draw it",
                    "look at it; similar images may help"),
    "already-known": ("the base model already draws it well, so it hardly changes", "nothing"),
    "odd-one-out": ("harder for the base model than images with as much detail", "look for damage or a different style"),
    "exact-duplicate": ("the same pixels, or a mirrored copy, occur more than once", "count the copies together"),
}


def image_flags(now, ref, base, detail, share=0.05, trained=True):
    """{flag: bool [n]} from the losses [n] now, with the reference caption, and on the base model. The cut-offs are
    ranks: the worst `share` of the set, or the outer fifth on both counts for already-known. So a clean set has flags
    too, and every one is a suggestion. trained=False (the base model itself): no stuck-image, no already-known."""
    n = len(now)
    k = max(1, round(share * n))

    def worst(x):
        out = np.zeros(n, bool)
        out[np.argsort(-x, kind="stable")[:k]] = True
        return out
    out = {"wrong-caption": worst(np.log(now / ref)), "odd-one-out": worst(beyond_detail(base, detail))}
    if trained:
        change, easy = np.log(now / base), beyond_detail(base, detail)
        out["already-known"] = (easy <= np.quantile(easy, 0.2)) & (change >= np.quantile(change, 0.8))
        out["stuck-image"] = worst(change) & ~out["wrong-caption"] & ~out["already-known"]
    return out


def repeat_range(spec):
    """--adaptive-repeats "1-3" or "3" -> (1, 3)."""
    m = re.fullmatch(r"(?:(\d+)-)?(\d+)", spec.strip())
    lo, hi = (int(m[1] or 1), int(m[2])) if m else (0, 0)
    if not 1 <= lo < hi:
        raise SystemExit(f"--adaptive-repeats {spec}: write LOW-HIGH in whole numbers from 1 up, e.g. 1-3")
    return lo, hi


def next_bands(rank_by, bands, last, held):
    """The band of each sprite until the next scoring, 0 (fewest repeats) to bands - 1: equal shares of the set by
    rank_by, highest on top, at most one band away from the last one. held sprites (wrong-caption) go to band 0."""
    out = np.zeros(len(rank_by), int)
    free = np.flatnonzero(~held)
    order = free[np.argsort(rank_by[free], kind="stable")]
    out[order] = np.arange(len(order)) * bands // max(1, len(order))
    out = np.clip(out, last - 1, last + 1)
    out[held] = 0
    return out


def repeat_plan(repeats, owed, steps, rows, gen):
    """Sprite indexes [steps, rows] for the steps until the next scoring, each sprite's share of the views in proportion
    to its repeats and its views spread evenly over the stretch. owed [n]: fractions of a view carried between stretches.
    Returns (plan, the new owed). No sprite is twice in a batch when that can be avoided."""
    draws = steps * rows
    want = repeats / repeats.sum() * draws + owed
    views = np.floor(want).clip(min=0).astype(int)
    left = draws - views.sum()   # (below 0 only by rounding: then the largest overdraws give one back)
    order = np.argsort(-(want - views), kind="stable")
    if left > 0:
        views[order[:left]] += 1
    elif left < 0:
        views[[i for i in order[::-1] if views[i]][:-left]] -= 1
    who = np.repeat(np.arange(len(views)), views)
    nth = np.arange(draws) - np.repeat(np.cumsum(views) - views, views)
    first = torch.rand(len(views), generator=gen, dtype=torch.float64).numpy()
    plan = who[np.argsort((nth + first[who]) / views[who], kind="stable")]
    for b in range(0, draws, rows):   # a sprite twice in one batch: swap the second with the next sprite that fits
        for i in range(b + 1, b + rows):
            if plan[i] in plan[b:i]:
                ahead = plan[b + rows:]
                fits = np.flatnonzero(~np.isin(ahead, plan[b:b + rows]))
                if len(fits):
                    j = b + rows + fits[0]
                    plan[i], plan[j] = plan[j], plan[i]
    return torch.from_numpy(plan).view(steps, rows), want - views


class ImageScores:
    """--score-images and --adaptive-repeats: the loss of every training sprite over the run, its flags, repeats and
    views. Files in the run folder: image_scores.jsonl (a line per sprite and scoring), image_flags.jsonl and
    image_flags.md (the last scoring). Nothing here changes the sprites or their captions."""

    def __init__(self, a, out, files, texts, images, bands):
        self.a, self.out, self.files, self.texts = a, out, [str(f) for f in files], texts
        self.detail, self.copies = image_detail(images), exact_copies(images)
        self.lo, self.hi, self.bands = *(repeat_range(a.adaptive_repeats) if a.adaptive_repeats else (1, 1)), bands
        n = len(files)
        self.band, self.owed, self.views = np.zeros(n, int), np.zeros(n), np.zeros(n, int)
        self.base = self.done = None   # the base model's losses [n, levels, draws]; the last step scored
        self.adapted = False
        self.path = out / "image_scores.jsonl"

    def repeats(self):
        """Repeats per sprite: --adaptive-repeats LOW for the lowest band to HIGH for the top one."""
        if not self.adapted:
            return np.ones(len(self.files))
        return self.lo + self.band * (self.hi - self.lo) / (self.bands - 1)

    def resume(self, parent, start):
        """Continue the bands and views of the run a --init-lora file comes from: its image_scores.jsonl, next to the
        file, up to `start`. Without a scoring at that step the counts begin at zero, and the run says so."""
        try:
            rows = [json.loads(x) for x in open(Path(parent).parent / self.path.name, encoding="utf-8")]
        except OSError:
            rows = []
        rows = [r for r in rows if r["step"] <= start]
        at = {r["file"]: r for r in rows if r["step"] == start}
        new = [f for f in self.files if f not in at]
        self.path.unlink(missing_ok=True)   # (read above: --out can be the parent's own folder)
        if len(new) == len(self.files):
            print(f"image scores: none for step {start} next to {Path(parent).name}, so views and repeats start from zero",
                  flush=True)
            return
        for i, f in enumerate(self.files):
            if f in at:
                r = at[f]
                self.band[i], self.owed[i], self.views[i] = r.get("band", 0), r.get("owed", 0), r["views"]
        self.band = self.band.clip(max=self.bands - 1)
        self.adapted = bool(self.a.adaptive_repeats) and any("band" in r for r in at.values())
        self.done = start
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f"image scores: views and repeats continue from step {start}" + (f"; {len(new)} sprites are new" if new else ""),
              flush=True)

    def update(self, step, now, ref, log, start):
        """One scoring: flags, the next bands (from the first scoring after the start), the files and a log line."""
        a = self.a
        m, r, b = (x.mean((1, 2)) for x in (now, ref, self.base))
        trained = not np.array_equal(now, self.base)
        flags = image_flags(m, r, b, self.detail, a.flag_share, trained)
        halves = [image_flags(now[..., d].mean(1), ref[..., d].mean(1), self.base[..., d].mean(1), self.detail,
                              a.flag_share, trained) for d in range(now.shape[2])]
        unsure = {k: ~np.all([h[k] for h in halves], 0) for k in flags}
        rank_by = beyond_detail(m, self.detail) if a.repeat_by == "detail" else np.log(m)
        moved = None
        if a.adaptive_repeats and step > start:
            old, self.band = self.band, next_bands(rank_by, self.bands, self.band, flags["wrong-caption"])
            moved, self.adapted = int((old != self.band).sum()), True
        self.done = step
        reps = self.repeats()
        with open(self.path, "a", encoding="utf-8") as f:
            for i, name in enumerate(self.files):
                row = dict(step=step, file=name, loss=round(float(m[i]), 6), base=round(float(b[i]), 6),
                           reference=round(float(r[i]), 6), views=int(self.views[i]),
                           by_level={f"{t:g}": round(float(x), 6) for t, x in zip(a.score_levels, now[i].mean(1))})
                if self.adapted:
                    row.update(band=int(self.band[i]), repeats=round(float(reps[i]), 3), owed=float(self.owed[i]))
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        edges = np.linspace(rank_by.min(), rank_by.max() + 1e-9, 13)
        hist = dict(by="log loss beyond detail" if a.repeat_by == "detail" else "log loss",
                    edges=[round(float(x), 4) for x in edges], images=np.histogram(rank_by, edges)[0].tolist())
        rec = dict(step=step, image_loss=round(float(m.mean()), 6), histogram=hist,
                   flags={k: int(v.sum()) for k, v in flags.items()})
        if self.adapted:
            rec["repeats"] = {f"{x:g}": int((reps == x).sum()) for x in np.unique(reps)}
            rec["held"] = int(flags["wrong-caption"].sum())
            if moved is not None:
                rec["moved"] = moved
        log.write(json.dumps({"image_scores": rec}) + "\n")
        log.flush()
        print({"image_scores": {k: v for k, v in rec.items() if k != "histogram"}}, flush=True)
        self.report(step, m, r, b, flags, unsure, rank_by, hist, reps)

    def report(self, step, m, r, b, flags, unsure, rank_by, hist, reps):
        order = {"wrong-caption": np.log(m / r), "stuck-image": np.log(m / b), "already-known": np.log(m / b),
                 "odd-one-out": beyond_detail(b, self.detail)}
        flags = {**flags, "exact-duplicate": np.isin(np.arange(len(m)), list(self.copies))}
        rows, md = [], [f"# Training images at step {step}", "", f"{len(m)} images. Flags are suggestions by rank: a clean "
                        "set has some too. Nothing was dropped and no caption changed.", "", f"## Histogram ({hist['by']})",
                        "", "| from | to | images | |" + (" repeats |" if self.adapted else ""),
                        "|---|---|---|---|" + ("---|" if self.adapted else "")]
        for lo, hi, k in zip(hist["edges"], hist["edges"][1:], hist["images"]):
            here = reps[(rank_by >= lo) & (rank_by < hi)]
            md.append(f"| {lo:.2f} | {hi:.2f} | {k} | {'#' * round(40 * k / max(hist['images']))} |"
                      + (f" {here.mean():.1f} |" if self.adapted and len(here) else " |" if self.adapted else ""))
        for name, (means, do) in FLAGS.items():
            if name not in flags or not flags[name].any():
                continue
            hit = np.flatnonzero(flags[name])
            if name in order:
                hit = hit[np.argsort(-order[name][hit], kind="stable")]
            md += ["", f"## {name} ({len(hit)})", "", f"{means[0].upper() + means[1:]}. To do: {do}.", "",
                   "| image | caption | loss at the start | now | reference caption | views | |", "|---|---|---|---|---|---|---|"]
            for i in hit:
                sure = "unsure" if name in unsure and unsure[name][i] else ""
                if name == "exact-duplicate":
                    sure = "same as " + ", ".join(self.files[j] for j in self.copies[i][:3])
                row = dict(step=step, flag=name, file=self.files[i], caption=self.texts[i], base=round(float(b[i]), 6),
                           loss=round(float(m[i]), 6), reference=round(float(r[i]), 6), views=int(self.views[i]))
                rows.append({**row, **({"copies": [self.files[j] for j in self.copies[i]]} if name == "exact-duplicate"
                                       else {"unsure": bool(sure)})})
                cell = self.texts[i].replace("|", "/")
                md.append(f"| {self.files[i]} | {cell} | {b[i]:.4f} | {m[i]:.4f} | {r[i]:.4f} | {self.views[i]} | {sure} |")
        md += ["", "`unsure`: not flagged with every noise draw on its own. Wait for the next scoring, or use more draws."]
        (self.out / "image_flags.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        (self.out / "image_flags.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
                                                    encoding="utf-8")


def to_x0(rgba_u8, device):
    """RGBA uint8 -> the model's 4 channels: RGB in [-1, 1] (0 under transparency), alpha -1 / +1."""
    a = torch.from_numpy(rgba_u8).to(device).float()
    opaque = (a[..., 3:4] > 127).float()
    rgb = (a[..., :3] / 127.5 - 1) * opaque
    return torch.cat([rgb, opaque * 2 - 1], -1).permute(0, 3, 1, 2).contiguous()


def loss_weights(x0):
    """The base model's loss weighting: RGB 0.15 background / 1 sprite / +0.5 on the outline ring; alpha 1 + ring."""
    fg = (x0[:, 3:4] > 0).float()
    p = F.pad(fg, (1, 1, 1, 1))
    edge = (F.max_pool2d(p, 3, 1) + F.max_pool2d(-p, 3, 1)).clamp(0, 1)
    rgb = 0.15 * (1 - fg) + fg + 0.5 * edge
    return torch.cat([rgb.expand(-1, 3, -1, -1), 1 + edge], 1)


def parse_encoders(spec):
    """--text-encoder -> [(name, share)], shares summing to 1. NAME; NAME,NAME (equal shares); NAME=SHARE,...; or
    "mixed" (MIXED). A name is a generate.py alias, a Hugging Face repo id or a local folder."""
    parts = [x.strip() for x in (MIXED if spec.strip() == "mixed" else spec).split(",") if x.strip()]
    names, shares = [], []
    for part in parts:
        name, eq, share = part.rpartition("=") if "=" in part else (part, "", "")
        name = name.strip()
        if name not in G.TEXT_ENCODERS and not Path(name).is_dir() and not re.fullmatch(r"[\w.-]+/[\w.-]+", name):
            raise SystemExit(f"--text-encoder: unknown encoder {name!r}. Choose mixed, {', '.join(G.TEXT_ENCODERS)}, "
                             "a Hugging Face repo id or a local folder")
        names.append(name)
        if eq:
            try:
                shares.append(float(share))
            except ValueError:
                raise SystemExit(f"--text-encoder {part}: the share {share!r} is not a number")
    if not names:
        raise SystemExit("--text-encoder: no encoder given")
    if len(set(names)) < len(names):
        raise SystemExit(f"--text-encoder {spec}: an encoder is listed twice")
    if not shares:
        return [(n, 1 / len(names)) for n in names]
    if len(shares) < len(names):
        raise SystemExit(f"--text-encoder {spec}: give every encoder a share (NAME=SHARE), or none for equal shares")
    if not all(0 < x <= 1 for x in shares) or abs(sum(shares) - 1) > 0.011:
        raise SystemExit(f"--text-encoder {spec}: shares must be above 0 and add up to 1 (they add up to "
                         f"{sum(shares):g})")
    return [(n, x / sum(shares)) for n, x in zip(names, shares)]


def format_encoders(encoders):
    """[(name, share)] as --text-encoder takes it and the LoRA's text_encoders metadata records it (a local folder by
    its last name only, never a path)."""
    short = [Path(n).name if n not in G.TEXT_ENCODERS and Path(n).is_dir() else n for n, _ in encoders]
    return short[0] if len(short) == 1 else ",".join(f"{n}={x:.4g}" for n, (_, x) in zip(short, encoders))


def recorded_encoders(path):
    """The text_encoders a LoRA file records; "t5gemma" for a file without it (every LoRA trained before the option)."""
    try:
        header, _ = SM.read_header(Path(path))
    except Exception:  # noqa: BLE001 - a missing or odd file fails later, with its own message
        return "t5gemma"
    return (header.get("__metadata__") or {}).get("text_encoders") or "t5gemma"


def choose_encoders(a):
    """The encoders a command uses. train: --text-encoder; else, with --init-lora, the parent's; else t5gemma when
    --text-encoder-dtype is given (it sets that encoder's precision); else mixed. scan, sheet, leak and reduce run one
    encoder: --text-encoder, else the first one the (first) LoRA was trained on."""
    spec, dtype = getattr(a, "text_encoder", None), getattr(a, "text_encoder_dtype", None)
    given = bool(spec)
    if getattr(a, "cmd", "train") == "train":
        if not spec and getattr(a, "init_lora", ""):
            spec = recorded_encoders(a.init_lora)
            print(f"text encoder: {spec}, as {Path(a.init_lora).name} was trained (--text-encoder to change it)",
                  flush=True)
        elif not spec:
            spec = "t5gemma" if dtype else "mixed"
        encoders = parse_encoders(spec)
    elif spec:
        encoders = parse_encoders(spec)
        if len(encoders) > 1:
            raise SystemExit(f"{a.cmd} runs one text encoder: give --text-encoder one name, and run it again for another")
    else:
        lora = getattr(a, "lora", None) or []
        lora = lora if isinstance(lora, (list, tuple)) else [lora]
        encoders = parse_encoders(recorded_encoders(lora[0]) if lora else "t5gemma")[:1]
        encoders = [(encoders[0][0], 1.0)]
        if dtype and encoders[0][0] in G.FP8_ENCODERS and dtype != "fp8":   # an explicit precision: the full encoder
            encoders = [("t5gemma", 1.0)]
    if dtype and len(encoders) > 1 and "t5gemma" not in [n for n, _ in encoders]:
        raise SystemExit(f"--text-encoder-dtype sets the precision of t5gemma, which is not in "
                         f"{format_encoders(encoders)}: leave it out" + ("" if given else ", or give --text-encoder"))
    return encoders


def draw_encoders(encoders, n, gen, group=1):
    """The encoder of each of n training rows, drawn at random with the encoders' shares: [n] indexes into encoders.
    group > 1: runs of `group` rows share one draw (a whole tile set)."""
    edges = torch.tensor([x for _, x in encoders], dtype=torch.float64).cumsum(0)[:-1]
    return torch.bucketize(torch.rand(n // group, generator=gen, dtype=torch.float64), edges, right=True
                           ).repeat_interleave(group)


FORM_SLOTS, FORM_STRIDE = 20, 3   # a sprite's place in the caption mix, and how far it moves on each pass


def parse_mix(spec):
    """--caption-mix NAME=SHARE,...: [(name, share)]; shares in steps of 1/20 that add up to 1."""
    out = []
    for part in filter(None, (x.strip() for x in spec.split(","))):
        name, eq, share = part.partition("=")
        try:
            share = float(share)
        except ValueError:
            raise SystemExit(f"--caption-mix {part}: write NAME=SHARE, e.g. caption=0.75,short=0.25")
        if not name.strip() or not share > 0:
            raise SystemExit(f"--caption-mix {part}: every wording needs a name and a share above 0")
        if abs(share * FORM_SLOTS - round(share * FORM_SLOTS)) > 1e-6:
            raise SystemExit(f"--caption-mix {part}: shares go in steps of {1 / FORM_SLOTS:g}")
        out.append((name.strip(), share))
    if len({n for n, _ in out}) != len(out):
        raise SystemExit("--caption-mix: a wording is listed twice")
    if abs(sum(x for _, x in out) - 1) > 1e-6:
        raise SystemExit("--caption-mix: the shares must add up to 1")
    return out


def read_forms(path, files, names):
    """--caption-forms: {name: [text per file]} for every wording in `names`."""
    rows = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            rows[row["file"]] = row
    bad = [f for f in files if not all(str(rows.get(f, {}).get(n) or "").strip() for n in names)]
    if bad:
        raise SystemExit(f"--caption-forms {path}: {len(bad)} training sprites lack {' or '.join(names)}, e.g. {bad[0]}")
    return {n: [str(rows[f][n]).strip() for f in files] for n in names}


def form_of_slot(shares):
    """The wording (index into `shares`) of each of the FORM_SLOTS slots."""
    return torch.repeat_interleave(torch.arange(len(shares)), torch.tensor([round(x * FORM_SLOTS) for x in shares]))


def epoch_plan(n, steps, rows, gen, shares=(1.0,)):
    """--epoch-shuffle: (sprite, wording) indexes, [steps, rows] each. The set is gone through in shuffled passes, so
    no sprite is seen k + 1 times before all are seen k times. Each sprite starts at its own slot of the caption mix
    and moves on every pass, so it gets every wording in turn and any stretch of the run keeps close to the shares."""
    phase = torch.randperm(n, generator=gen) % FORM_SLOTS
    draws = steps * rows
    idx = torch.cat([torch.randperm(n, generator=gen) for _ in range(-(-draws // n))])[:draws]
    slot = (phase[idx] + torch.arange(draws) // n * FORM_STRIDE) % FORM_SLOTS
    return idx.view(steps, rows), form_of_slot(shares)[slot].view(steps, rows)


EXTEND_EVALS = 3


def still_learning(evals):
    """--extend-to: is the validation loss still falling? The mean of the last 3 evaluations is below the mean of the
    3 before them, and one of the last 3 is the lowest of the run."""
    v = [float(r["val"]) for r in evals]
    k = EXTEND_EVALS
    before, last = sum(v[-2 * k:-k]) / k, sum(v[-k:]) / k
    return dict(extend=last < before and min(v[-k:]) < min(v[:-k]), mean_before=round(before, 6),
                mean_last=round(last, 6), best_before=min(v[:-k]), best_last=min(v[-k:]))


def check_run_options(a, start=0):
    """--caption-mix, --epoch-shuffle and --extend-to: settings that do not fit together stop before any loading."""
    if bool(a.caption_mix) != bool(a.caption_forms):
        raise SystemExit("--caption-mix and --caption-forms go together")
    if (a.caption_mix or a.epoch_shuffle) and (a.neg_dir or a.set_batch or is_pair_folder(a.data)):
        raise SystemExit("--caption-mix and --epoch-shuffle do not combine with sliders, --set-batch or paired data")
    if a.adaptive_repeats:
        repeat_range(a.adaptive_repeats)
        a.score_images = a.epoch_shuffle = True   # (the views are planned, as shuffled passes are)
        if a.repeat_bands < 2:
            raise SystemExit("--repeat-bands: at least 2")
    if a.score_images:
        if a.neg_dir or a.set_batch or is_pair_folder(a.data):
            raise SystemExit("--score-images and --adaptive-repeats do not combine with sliders, --set-batch or paired data")
        a.score_every = a.score_every or a.eval_every
        if a.adaptive_repeats and not a.score_every:
            raise SystemExit("--adaptive-repeats needs --score-every (or --eval-every)")
        if not all(0 < t < 1 for t in a.score_levels) or a.score_draws < 1 or not 0 < a.flag_share < 0.5:
            raise SystemExit("--score-levels lie between 0 and 1, --score-draws is at least 1 and --flag-share is below 0.5")
    if a.extend_to:
        if a.extend_to <= a.steps:
            raise SystemExit(f"--extend-to {a.extend_to} must be above --steps {a.steps}")
        if schedule_name(a) != "constant":
            raise SystemExit("--extend-to needs the constant lr schedule: the others finish their decay at --steps")
        e = a.eval_every
        if not e or a.steps % e or a.steps // e - start // e < 2 * EXTEND_EVALS:
            raise SystemExit(f"--extend-to needs --eval-every with at least {2 * EXTEND_EVALS} evaluations, the last "
                             "one at --steps")


class Texts:
    """Every caption encoded once with each frozen text encoder (`encoders`: names; default: the first of ENCODERS).
    The encoders load one at a time and each is freed before the next, so the peak is the largest one's, and none is in
    memory while the model trains or samples. The encoded captions stay on the CPU (fp16, about 0.3 MB per caption and
    encoder) and move to `device` a batch at a time. --text-device and --text-encoder-dtype (TEXT_DEVICE, TEXT_DTYPE)
    choose where and how the encoders run for that one pass."""

    def __init__(self, captions, device, encoders=None, *, bench=None):
        self.strings = [""] + sorted(set(captions) - {""})
        self.where = {s: i for i, s in enumerate(self.strings)}
        self.device = device
        self.long = {}   # captions an encoder cut at 64 tokens -> their full length
        names = list(encoders or [ENCODERS[0][0]])
        if len(names) > 1:
            self.check(names)
        self.sets = [bench.conditioning(self.strings)] if bench else [self.cached(n, TEXT_DTYPE if len(names) == 1 or n == "t5gemma" else None) for n in names]

    @staticmethod
    def check(names):
        """Before the first encoder runs: every encoder's config can be read (downloaded, or in the cache)."""
        for name in names:
            repo, revision = G.TEXT_ENCODERS.get(name, (name, None))
            try:
                G._is_prism(repo, revision)
            except Exception as e:  # noqa: BLE001
                raise SystemExit(encoder_error(name, e))

    def cached(self, name, dtype):
        """encode(), through the --text-cache folder when one is set. A file is named by a hash of the encoder and its
        revision, the dtype, the device type and every caption, so a change in any of them encodes again. An encoder
        given as a local folder is not cached (its files can change)."""
        if not TEXT_CACHE or Path(name).exists():
            return self.encode(name, dtype)
        device = torch.device(TEXT_DEVICE) if TEXT_DEVICE else torch.device(self.device)
        key = json.dumps([1, name, G.TEXT_ENCODERS.get(name, (name, None)), dtype, device.type, self.strings])
        path = Path(TEXT_CACHE) / f"text-{hashlib.sha256(key.encode()).hexdigest()[:32]}.pt"
        if path.exists():
            print(f"text encoder {name}: {len(self.strings)} captions read from {path.name}", flush=True)
            out = tuple(torch.load(path, map_location="cpu", weights_only=True, mmap=True))
            full = int(out[1].all(1).sum())
            if full:   # (the cache does not keep the lengths before the cut)
                print(f"WARNING: {name}: {full} of {len(self.strings)} captions fill all {out[1].shape[1]} tokens; any "
                      "that are longer lose their end (with or without optimizations)", flush=True)
            return out
        out = self.encode(name, dtype)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{_os.getpid()}.part")
        torch.save(list(out), part)
        part.replace(path)
        return out

    def encode(self, name, dtype):
        """(tokens, masks, pools) of self.strings from one encoder, on the CPU; the encoder is freed at the end."""
        device = torch.device(TEXT_DEVICE) if TEXT_DEVICE else self.device
        try:
            enc = G.TextEncoder(name, device, dtype)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(encoder_error(name, e))
        toks, masks, pools = [], [], []
        with torch.inference_mode():
            for i in range(0, len(self.strings), 64):
                batch = enc.tokenizer(self.strings[i:i + 64], padding="max_length", max_length=64, truncation=True,
                                      return_tensors="pt").to(device)
                mask = batch.attention_mask.bool()
                if enc.prism:   # (Prism gives its own pooled vector)
                    hidden = enc.encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
                    pools.append(hidden.pool.float().cpu())
                    hidden = hidden.tokens.float()
                else:
                    hidden = enc.encoder(**batch).last_hidden_state.float()
                toks.append(torch.where(mask[..., None], hidden, 0.0).half().cpu())
                masks.append(mask.cpu())
        tok, mask = torch.cat(toks), torch.cat(masks)
        # (pooled a chunk at a time: fp32 copies of all the tokens at once would need twice their memory again)
        pool = torch.cat(pools or [x.float().sum(1) / m.sum(1).clamp(min=1)[:, None] for x, m in zip(toks, masks)])
        full = [s for s, m in zip(self.strings, mask) if m.all()]   # captions the encoder may have cut at 64 tokens
        lengths = [len(x) for x in enc.tokenizer(full, truncation=False).input_ids] if full else []
        long = {s: n for s, n in zip(full, lengths) if n > 64}
        if long:
            self.long.update(long)
            worst = max(long, key=long.get)
            print(f"WARNING: {name}: {len(long)} of {len(self.strings)} captions are longer than 64 tokens and lose "
                  f"their end (with or without optimizations). Longest, {long[worst]} tokens: {worst!r}", flush=True)
        del enc, batch, hidden
        gc.collect()
        if device.type == "cuda":
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            print(f"text encoder {Path(name).name}: {len(self.strings)} captions encoded and the encoder unloaded (peak "
                  f"GPU memory {peak:.1f} GB)", flush=True)
        return tok, mask, pool

    def only(self, k):
        """The same captions as encoder k gives them (evaluation on another encoder than the first)."""
        one = copy.copy(self)
        one.sets = [self.sets[k]]
        return one

    def trimmed(self, width):
        """The same captions, every encoder's tokens and mask cut to `width` positions (views: no second copy)."""
        cut = copy.copy(self)
        cut.sets = [(tok[:, :width], mask[:, :width], pool) for tok, mask, pool in self.sets]
        return cut

    def ids(self, strings):
        return torch.tensor([self.where[s] for s in strings])

    def get(self, ids, enc=None):
        """(tokens, mask, pool) of a batch on the device, from the first encoder; enc ([B] indexes): row i's tokens,
        mask and pool all come from encoder enc[i]."""
        rows = [x[ids] for x in self.sets[0]]
        for k in range(1, len(self.sets) if enc is not None else 0):
            m = enc == k
            for x, y in zip(rows, self.sets[k]):
                x[m] = y[ids[m]]
        tok, mask, pool = (to_device(x, self.device) for x in rows)
        return tok.float(), mask, pool.float()


def encoder_error(name, e):
    """The message for a text encoder that does not load."""
    why = str(e).strip().splitlines()[0] if str(e).strip() else ""
    hint = ("; T5Gemma-2b is gated: accept its terms on https://huggingface.co/google/t5gemma-2b-2b-ul2 and log in, or "
            "use --text-encoder t5gemma-fp8 (ungated)" if name in ("t5gemma", G.TEXT_ENCODER) else
            "; --text-encoder picks other encoders, e.g. t5gemma-fp8 alone")
    return f"--text-encoder: could not load {name} ({type(e).__name__}: {why}){hint}"


def trim_width(*masks):
    """Positions to keep so that only trailing columns masked in every caption of every mask go (one mask per text
    encoder: a batch mixes them). Position zero stays for empty prompts."""
    active = torch.stack([m.any(dim=0) for m in masks]).any(dim=0).nonzero().flatten()
    end = int(active[-1]) + 1 if active.numel() else 1
    # Limit shape variation and preserve alignment for the attention kernels.
    return ((end + 3) // 4) * 4


def trim_prompt(tokens, mask):
    """Remove only the trailing columns masked in every caption."""
    width = trim_width(mask)
    return tokens[:, :width].contiguous(), mask[:, :width].contiguous()


def sc_bucket_sizes(batch):
    """At most two inference graphs, including for odd batch sizes."""
    return tuple(sorted({size for size in ((batch + 1) // 2, 3 * batch // 4) if 2 <= size < batch}))


def sc_indices(masks):
    """Resolve row counts together, avoiding a data-dependent GPU wait on each step."""
    active = torch.stack(masks)
    counts = active.sum(dim=1).tolist()
    return active.nonzero(as_tuple=True)[1].split(counts)


def sc_draws(x0, flow_shift, count, generator=None):
    """Preserve the ordinary trainer's per-step draw order and tensor layouts."""
    draws = []
    for _ in range(count):
        t = shift_t(torch.sigmoid(torch.randn(len(x0), device=x0.device, generator=generator)), flow_shift).clamp(1e-4, 1 - 1e-4)
        eps = (torch.randn_like(x0) if generator is None else
               torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator))
        use = torch.rand(len(x0), device=x0.device, generator=generator) < 0.5
        draws.append((t, eps, use))
    rows = sc_indices([d[2] for d in draws])
    return ((*d, r) for d, r in zip(draws, rows))


def to_device(z, device):
    """A CPU tensor on `device`. On CUDA the copy is pinned and non-blocking (as in train_model.py): the same values,
    without waiting for the kernels the GPU still has queued, so the next batch is prepared while the last step runs."""
    if device.type == "cuda" and z.device.type == "cpu":
        return z.pin_memory().to(device, non_blocking=True)
    return z.to(device)


def template(text):
    return G.CONFIG["text_encoder"]["prompt_template"].replace("<caption>", text)


def with_trigger(trigger, text):
    return ", ".join(s for s in (trigger, text) if s)


@torch.inference_mode()
def sample_batch(model, text, ids, seeds, device, cfg=4.0):
    """generate.sample for a batch: the teacher's Heun steps, CFG on t <= 0.75, self-conditioning; one noise seed
    per sprite (the same noise generate.py draws for that seed on this device)."""
    steps, sampler = G.teacher_sampling(G.CONFIG)
    cond = text.get(ids)
    uncond = text.get(torch.zeros_like(ids))
    x = torch.cat([torch.randn((1, 4, 32, 32), generator=torch.Generator(device=device).manual_seed(s), device=device)
                   for s in seeds])
    state = {"sc": torch.zeros_like(x)}
    autocast = dict(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and PRECISION == "bf16")

    def velocity(x, t):
        tt = torch.full((len(x),), t, device=device)
        with torch.autocast(**autocast):
            if t > 0.75 + 1e-5:
                v = model(x, tt, cond[2], cond[0], cond[1], sc=state["sc"]).float()
            else:
                both = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([cond[2], uncond[2]]),
                             torch.cat([cond[0], uncond[0]]), torch.cat([cond[1], uncond[1]]),
                             sc=torch.cat([state["sc"], state["sc"]])).float()
                c, u = both.chunk(2)
                v = u + cfg * (c - u)
        state["sc"] = (x - t * v).clamp(-1, 1)
        return v

    ts = torch.linspace(1, 0, steps + 1).tolist()
    for i, (t0, t1) in enumerate(zip(ts, ts[1:])):
        v = velocity(x, t0)
        if sampler == "heun" and i < steps - 1:
            v = 0.5 * (v + velocity(x + (t1 - t0) * v, t1))
        x = x + (t1 - t0) * v
    return x


def to_images(x):
    return [G.to_image(x[i:i + 1]) for i in range(len(x))]


def draw_prior(prompts, out, device, seed=0, batch=50):
    """The teacher's own sprites for the prior prompts (one each), cached in out/prior/."""
    out.mkdir(parents=True, exist_ok=True)
    todo = [(i, p) for i, p in enumerate(prompts) if not (out / f"{i:05d}.png").exists()]
    if todo:
        print(f"drawing {len(todo)} prior sprites with the teacher (cached in {out})", flush=True)
        text = Texts([template(p) for _, p in todo], device)
        model = load_teacher(device)
        for k in range(0, len(todo), batch):
            part = todo[k:k + batch]
            ids = text.ids([template(p) for _, p in part])
            x = sample_batch(model, text, ids, [seed + i for i, _ in part], device)
            for (i, p), im in zip(part, to_images(x)):
                im.save(out / f"{i:05d}.png")
                (out / f"{i:05d}.txt").write_text(p)
            print(f"  {min(k + batch, len(todo))}/{len(todo)}", flush=True)
        del model, text
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return read_folder(out)


def load_teacher(device, lora=None, strength=1.0):
    from safetensors.torch import load_file
    from model import SolsticeGenerator
    model = SolsticeGenerator(**G.CONFIG["constructor"])
    model.load_state_dict(load_file(TEACHER), strict=True)
    if lora:
        G.merge_lora(model, lora, strength)   # merged on the CPU, before the move
    return model.to(device).eval().requires_grad_(False)


def teacher_with_adapters(device, lora):
    """The teacher with the LoRA as unmerged adapters (exactly as in training; merging into bf16 weights rounds
    small deltas away). Returns (model, set_strength); strength = the adapters' scale factor."""
    from safetensors import safe_open
    model = load_teacher(device)
    with safe_open(str(lora), framework="pt", device="cpu") as f:
        m = f.metadata() or {}
        ad = add_adapters(model, int(m.get("rank", 16)), float(m.get("alpha", 16)), m.get("blocks", "all"),
                          m.get("layers", "attn+mlp"))
        for n, mod in ad.items():
            A, B = f.get_tensor(f"{n}.A"), f.get_tensor(f"{n}.B")
            k = A.shape[0]   # per-layer files (reduce --per-layer) store fewer rows here: the rest stay zero
            mod.A.data.zero_(); mod.B.data.zero_()
            mod.A.data[:k].copy_(A); mod.B.data[:, :k].copy_(B)
    model.to(device)
    unit = float(m.get("alpha", 16)) / float(m.get("rank", 16))

    def set_strength(s):
        for mod in ad.values():
            mod.scale = s * unit
    return model, set_strength


def teacher_name(meta):
    """The teacher's name for LoRA metadata, from a checkpoint's own metadata: its release ("d62-1211 teacher"),
    else its run and step ("d2-1211 step 300000 teacher"), else its checkpoint label. Never a path."""
    ck, run, step = (str(meta.get(k) or "").strip() for k in ("checkpoint", "run", "step"))
    if re.fullmatch(r"[a-z]\d{2}-\d{4}", ck):
        return f"{ck} teacher"
    if run and not re.search(r"[/\\]", run):
        return f"{run} step {step} teacher" if step else f"{run} teacher"
    if ck and not re.search(r"[/\\]", ck):
        return f"{ck} teacher"
    return "custom teacher"


def use_teacher(a):
    """Point TEACHER, G.CONFIG, BASE and BASE_HASH at --model RELEASE (default d62-1224) or --checkpoint FILE."""
    global TEACHER, BASE, BASE_HASH, TEXT_DEVICE, TEXT_DTYPE, TEXT_CACHE, ENCODERS, PRECISION, SAVE_DTYPE, NUMBERED_DTYPE
    SAVE_DTYPE = getattr(a, "save_dtype", "fp32")
    NUMBERED_DTYPE = getattr(a, "numbered_save_dtype", "fp32")
    PRECISION = getattr(a, "precision", "bf16")
    TEXT_DEVICE = None if getattr(a, "text_device", "auto") == "auto" else a.text_device
    TEXT_DTYPE = getattr(a, "text_encoder_dtype", None)
    TEXT_CACHE = getattr(a, "text_cache", "") or None
    ENCODERS = choose_encoders(a)
    if a.checkpoint:
        if a.model:
            raise SystemExit("give --model or --checkpoint, not both")
        TEACHER = solstice_hub.checkpoint(a.checkpoint).absolute()
        if not TEACHER.exists():
            raise SystemExit(f"--checkpoint {a.checkpoint}: no such file")
        header, _ = SM.read_header(TEACHER)
        meta = header.get("__metadata__") or {}
        if meta.get("model_kind", "teacher") != "teacher":
            print(f"note: --checkpoint is a {meta['model_kind']}, not a teacher; LoRAs are trained on teachers",
                  flush=True)
        config = a.config or meta.get("config")
        if not config:
            raise SystemExit(f"{a.checkpoint} names no config in its metadata: give --config (e.g. configs/d62-1224.json)")
        G.CONFIG = load_config(config)
        # the teacher's tensor-data hash identifies an unreleased teacher (older files may not carry it)
        BASE, BASE_HASH = teacher_name(meta), meta.get("sshs_model_hash") or SM.data_hash(TEACHER)
        print(f"teacher: {TEACHER.name} ({BASE}), config {Path(config).name}", flush=True)
        return
    model = a.model or lora_release(a) or DEFAULT_MODEL
    weights, config = MODELS[model]
    TEACHER = release_weights(model, weights)
    # constructor, template and sampling of the chosen teacher
    G.CONFIG = load_config(a.config) if a.config else G.load_config(config)
    BASE = f"{model} teacher"


def lora_release(a):
    """scan / sheet / leak / reduce without --model: the release named in the (first) LoRA's metadata ("d62-1211
    teacher" -> d62-1211), when it is one of MODELS; None otherwise (train, or a LoRA of a custom teacher)."""
    lora = getattr(a, "lora", None)
    if getattr(a, "cmd", "train") == "train" or not lora:
        return None
    first = lora[0] if isinstance(lora, (list, tuple)) else lora
    try:
        header, _ = SM.read_header(Path(first))
    except Exception:  # noqa: BLE001 - a missing or odd file fails later, with its own message
        return None
    meta = header.get("__metadata__") or {}
    release = str(meta.get("base") or meta.get("ss_sd_model_name") or "").split(" ")[0]
    if release in MODELS:
        if release != DEFAULT_MODEL:
            print(f"teacher: {release}, from {Path(first).name}'s metadata (give --model to override)", flush=True)
        return release
    return None


def release_weights(model, weights):
    """A release's teacher: pytorch/<release>/teacher.safetensors next to this script, else downloaded from the
    model repository into the Hugging Face cache."""
    local = ROOT / weights
    if local.is_file():
        return local
    try:
        print(f"fetching the {model} teacher from {HF_REPO} (downloaded once)", flush=True)
        return solstice_hub.checkpoint(weights)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"--model {model}: {local} is not there and the download failed ({e}). Fetch {weights} "
                         f"from {HF_REPO}, or give --checkpoint FILE")


def load_config(config):
    """A model config, as given (relative to the working folder) or next to this script."""
    path = Path(config) if Path(config).is_file() else ROOT / config
    if not path.is_file():
        raise SystemExit(f"config {config} not found (as given or next to this script): give --config")
    return G.load_config(path.resolve())


# --- train ------------------------------------------------------------------------------------------
@torch.no_grad()
def precast_frozen(model):
    """Prepare a dedicated BF16-autocast teacher in place, after loading and computing FP32 stats.
    Standard Linear and Conv2d only. Skip PhaseConv, normalization, embeddings and all adapters.
    """
    count = 0
    for layer in model.modules():
        if type(layer) not in (nn.Linear, nn.Conv2d):
            continue
        tensors = tuple(layer.parameters(recurse=False))
        if any(p.requires_grad or p.dtype != torch.float32 for p in tensors):
            continue
        layer.to(dtype=torch.bfloat16)
        count += sum(p.numel() for p in tensors)
    return count


@torch.no_grad()
def _compact_sc(model, inputs, prompt, use_sc, sign, use_ref, autocast, buckets=(), rows=None):
    """Run the deterministic, no-grad estimate on just the rows that consume it."""
    xt, t, pool, tok, mask = inputs
    active = use_sc if use_ref is None else use_sc & ~use_ref
    # The prefetched path has already resolved the indices for this window.
    if rows is None:
        rows = active.nonzero(as_tuple=True)[0]
    sc = torch.zeros_like(xt)
    if not rows.numel():
        return sc
    if buckets:
        # Reuse two smaller graphs even on rare large draws. Consume each prediction
        # before replaying its graph, since replay can overwrite the output storage.
        parts = rows.split(buckets[0]) if len(rows) > buckets[-1] else (rows,)
        for selected in parts:
            size = next(n for n in buckets if n >= len(selected))
            padded = selected
            if size > len(selected):
                padded = torch.cat((selected, selected[:1].expand(size - len(selected))))
            subset = tuple(v.index_select(0, padded) for v in inputs)
            x, times = subset[:2]
            with torch.autocast(**autocast):
                v0 = model(*subset, sc=torch.zeros_like(x))
            est = (x - times[:, None, None, None] * v0.float()).clamp(-1, 1)
            sc.index_copy_(0, selected, est[:len(selected)])
        return sc
    full = rows.numel() == len(xt)
    # Avoid switching a batched BF16 projection to a single-vector kernel.
    # Duplicate only the selected example and discard the padding on scatter.
    selected = rows
    if not full and rows.numel() == 1 and autocast.get("enabled", True) and autocast.get("dtype") == torch.bfloat16:
        rows = rows.repeat(2)

    def take(x):
        return x if full or x is None else x.index_select(0, rows)

    x, times = take(xt), take(t)
    if prompt is not None and not full:
        ctx, kv = prompt
        # K/V are transposed views of [batch, tokens, heads, width].
        prompt = (tuple(take(c) for c in ctx),
                  {b: tuple(take(y.transpose(1, 2)).transpose(1, 2) for y in pair_kv)
                   for b, pair_kv in kv.items()})
    try:
        if sign is not None and not full:
            set_sign(model, take(sign))
        with torch.autocast(**autocast):
            # Projected prompts replace the raw tokens, which can be large.
            v0 = model(x, times, take(pool), take(tok) if prompt is None else None,
                       take(mask), sc=torch.zeros_like(x), lora_prompt=prompt)
    finally:
        if sign is not None and not full:
            set_sign(model, sign)
    est = (x - times[:, None, None, None] * v0.float()).clamp(-1, 1)
    return est if full else sc.index_copy_(0, selected, est[:selected.numel()])


def lora_prediction(model, xt, t, pool, tok, mask, autocast, *, fast_prompt=False,
                    sparse_sc=False, sign=None, use_ref=None, ref_x0=None, use_sc=None, sc_buckets=(), sc_rows=None):
    """Both training forwards. 'sign' mirrors the already installed slider signs.
    Explicit use_sc is for reproducible tests. The released teacher has no stochastic layers.
    """
    def draw():
        if sign is None:
            return torch.rand(len(xt), device=xt.device) < 0.5
        return pair(torch.rand(len(xt) // 2, device=xt.device) < 0.5)

    inputs = xt, t, pool, tok, mask
    kwargs = {}
    if fast_prompt:
        # Build WITH gradients in a separate autocast context. Never store on the module.
        with torch.autocast(**autocast):
            kwargs["lora_prompt"] = model.prepare_lora_prompt(tok)
    if sparse_sc:
        sc = _compact_sc(model, inputs, kwargs.get("lora_prompt"), draw() if use_sc is None else use_sc,
                         sign, use_ref, autocast, sc_buckets, sc_rows)
    else:
        with torch.no_grad(), torch.autocast(**autocast):
            v0 = model(*inputs, sc=torch.zeros_like(xt), **kwargs)
        est = (xt - t[:, None, None, None] * v0.float()).clamp(-1, 1)
        use_sc = draw() if use_sc is None else use_sc
        sc = torch.where(use_sc[:, None, None, None], est, torch.zeros_like(est))
    if use_ref is not None:
        sc = torch.where(use_ref[:, None, None, None], ref_x0, sc)
    with torch.autocast(**autocast):
        return model(*inputs, sc=sc, **kwargs)


TRITON_FUSIONS = ("qk", "norm", "gate")


def add_optimization_args(t):
    t.add_argument("--check-optimizations", action=argparse.BooleanOptionalAction, default=True,
                   help="before training, compare the enabled optimizations with plain training on one batch of this "
                        "data (its longest captions) and stop if they disagree")
    t.add_argument("--prefetch-sc", action=argparse.BooleanOptionalAction, help="batch the sparse row selection for ordinary training")
    t.add_argument("--share-kv", action=argparse.BooleanOptionalAction, help="project caption K/V once per tied block and forward (works with --compile)")
    t.add_argument("--ab-tiles", action=argparse.BooleanOptionalAction, help="Blackwell rank-16 BF16 tile sizes for --fuse-ab")
    t.add_argument("--ab-split", action=argparse.BooleanOptionalAction, help="split wide --ab-tiles projections by output column to fill the GPU")
    t.add_argument("--ab-shadow", action=argparse.BooleanOptionalAction, help="read A/B from one BF16 copy refreshed after each optimizer step (needs --ab-tiles)")
    t.add_argument("--trim-prompt", action=argparse.BooleanOptionalAction, help="skip globally masked trailing text positions during training")
    t.add_argument("--fuse-ab", action=argparse.BooleanOptionalAction, help="fuse LoRA A/B projections and gradients with Triton")
    t.add_argument("--triton-train", choices=("off", "qk", "norm", "gate", "all"), default="off",
                   help="experimental fused forward and backward kernels for CUDA")
    t.add_argument("--train-graph", action=argparse.BooleanOptionalAction, help="capture dense ordinary forward/loss/backward on CUDA")
    t.add_argument("--fast-bf16", action=argparse.BooleanOptionalAction, help="precast frozen linear and convolution parameters once for CUDA BF16")
    t.add_argument("--fast-prompt", action=argparse.BooleanOptionalAction, help="share prompt projections within one eager step")
    t.add_argument("--sparse-sc", action=argparse.BooleanOptionalAction, help="compact self-conditioning rows (fixed buckets with reduce-overhead)")
    for name in TRITON_FUSIONS:
        t.add_argument(f"--triton-{name}", action=argparse.BooleanOptionalAction, default=None,
                       help=f"override the {name} fusion in --triton-train")


def triton_fusions(a):
    preset = getattr(a, "triton_train", "off")
    enabled = []
    for name in TRITON_FUSIONS:
        override = getattr(a, f"triton_{name}", None)
        if override is True or (override is None and preset in ("all", name)):
            enabled.append(name)
    return tuple(enabled)


def train(a):
    bench = getattr(a, "bench", None)
    fuse_ab = getattr(a, "fuse_ab", False)
    triton_mode = triton_fusions(a)
    train_graph = getattr(a, "train_graph", False)
    if train_graph and a.compile != "off":
        raise SystemExit("--train-graph requires --compile off")
    if (triton_mode or fuse_ab) and a.compile == "default":
        raise SystemExit("Triton fusions require --compile off or --compile reduce-overhead")
    if train_graph and (a.sparse_sc or a.neg_dir or a.set_batch):
        raise SystemExit("--train-graph requires dense ordinary batches without sliders or tile sets")
    fast_bf16 = getattr(a, "fast_bf16", False)
    fast_prompt = getattr(a, "fast_prompt", False)
    sparse_sc = getattr(a, "sparse_sc", False)
    if fast_prompt and a.compile != "off":
        raise SystemExit("--fast-prompt requires --compile off")
    if fast_prompt and a.share_kv:
        raise SystemExit("--fast-prompt already shares caption K/V: drop --share-kv (it is for --compile)")
    if sparse_sc and a.compile == "default":
        raise SystemExit("--sparse-sc requires --compile off or --compile reduce-overhead")
    if a.prefetch_sc and (not sparse_sc or a.set_batch):
        raise SystemExit("--prefetch-sc requires --sparse-sc and ordinary batches")
    if a.ab_tiles and (not fuse_ab or a.rank != 16 or PRECISION != "bf16"):
        raise SystemExit("--ab-tiles requires --fuse-ab, --rank 16 and --precision bf16")
    if (a.ab_split or a.ab_shadow) and not a.ab_tiles:
        raise SystemExit("--ab-split and --ab-shadow require --ab-tiles")
    blocks = a.compile == "blocks"
    if blocks and (not sparse_sc or a.neg_dir or a.set_batch):
        raise SystemExit("--compile blocks requires --sparse-sc and ordinary batches without sliders or tile sets")
    buckets = sc_bucket_sizes(a.batch) if sparse_sc and (blocks or a.compile == "reduce-overhead") else ()
    if sparse_sc and (blocks or a.compile == "reduce-overhead") and not buckets:
        raise SystemExit("compiled --sparse-sc requires --batch 3 or larger")
    enabled = [flag for flag in ("fast_bf16", "fast_prompt", "sparse_sc", "train_graph", "fuse_ab",
                                  "ab_tiles", "ab_split", "ab_shadow", "trim_prompt", "prefetch_sc", "share_kv")
               if getattr(a, flag, False)]
    enabled.extend(f"triton_{name}" for name in triton_mode)
    optimizations = ",".join(enabled) or "off"
    print(f"training: compile={a.compile} optimizations={optimizations}", flush=True)
    schedule_name(a)   # --cosine with a different --schedule fails before any loading
    device = G.resolve_device(a.device)
    if (triton_mode or train_graph or fuse_ab or blocks) and device.type != "cuda":
        raise SystemExit("--triton-train, --fuse-ab, --train-graph and --compile blocks require CUDA")
    if triton_mode:
        from lora_triton import install
    if fast_bf16 and (device.type != "cuda" or PRECISION != "bf16"):
        raise SystemExit("--fast-bf16 requires CUDA and --precision bf16")
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    open_data(a)
    check_run_options(a)
    pairs = is_pair_folder(a.data)   # doodle -> sprite pairs: image-to-image rows (pair_inputs)
    if a.prefetch_sc and (a.neg_dir or pairs):
        raise SystemExit("--prefetch-sc requires ordinary batches without sliders or paired data")
    if blocks and (a.neg_dir or pairs):
        raise SystemExit("--compile blocks does not support paired data or sliders")
    if buckets and a.neg_dir:
        raise SystemExit("compiled --sparse-sc does not support sliders")
    if fuse_ab and (a.neg_dir or a.init_compensate or a.rank not in (8,16,32)):
        raise SystemExit("--fuse-ab requires rank 8/16/32, ordinary unsigned adapters and no compensation")
    # open_data can discover a slider pair from Hugging Face metadata.
    if train_graph and (pairs or a.neg_dir):
        raise SystemExit("--train-graph does not support paired data or sliders")
    if pairs:
        if a.neg_dir or a.set_batch or a.consistency:
            raise SystemExit("paired --data does not combine with --neg-dir, --set-batch or --consistency")
        if a.pair_mode not in PAIR_MODES:
            raise SystemExit(f"--pair-mode {a.pair_mode}: choose {', '.join(PAIR_MODES)}")
        if not 0 < a.t_lo <= a.t_hi < 1:
            raise SystemExit("--t-lo and --t-hi: 0 < t-lo <= t-hi < 1")
        images, texts, files, rec_flip, d_images = read_pair_data(a)
    else:
        images, texts, files, rec_flip = read_data(a)
    slider = bool(a.neg_dir)
    if slider:   # double-ended slider: --data at +1, --neg-dir at -1, same subjects and captions
        n_images = read_neg_data(a, files, texts)
        if a.set_batch:
            raise SystemExit("--neg-dir (slider) and --set-batch do not combine")
        if a.batch % 2:
            raise SystemExit("--neg-dir: --batch must be even (half plus, half minus sprites)")
        if a.prior_frac > 0:
            print("slider: prior preservation off (prior sprites would run with the adapter off and give it no "
                  "gradient; strength 0 is the base by construction)", flush=True)
            a.prior_frac = 0.0
    keep, val_idx = split_val(files, a)   # held-out sprites: their loss finds the sweet spot
    if len(val_idx):
        v_images, v_texts = images[val_idx], [texts[i] for i in val_idx]
        images, texts = images[keep], [texts[i] for i in keep]
        if slider:
            vn_images, n_images = n_images[val_idx], n_images[keep]
        if pairs:
            vd_images, d_images = d_images[val_idx], d_images[keep]
        how = (f"names in {a.val_list}" if a.val_list else "the dataset's validation split"
               if getattr(a, "val_names", None) else f"{a.val_frac:.0%} at random")
        seen = set(texts)
        print(f"validation: {len(v_texts)} held-out sprites ({how}); {sum(t in seen for t in v_texts)} of their "
              "captions also occur in the training half", flush=True)
    elif a.extend_to:
        raise SystemExit("--extend-to needs a validation set (--val-frac or --val-list)")
    train_files = [files[i] for i in keep] if len(val_idx) else files   # (files keeps every name for --extra-val)
    if len(val_idx):
        rec_flip = [rec_flip[i] for i in keep]
    n_set = len(texts)
    scores = ImageScores(a, out, train_files, texts, images, a.repeat_bands) if a.score_images else None
    flip_ok = [a.flip and rf and not _NO_FLIP.search(t) for t, rf in zip(texts, rec_flip)]
    caps = [template(with_trigger(a.trigger, t)) for t in texts]
    caps_m = [template(with_trigger(a.trigger, mirror_text(t))) for t in texts]
    print(f"{n_set} {'pairs' if pairs else 'sprites'} from {a.data}; first caption: {caps[0]!r}", flush=True)

    if a.prior_frac > 0:
        if a.set_batch:
            raise SystemExit("--set-batch trains whole tile sets only: add --prior-frac 0")
        p_images, p_texts, p_flip = read_prior(a, out, device, texts)
        images = np.concatenate([images, p_images])
        caps += [template(t) for t in p_texts]
        caps_m += [template(mirror_text(t)) for t in p_texts]
        flip_ok += [a.flip and rf and not _NO_FLIP.search(t) for t, rf in zip(p_texts, p_flip)]
        print(f"prior preservation: {len(p_texts)} sprites without the trigger, {a.prior_frac:.0%} of each batch",
              flush=True)
    else:
        print("prior preservation off: prompts without the trigger may change too", flush=True)

    v_caps = [template(with_trigger(a.trigger, t)) for t in v_texts] if len(val_idx) else []
    # --extra-val NAME=captions.jsonl: the same val sprites scored again under other prompt texts (used as written,
    # no trigger added), e.g. the prompts a user of a no-caption LoRA would type; logged as val_<NAME>.
    extra = {}
    for spec in (a.extra_val if len(val_idx) else []):
        name, path = spec.split("=", 1)
        alt = {}
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                alt[r["file"]] = r["caption"].strip()
        extra[name] = [template(alt[files[i]]) for i in val_idx][:a.val_max]
    # --caption-mix: every wording of each training sprite, and its mirrored text; prior sprites keep their caption
    mix = parse_mix(a.caption_mix) if a.caption_mix else []
    forms = read_forms(a.caption_forms, train_files, [n for n, _ in mix if n != "caption"]) if mix else {}
    form_caps = [[template(with_trigger(a.trigger, c)) for c in forms[n]] + caps[n_set:] if n in forms else caps
                 for n, _ in mix]
    form_caps_m = [[template(with_trigger(a.trigger, mirror_text(c))) for c in forms[n]] + caps_m[n_set:]
                   if n in forms else caps_m for n, _ in mix]
    for texts_n in forms.values():   # a wording that mentions writing keeps its sprite from being mirrored, as captions do
        flip_ok[:n_set] = [f and not _NO_FLIP.search(c) for f, c in zip(flip_ok, texts_n)]
    text = Texts(caps + caps_m + sum(form_caps + form_caps_m, []) + v_caps + [c for v in extra.values() for c in v],
                 device, [n for n, _ in ENCODERS], **({"bench": bench} if bench else {}))
    train_src = text   # the captions as the training rows read them; validation and scoring read `text`
    if a.trim_prompt:
        full = text.sets[0][1].shape[1]
        train_src = text.trimmed(trim_width(*(s[1] for s in text.sets)))
        width = train_src.sets[0][1].shape[1]
        print(f"training prompt width: {width} of {full}", flush=True)
        if width == full:
            print("--trim-prompt has no effect on this data: its longest caption uses the full width", flush=True)
    # several encoders: each training row reads its caption from one of them, drawn at random by share. The draws have
    # their own generator, so the sprites, noise and t are those of a run on one encoder with the same seed.
    enc_gen = torch.Generator()
    enc_rows = [0] * len(ENCODERS)

    def train_text(ids):
        if len(ENCODERS) == 1:
            return train_src.get(ids)
        if slider:   # a subject's plus and minus sprite differ in the property only: one encoder for both
            enc = pair(draw_encoders(ENCODERS, len(ids) // 2, enc_gen))
        else:
            enc = draw_encoders(ENCODERS, len(ids), enc_gen, 16 if a.set_batch else 1)
        for k, n in enumerate(torch.bincount(enc, minlength=len(ENCODERS)).tolist()):
            enc_rows[k] += n
        return train_src.get(ids, enc)

    if len(ENCODERS) > 1:
        print(f"text encoders: {', '.join(f'{x:.0%} {n}' for n, x in ENCODERS)} of the training rows; val and "
              f"train_fixed are on {ENCODERS[0][0]}", flush=True)
    sid, sid_m = text.ids(caps), text.ids(caps_m)
    if mix:
        sid_mix, sid_mix_m = (torch.stack([text.ids(c) for c in x]) for x in (form_caps, form_caps_m))
        print("caption mix: " + ", ".join(f"{x:.0%} {n}" for n, x in mix), flush=True)
    if a.trim_prompt:   # every caption a batch can draw in any wording, and the empty one (caption dropout)
        drawn = [sid, sid_m] + ([sid_mix.flatten(), sid_mix_m.flatten()] if mix else [])
        check_trim(text, train_src, torch.cat(drawn + [torch.zeros(1, dtype=sid.dtype)]))
    flip_ok = torch.tensor([bool(f) for f in flip_ok])   # --flip 0 gives 0s, and torch.where needs a bool mask
    x0_all = to_x0(images, "cpu" if bench else device).to(device)
    if pairs:
        # the doodles, row for row with x0_all (zeros on the prior rows, which never read them)
        x0_dd = torch.cat([to_x0(d_images, device), torch.zeros_like(x0_all[n_set:])])
        n_pair = int(round(a.batch * (1 - a.prior_frac))) if a.prior_frac > 0 else a.batch
        print(f"pairs: {n_pair} pair rows and {a.batch - n_pair} prior rows per batch; mode {a.pair_mode}, doodle on "
              f"{a.p_ref:.0%} of pair rows" + (f", half of those start from the doodle at t in [{a.t_lo:g}, "
              f"{a.t_hi:g}]" if a.pair_mode != "ref" else ""), flush=True)

        def pair_inputs(idx, gen, eval_mode=False):   # (module-level pair_rows on this run's tensors)
            return pair_rows(idx, gen, x0_dd, x0_all, sid, sid_m, flip_ok, a, eval_mode)

        def pair_eval(rows, text=text):
            """Mean weighted loss over pair rows (fixed draws, 4 repeats of each row), as the training rows see a pair:
            the doodle in sc (ref/both) and/or as the start (img2img/both)."""
            ge = torch.Generator().manual_seed(1234)
            tot = n = 0
            with torch.no_grad():
                for k in range(0, len(rows), 32):
                    idx = rows[k:k + 32]
                    for _ in range(4):
                        xt, t, ids, target, ss, dd, use_ref = pair_inputs(idx, ge, eval_mode=True)
                        tok, mask, pool = text.get(ids)
                        sc = torch.where(use_ref[:, None, None, None], dd, torch.zeros_like(dd))
                        with torch.autocast(**autocast):
                            v = model(xt, t, pool, tok, mask, sc=sc).float()
                        tot += (loss_weights(ss) * (v - target) ** 2).mean().item() * len(idx)
                        n += len(idx)
            return tot / n
    if slider:
        x0_neg = to_x0(n_images, device)
        sgn = torch.cat([torch.ones(a.batch // 2), -torch.ones(a.batch // 2)]).to(device)   # plus half, minus half
        print(f"slider: {a.batch // 2} plus (+1, {Path(a.data).name}) and {a.batch // 2} minus (-1, "
              f"{Path(a.neg_dir).name}) sprites per batch, paired by subject, noise and t", flush=True)
    if a.set_batch:   # whole 16-tile sets per batch, one noise sample and one t per set (as a sampler draws a set)
        if a.batch % 16:
            raise SystemExit("--set-batch: --batch must be a multiple of 16 (whole sets)")
        sets_idx = tile_sets(train_files)
        if not len(sets_idx):
            raise SystemExit(f"--set-batch: no complete 16-tile sets (<set>__tile0.png .. tile15.png) in {a.data}")
        sp = torch.from_numpy(images[:n_set])
        same = lambda i, j: (sp[sets_idx[:, i]] == sp[sets_idx[:, j]]).all(-1)
        cons_a = torch.stack([same(i, 15) for i in range(16)], 1).to(device)   # [S, 16, 32, 32]: pixels = tile15's
        cons_b = torch.stack([same(i, 0) for i in range(16)], 1).to(device)    # pixels = tile0's
        print(f"set batches: {len(sets_idx)} sets of 16, {a.batch // 16} per step, consistency {a.consistency}",
              flush=True)
    elif a.consistency:
        raise SystemExit("--consistency needs --set-batch")

    model = load_teacher(device)
    if a.init_compensate and not a.init_b and not a.init_lora:
        raise SystemExit("--init-compensate needs --init-b > 0 (with B = 0 there is nothing to compensate)")
    if a.start_step is not None and not a.init_lora:
        raise SystemExit("--start-step continues a run: it needs --init-lora")
    alpha = lora_alpha(a)   # --rslora: alpha * sqrt(rank), so the scale alpha / rank is --alpha / sqrt(rank)
    if a.rslora:
        print(f"rsLoRA: alpha {a.alpha:g} / sqrt({a.rank}) = scale {alpha / a.rank:.4g} (saved as alpha {alpha:.6g}, "
              f"the same scale for every loader)", flush=True)
    adapters = add_adapters(model, a.rank, alpha, a.blocks, a.layers, a.init_b, a.init_compensate, a.seed)
    start, init_meta = 0, {}
    if a.init_lora:
        pm, pnet = load_init_lora(adapters, a.init_lora, a.rank, alpha, a.blocks, a.layers,
                                  a.init_compensate)
        start = a.start_step if a.start_step is not None else int(pm.get("train_steps", 0))
        if a.steps <= start:
            raise SystemExit(f"--steps {a.steps} must be past the start step {start} (--steps is the total, e.g. "
                             f"{start} -> {start + 6000} with --steps {start + 6000})")
        # the parent's init settings are this LoRA's history; --init-b does not apply to a warm start
        init_meta = dict(init_b=pnet.get("init_b"), init_compensate=pnet.get("init_compensate"),
                         init_lora=Path(a.init_lora).name, init_lora_hash=pm.get("sshs_model_hash"), start_step=start)
        torch.manual_seed(a.seed + start)   # fresh noise / t draws for the continuation
        print(f"warm start from {Path(a.init_lora).name} at step {start}; AdamW state starts fresh, so the lr warms up "
              f"again over {a.warmup} steps", flush=True)
        check_run_options(a, start)
    model.to(device)
    w0_sq = sum(float(m.base.weight.float().pow(2).sum()) for m in adapters.values())
    if fast_bf16:
        count = precast_frozen(model)
        print(f"precast {count:,} frozen linear/conv values for BF16 autocast", flush=True)
    # --compile: the training step runs the same model through torch.compile (fewer kernel launches per step);
    # adapters, saving and the LoRA file are unchanged. Validation uses the plain model, so only the training batch
    # shape pays the one-off compile.
    model.share_kv = bool(getattr(a, "share_kv", False))
    if model.share_kv and max(model.core_loops, model.dec_loops) == 1:
        print("--share-kv has no effect on this model: it has no looped blocks", flush=True)
    if fuse_ab and a.batch * 256 > 65536:
        print("--fuse-ab: above --batch 256 the 16x16 blocks use the plain adapter path", flush=True)
    run_model = model
    if a.compile != "off":
        if triton_mode or fuse_ab:
            import triton_cache
            triton_cache.install()   # shorter compile, same kernels
        # The first compiled call follows kernel installation. Disallow hidden graph breaks for custom kernels.
        if not blocks:   # blocks: compiled below, after the check on the plain model
            run_model = torch.compile(model, mode=None if a.compile == "default" else a.compile,
                                      fullgraph=bool(triton_mode or fuse_ab), dynamic=False if buckets else None)
    params = [p for m in adapters.values() for p in (m.A, m.B)]
    a_params, b_params = [m.A for m in adapters.values()], [m.B for m in adapters.values()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.99))
    # solstice_metadata.lora_metadata arguments; save_lora writes them with the ss_* / modelspec.* keys
    meta = dict(base=BASE, base_hash=BASE_HASH, rank=a.rank, alpha=alpha, blocks=a.blocks, layers=a.layers,
                training_optimizations=optimizations, training_compile=a.compile,
                text_encoders=format_encoders(ENCODERS), trigger=a.trigger, train_sprites=n_set,
                train_steps=a.steps, prior_frac=a.prior_frac,
                prior_images=len(images) - n_set if a.prior_frac > 0 else None, lr=a.lr, warmup=a.warmup,
                batch=a.batch, seed=a.seed, flip=a.flip, name=out.name, flow_shift=a.flow_shift,
                mixed_precision=PRECISION if device.type == "cuda" else "fp32",
                **schedule_meta(a), weight_decay=a.wd,
                caption_dropout=a.p_empty, set_batch=a.set_batch, consistency=a.consistency,
                **(init_meta or dict(init_b=a.init_b, init_compensate=a.init_compensate)),
                caption=template(with_trigger(a.trigger, "<caption>")), **(slider_meta(a) if slider else {}),
                **(dict(rslora="true", rslora_alpha=f"{a.alpha:g}") if a.rslora else {}),
                **(pair_meta(a) if pairs else {}),
                **(dict(caption_mix=",".join(f"{n}={x:g}" for n, x in mix)) if mix else {}),
                **(dict(epoch_shuffle="true") if a.epoch_shuffle else {}),
                **(dict(adaptive_repeats=a.adaptive_repeats, repeat_by=a.repeat_by, repeat_bands=a.repeat_bands,
                        repeat_every=a.score_every) if a.adaptive_repeats else {}),
                **a.dataset_meta, **getattr(a, "prior_meta", {}))   # hf: datasets: dataset_repo, dataset_revision (the commit trained on)
    n_params = sum(p.numel() for p in params)
    print(f"{len(adapters)} adapted layers, {n_params / 1e6:.2f}M trainable parameters", flush=True)

    g = torch.Generator().manual_seed(a.seed + start)   # = the run seed unless continuing
    enc_gen.manual_seed(a.seed + start + ENC_SEED_OFFSET)
    n_prior = int(round(a.batch * a.prior_frac)) if a.prior_frac > 0 else 0
    last_step = a.extend_to or a.steps
    plan_gen = torch.Generator().manual_seed(a.seed + start + PLAN_SEED_OFFSET)
    if a.epoch_shuffle:
        plan, plan_form = epoch_plan(n_set, last_step - start, a.batch - n_prior, plan_gen, [x for _, x in mix] or [1.0])
        print(f"shuffled passes: {(a.steps - start) * (a.batch - n_prior) / n_set:.1f} passes over {n_set} sprites by "
              f"step {a.steps}", flush=True)
    if scores:
        ref = caption_reference(a.trigger, texts)
        # (a Texts of its own: the training captions are encoded in the same batches as without scoring)
        ref_text = Texts([template(ref)], device, [ENCODERS[0][0]]) if ref else text
        ref_ids = torch.full((n_set,), ref_text.where[template(ref)] if ref else 0)
        rows = a.batch - n_prior
        print(f"image scores: {n_set} sprites at noise {', '.join(f'{t:g}' for t in a.score_levels)}, {a.score_draws} draws, "
              + (f"every {a.score_every} steps" if a.score_every else "at the start and the end")
              + f"; captions are compared with {repr(ref) if ref else 'the empty prompt'}", flush=True)
        if a.adaptive_repeats:
            need = math.ceil(n_set * (scores.lo + scores.hi) / 2 / rows)
            if need > a.score_every:
                raise SystemExit(f"--adaptive-repeats: {n_set} sprites need about {need} steps to be shown in proportion "
                                 f"to their repeats, more than the {a.score_every} between scorings. Raise --score-every, "
                                 "or use --score-images for the report alone")
            rep_gen = torch.Generator().manual_seed(a.seed + start + REPEAT_SEED_OFFSET)
            phase = torch.randperm(n_set, generator=torch.Generator().manual_seed(a.seed + PLAN_SEED_OFFSET)) % FORM_SLOTS
            slot_form = form_of_slot([x for _, x in mix] or [1.0])

    def plan_repeats(step):
        """--adaptive-repeats: rewrite the plan from here to the next scoring with the current repeats."""
        n = min(last_step, (step // a.score_every + 1) * a.score_every) - step
        if n <= 0 or not scores.adapted:
            return
        part, scores.owed = repeat_plan(scores.repeats(), scores.owed, n, a.batch - n_prior, rep_gen)
        seen, forms_ = torch.from_numpy(scores.views.copy()), []
        for batch_ in part:   # each sprite's wordings go on from its own count of views
            forms_.append(slot_form[(phase[batch_] + seen[batch_] * FORM_STRIDE) % FORM_SLOTS])
            seen += torch.bincount(batch_, minlength=n_set)
        plan[step - start:step - start + n], plan_form[step - start:step - start + n] = part, torch.stack(forms_)

    def score(step):
        if scores.base is None and start:   # a continued run: the base model is the adapters off
            scores.base = score_images(model, text, sid[:n_set], x0_all[:n_set], scores.files, a.score_levels,
                                       a.score_draws, device, sign=0.0)
        if step == scores.done:   # continued from a scoring at this very step
            return plan_repeats(step) if a.adaptive_repeats else None
        now = score_images(model, text, sid[:n_set], x0_all[:n_set], scores.files, a.score_levels, a.score_draws, device)
        if scores.base is None:
            scores.base = now if not a.init_b else score_images(model, text, sid[:n_set], x0_all[:n_set], scores.files,
                                                                a.score_levels, a.score_draws, device, sign=0.0)
        against = score_images(model, ref_text, ref_ids, x0_all[:n_set], scores.files, a.score_levels, a.score_draws, device)
        scores.update(step, now, against, log, start)
        if a.adaptive_repeats:
            plan_repeats(step)

    autocast = dict(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and PRECISION == "bf16")

    if len(val_idx):
        v_x0 = to_x0(v_images, device)[:a.val_max]
        v_ids = text.ids(v_caps)[:a.val_max]
        tr_pick = torch.randperm(n_set, generator=torch.Generator().manual_seed(7))[:min(n_set, a.val_max)]
        tr_x0, tr_ids = x0_all[tr_pick.to(device)], sid[tr_pick]
        if slider:
            vn_x0, trn_x0 = to_x0(vn_images, device)[:a.val_max], x0_neg[tr_pick.to(device)]
    every = a.eval_every or 0
    if pairs and len(val_idx):   # val pairs are rows past the training ones: x0_all / x0_dd get them appended
        n_rows = len(x0_all)
        x0_all = torch.cat([x0_all, to_x0(v_images, device)])
        x0_dd = torch.cat([x0_dd, to_x0(vd_images, device)])
        v_sid = text.ids(v_caps)
        sid, sid_m = torch.cat([sid, v_sid]), torch.cat([sid_m, v_sid])
        flip_ok = torch.cat([flip_ok, torch.zeros(len(v_caps), dtype=torch.bool)])
        v_rows = torch.arange(n_rows, n_rows + len(v_caps))[:a.val_max]
        tr_rows = tr_pick

    def by_encoder(first, loss):
        """val on every encoder: {} on one, else {"val_by_encoder": {name: loss}} (loss(text) for all but the first)."""
        if len(ENCODERS) == 1:
            return {}
        return {"val_by_encoder": {n: round(loss(text.only(k)) if k else first, 6)
                                   for k, (n, _) in enumerate(ENCODERS)}}

    def evaluate(step, log):
        if not len(val_idx):
            return
        if pairs:
            val = pair_eval(v_rows)
            rec = {"step": step, "val": round(val, 6), "train_fixed": round(pair_eval(tr_rows), 6),
                   **by_encoder(val, lambda tx: pair_eval(v_rows, tx)), "rel_delta": round(rel_delta(adapters, w0_sq), 8)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
            evals.append(rec)
            if step > start:
                save_lora(adapters, out / f"lora_{step:06d}.safetensors", {**meta, "train_steps": step, "val_loss": rec["val"]}, NUMBERED_DTYPE)
            return
        if slider:   # plus sprites at +1, minus sprites at -1; val = their mean. Both at 0 (the base) once.
            vp, vp_t = fixed_eval(model, text, v_x0, v_ids, device, by_t=True, sign=1.0)
            vm, vm_t = fixed_eval(model, text, vn_x0, v_ids, device, by_t=True, sign=-1.0)
            tp = fixed_eval(model, text, tr_x0, tr_ids, device, sign=1.0)
            tm = fixed_eval(model, text, trn_x0, tr_ids, device, sign=-1.0)
            rec = {"step": step, "val": round((vp + vm) / 2, 6), "val_plus": round(vp, 6), "val_minus": round(vm, 6),
                   "train_fixed": round((tp + tm) / 2, 6)}
            if step == start:
                rec["base_plus"] = round(fixed_eval(model, text, v_x0, v_ids, device, sign=0.0), 6)
                rec["base_minus"] = round(fixed_eval(model, text, vn_x0, v_ids, device, sign=0.0), 6)
            rec.update(by_encoder((vp + vm) / 2, lambda tx: (fixed_eval(model, tx, v_x0, v_ids, device, sign=1.0)
                                                             + fixed_eval(model, tx, vn_x0, v_ids, device, sign=-1.0)) / 2))
            rec["val_plus_by_t"] = {k: round(x, 6) for k, x in vp_t.items()}
            rec["val_minus_by_t"] = {k: round(x, 6) for k, x in vm_t.items()}
            rec["rel_delta"] = round(rel_delta(adapters, w0_sq), 8)
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
            evals.append(rec)
            if step > start:
                save_lora(adapters, out / f"lora_{step:06d}.safetensors", {**meta, "train_steps": step, "val_loss": rec["val"]}, NUMBERED_DTYPE)
            return
        val, val_t = fixed_eval(model, text, v_x0, v_ids, device, by_t=True)
        rec = {"step": step, "val": round(val, 6),
               "train_fixed": round(fixed_eval(model, text, tr_x0, tr_ids, device), 6)}
        rec.update(by_encoder(val, lambda tx: fixed_eval(model, tx, v_x0, v_ids, device)))
        for name, ecaps in extra.items():
            rec[f"val_{name}"] = round(fixed_eval(model, text, v_x0, text.ids(ecaps), device), 6)
        rec["val_by_t"] = {k: round(x, 6) for k, x in val_t.items()}
        rec["rel_delta"] = round(rel_delta(adapters, w0_sq), 8)
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(rec, flush=True)
        evals.append(rec)
        if step > start:
            save_lora(adapters, out / f"lora_{step:06d}.safetensors", {**meta, "train_steps": step, "val_loss": rec["val"]}, NUMBERED_DTYPE)
    evals = []
    t0, run = time.time(), 0.0
    log = open(out / "log.jsonl", "w")
    evaluate(start, log)   # step 0 = the base model (exactly, unless --init-b without --init-compensate); or the parent
    if scores:
        if a.init_lora:
            scores.resume(a.init_lora, start)
        else:
            scores.path.unlink(missing_ok=True)
        score(start)
    captured = None
    if fuse_ab:
        from fused_adapter import Shadow, install as enable_ab
        shadow = Shadow(adapters) if a.ab_shadow else None
        if shadow is not None:
            opt.register_step_post_hook(shadow.refresh)
        ab_options = dict(tiles=a.ab_tiles, split=bool(a.ab_split), shadow=shadow)
        enable_ab(adapters, **ab_options)
        print("Fused LoRA A/B training enabled", flush=True)
    if triton_mode:
        install(model, triton_mode)
    if a.check_optimizations and enabled:
        def check_run(on):
            """Loss and gradient of one fixed batch, uncompiled, with only the optimizations in `on`."""
            tri = tuple(n for n in triton_mode if f"triton_{n}" in on)
            model.share_kv = "share_kv" in on
            if triton_mode:
                install(model, tri or "off")
            if fuse_ab:
                enable_ab(adapters, "fuse_ab" in on, **ab_options)
            tok, mask, pool = (train_src if "trim_prompt" in on else text).get(c_ids, c_enc)
            sparse = "sparse_sc" in on
            v = lora_prediction(model, c_xt, c_t, pool, tok, mask, autocast, fast_prompt="fast_prompt" in on,
                                sparse_sc=sparse, sc_buckets=sc_bucket_sizes(len(c_t)) if sparse and buckets else (),
                                use_sc=c_sc, sign=c_sign)
            loss = (loss_weights(c_x0) * (v.float() - (c_eps - c_x0)) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).flatten() for p in params])
            return loss.detach(), grad.float()

        n = min(a.batch, 8)   # no larger: the plain pass needs more memory than optimized training
        rows = check_rows(text, sid[:n_set] if slider else sid[:len(images)], n // 2 if slider else n)
        c_ids = sid[rows].clone()
        c_x0 = x0_all[rows.to(device)]
        ge = torch.Generator().manual_seed(1234)   # its own draws: the run's random numbers do not move
        c_eps = torch.randn(c_x0.shape, generator=ge).to(device)
        c_t = torch.linspace(0.15, 0.85, len(rows), device=device)
        c_sc = torch.arange(len(rows), device=device) % 2 == 0
        if len(c_ids) > 1:
            c_ids[-1] = 0   # one dropped caption, as in training
        c_enc = torch.arange(len(rows)) % len(ENCODERS)   # every text encoder in turn
        c_sign = None
        if slider:
            c_ids, c_enc, c_eps, c_t, c_sc = (pair(x) for x in (c_ids, c_enc, c_eps, c_t, c_sc))
            c_x0 = torch.cat([c_x0, x0_neg[rows.to(device)]])
            c_sign = torch.cat([torch.ones(len(rows)), -torch.ones(len(rows))]).to(device)
            set_sign(model, c_sign)
        c_xt = (1 - c_t[:, None, None, None]) * c_x0 + c_t[:, None, None, None] * c_eps
        checked = [f for f in enabled if f in ("fast_prompt", "sparse_sc", "fuse_ab", "trim_prompt", "share_kv")
                   or f.startswith("triton_")]
        try:
            if checked:
                from lora_benchmark import checked_optimizations
                summary = checked_optimizations(bench, compare_batch, check_run, checked)
                if summary is not None:
                    print(f"optimizations match plain training on {len(c_ids)} rows of this data: {summary}", flush=True)
        finally:   # back to exactly the state training starts from
            opt.zero_grad(set_to_none=True)
            model.share_kv = bool(a.share_kv)
            set_sign(model, None)
            if triton_mode:
                install(model, triton_mode)
            if fuse_ab:
                enable_ab(adapters, **ab_options)
    if train_graph:
        from lora_graph import CapturedStep
        captured = CapturedStep(model, opt, lora_prediction, loss_weights, autocast, fast_prompt)
    if blocks:
        from lora_graph import BlockStep
        block_step = BlockStep(model, opt, loss_weights, autocast)

    def plain(on):
        """Validation and image scores run on the plain model: kernels and compiled blocks off, then on again."""
        if on and triton_mode:
            install(model, "off")
        if fuse_ab:
            enable_ab(adapters, not on, **({} if on else ab_options))
        if blocks:
            block_step.plain(on)
        if not on and triton_mode:
            install(model, triton_mode)

    gn_a = gn_b = 0.0
    losses = []
    clip_with_norm = getattr(torch.nn.utils, "clip_grads_with_norm_", None)
    half, t_half, t_last = start + (a.steps - start) // 2, None, None
    use_sc = sc_rows = None
    if bench:
        bench.check(x0_all, sid, width, plan, adapters)
        torch.cuda.synchronize()
        first_start = time.perf_counter()
    for step in range(start + 1, last_step + 1):
        if step in (half + 1, a.steps) and device.type == "cuda":
            torch.cuda.synchronize()   # the loop no longer waits for the GPU each step: wait here, for the two clock reads
        if step == half + 1:
            t_half = time.time()
            if bench:
                steady_start = time.perf_counter()
        if step == a.steps:
            t_last = time.time()   # before the last step and its evaluation
        for gr in opt.param_groups:
            gr["lr"] = a.lr * lr_factor(step, start, a)
        if slider:   # one draw per subject, used for its plus (+1) and minus (-1) sprite alike
            hb = a.batch // 2
            pick = torch.randint(n_set, (hb,), generator=g)
            flip = flip_ok[pick] & (torch.rand(hb, generator=g) < 0.5)
            ids = torch.where(flip, sid_m[pick], sid[pick])
            ids = pair(torch.where(torch.rand(hb, generator=g) < a.p_empty, torch.zeros_like(ids), ids))
            flip, dpick = pair(flip), to_device(pick, device)
            x0 = torch.cat([x0_all[dpick], x0_neg[dpick]])
            x0 = torch.where(to_device(flip, device)[:, None, None, None], x0.flip(-1), x0)
            tok, mask, pool = train_text(ids)
            t = pair(shift_t(torch.sigmoid(torch.randn(hb, device=device)), a.flow_shift).clamp(1e-4, 1 - 1e-4))
            eps = pair(torch.randn_like(x0[:hb]))
            set_sign(model, sgn)   # every step: an evaluation in between resets the sign
        elif pairs:   # pair rows, then prior rows with the base recipe
            xt, t, ids, target, x0, ref_x0, use_ref = pair_inputs(torch.randint(n_set, (n_pair,), generator=g), g)
            if a.batch > n_pair:
                k = a.batch - n_pair
                pi = n_set + torch.randint(len(images) - n_set, (k,), generator=g)
                pf = flip_ok[pi] & (torch.rand(k, generator=g) < 0.5)
                px0 = x0_all[pi.to(device)]
                px0 = torch.where(pf.to(device)[:, None, None, None], px0.flip(-1), px0)
                pids = torch.where(pf, sid_m[pi], sid[pi])
                pids = torch.where(torch.rand(k, generator=g) < a.p_empty, torch.zeros_like(pids), pids)
                pt = shift_t(torch.sigmoid(torch.randn(k, generator=g)), a.flow_shift).clamp(1e-4, 1 - 1e-4).to(device)
                peps = torch.randn(px0.shape, generator=g).to(device)
                pxt = (1 - pt[:, None, None, None]) * px0 + pt[:, None, None, None] * peps
                xt, t, x0 = torch.cat([xt, pxt]), torch.cat([t, pt]), torch.cat([x0, px0])
                target, ids = torch.cat([target, peps - px0]), torch.cat([ids, pids])
                use_ref = torch.cat([use_ref, torch.zeros(k, dtype=torch.bool, device=device)])
                ref_x0 = torch.cat([ref_x0, torch.zeros_like(px0)])
            tok, mask, pool = train_text(ids)
        elif a.epoch_shuffle:   # (the prior rows, first in the batch, are filled in below)
            pick = torch.cat([torch.zeros(n_prior, dtype=torch.long), plan[step - start - 1]])
        else:
            pick = torch.randint(n_set, (a.batch,), generator=g)
        if a.set_batch:
            sp_pick = torch.randint(len(sets_idx), (a.batch // 16,), generator=g)
            pick = sets_idx[sp_pick].reshape(-1)
        if a.prior_frac > 0 and not pairs:
            k = int(round(a.batch * a.prior_frac))
            pick[:k] = n_set + torch.randint(len(images) - n_set, (k,), generator=g)
        if not slider and not pairs:
            flip = flip_ok[pick] & (torch.rand(a.batch, generator=g) < 0.5)
            if mix:
                form = (torch.cat([torch.zeros(n_prior, dtype=torch.long), plan_form[step - start - 1]]) if a.epoch_shuffle
                        else form_of_slot([x for _, x in mix])[torch.randint(FORM_SLOTS, (a.batch,), generator=plan_gen)])
                ids = torch.where(flip, sid_mix_m[form, pick], sid_mix[form, pick])
            else:
                ids = torch.where(flip, sid_m[pick], sid[pick])
            ids = torch.where(torch.rand(a.batch, generator=g) < a.p_empty, torch.zeros_like(ids), ids)  # keeps CFG working
            if scores:
                scores.views += np.bincount(pick[n_prior:].numpy(), minlength=n_set)
            x0 = x0_all[to_device(pick, device)]
            x0 = torch.where(to_device(flip, device)[:, None, None, None], x0.flip(-1), x0)
            tok, mask, pool = train_text(ids)
            # rectified flow, as the teacher was trained: x_t = (1 - t) x0 + t eps, target velocity eps - x0
            if a.prefetch_sc:
                if (step - start - 1) % 50 == 0:
                    if bench:
                        draws = bench.window(sc_draws(x0, a.flow_shift, 50, bench.rng))
                    else:
                        draws = sc_draws(x0, a.flow_shift, min(50, last_step - step + 1))
                t, eps, use_sc, sc_rows = next(draws)
            else:
                t = shift_t(torch.sigmoid(torch.randn(a.batch, device=device)), a.flow_shift).clamp(1e-4, 1 - 1e-4)
                eps = torch.randn_like(x0)
        if a.set_batch:   # the first draw of each set for all 16 tiles
            ns = a.batch // 16
            t = t.reshape(ns, 16)[:, :1].expand(ns, 16).reshape(-1).contiguous()
            eps = eps.reshape(ns, 16, *eps.shape[1:])[:, :1].expand(ns, 16, *eps.shape[1:]).reshape(eps.shape).contiguous()
        tt = t[:, None, None, None]
        if not pairs:   # (pair rows come with their own x_t and target)
            xt = (1 - tt) * x0 + tt * eps
            target = eps - x0
        if blocks:
            if not a.prefetch_sc:
                use_sc = torch.rand(a.batch, device=device) < 0.5
            sc = _compact_sc(block_step.estimate, (xt, t, pool, tok, mask), None, use_sc, None, None, autocast,
                             buckets, sc_rows)
            loss = block_step.step(xt, t, pool, tok, mask, sc, x0, target)
        elif captured is not None:
            use_sc = torch.rand(a.batch, device=device) < 0.5
            loss = captured(xt, t, pool, tok, mask, use_sc, x0, target)
        else:
            v = lora_prediction(run_model, xt, t, pool, tok, mask, autocast,
                                fast_prompt=fast_prompt, sparse_sc=sparse_sc, sc_buckets=buckets,
                                use_sc=use_sc, sc_rows=sc_rows, sign=sgn if slider else None,
                                use_ref=use_ref if pairs else None, ref_x0=ref_x0 if pairs else None)
            loss = (loss_weights(x0) * (v.float() - target) ** 2).mean()
            if a.set_batch and a.consistency > 0:
                loss = loss + a.consistency * consistency_loss(xt, t, v, cons_a[sp_pick], cons_b[sp_pick])
            opt.zero_grad(set_to_none=True)
            loss.backward()
        if bench and bench.probe:
            bench.snapshot(adapters, step, True)
        # pre-clip gradient norms of all A and all B parameters, averaged over the logging interval
        if clip_with_norm is not None:   # each tensor's norm once, for the log and the clip alike (the same values)
            norms = torch._foreach_norm([p.grad for p in params])   # params order: A, B, A, B, ...
            gn_a = gn_a + torch.linalg.vector_norm(torch.stack(norms[0::2]))
            gn_b = gn_b + torch.linalg.vector_norm(torch.stack(norms[1::2]))
            clip_with_norm(params, 1.0, torch.linalg.vector_norm(torch.stack(norms)))
        else:   # older torch
            gn_a = gn_a + torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in a_params])))
            gn_b = gn_b + torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in b_params])))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if bench and bench.probe:
            bench.probe_step(step, loss, opt, params, adapters, block_step)
            if step == 2:
                log.close()
                return
        if bench and step in (1, last_step):
            torch.cuda.synchronize()
            if step == 1:
                bench.first = time.perf_counter() - first_start
            else:
                bench.steady = time.perf_counter() - steady_start
        losses.append(loss.detach())   # read every 50 steps: no wait for the GPU in between
        if step % 50 == 0 or (a.log_step_losses and step == a.steps):
            values = torch.stack(losses).tolist()
            if not all(map(math.isfinite, values)):
                bad = step - len(values) + 1 + next(i for i, x in enumerate(values) if not math.isfinite(x))
                raise SystemExit(f"the loss stopped being finite at step {bad}: training stopped, and {out} keeps the "
                                 f"LoRAs saved before it")
            for x in values:   # the same values added in the same order as before
                run += x
            losses.clear()
            rec = {"step": step, "loss": round(run / len(values), 5), "minutes": round((time.time() - t0) / 60, 2),
                   "grad_norm_A": round(float(gn_a) / len(values), 6), "grad_norm_B": round(float(gn_b) / len(values), 6)}
            if a.log_step_losses:
                rec["losses"] = values
                rec["elapsed_s"] = time.time() - t0
            log.write(json.dumps(rec) + "\n"); log.flush()
            run = 0.0
            gn_a = gn_b = 0.0
            if step % 250 == 0:
                print(rec, flush=True)
        if scores and ((a.score_every and step % a.score_every == 0) or step == last_step):
            plain(True)
            score(step)
            plain(False)
        if every and step % every == 0:
            plain(True)
            evaluate(step, log)
            plain(False)
            # --patience N: stop once N evals in a row have not beaten the lowest val (run past the optimum, then stop)
            if a.patience and len(evals) > a.patience + 1:
                i_best = min(range(1, len(evals)), key=lambda i: evals[i]["val"])
                if len(evals) - 1 - i_best >= a.patience:
                    print(f"patience: no new val minimum for {a.patience} evals (best step {evals[i_best]['step']}); "
                          f"stopping at step {step}", flush=True)
                    log.write(json.dumps({"step": step, "stopped": "patience", "best_step": evals[i_best]["step"]}) + "\n")
                    break
            if a.extend_to and step == a.steps:   # (once: --steps becomes the new end)
                verdict = still_learning(evals)
                print(f"--extend-to: {'still learning, going on to step ' + str(last_step) if verdict['extend'] else 'no longer improving, stopping'} "
                      f"({verdict})", flush=True)
                log.write(json.dumps({"step": step, "extension": verdict}) + "\n"); log.flush()
                if not verdict["extend"]:
                    break
                meta.update(train_steps=last_step, extended_from=a.steps)
                a.steps, a.extend_to = last_step, 0
        elif step in a.save:
            save_lora(adapters, out / f"lora_{step:06d}.safetensors", {**meta, "train_steps": step}, NUMBERED_DTYPE)
    if scores and scores.done != step:   # stopped early
        plain(True)
        score(step)
    save_lora(adapters, out / "lora.safetensors", meta, SAVE_DTYPE)
    if bench:
        bench.finish(opt, params, optimizations, block_step)
    if evals:
        best = min(evals[1:] or evals, key=lambda r: r["val"])
        (out / "val_best.json").write_text(json.dumps({"best": best, "curve": evals}, indent=1))
        print(f"lowest validation loss at step {best['step']}: {best['val']} (train_fixed {best['train_fixed']})", flush=True)
    if len(ENCODERS) > 1:
        print("training rows per text encoder: " + ", ".join(f"{n} {k / sum(enc_rows):.1%}"
                                                             for (n, _), k in zip(ENCODERS, enc_rows)), flush=True)
    print(f"saved {out / 'lora.safetensors'} after {(time.time() - t0) / 60:.1f} min", flush=True)
    if t_half is not None and t_last is not None and (not every or every >= a.steps - start) and a.steps - 1 > half:
        # timed only when no evaluation falls inside the second half
        print(f"second half of the run: {(t_last - t_half) / (a.steps - 1 - half):.3f} s/step", flush=True)
    if device.type == "cuda":
        print(f"peak GPU memory while training: {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)


# --- scan -------------------------------------------------------------------------------------------
def scan(a):
    """Validation loss of saved LoRAs at several strengths, on the same held-out sprites, noise and t as training
    (same --data/--trigger/--seed/--val-frac or --val-list/--val-max as the run). Strength 0 is the base. s* = the
    strength with the lowest loss: >1.2 under-applied, <0.85 overtrained. With --leak-prompts (untriggered lines),
    also draws them with the base and each LoRA at 1.0 (same seeds) and reports the mean absolute RGBA difference
    (0-255) and the share of pixels that changed by more than 8 in any channel."""
    device = G.resolve_device(a.device)
    open_data(a)
    if is_pair_folder(a.data):
        raise SystemExit("scan scores sprites at several strengths; paired data (doodle -> sprite) is not supported: "
                         "use the training run's log.jsonl (its val is the pair loss)")
    images, texts, files, _ = read_data(a)
    n_images = read_neg_data(a, files, texts) if a.neg_dir else None
    _, val_idx = split_val(files, a)
    if not len(val_idx):
        raise SystemExit("scan needs --val-frac or --val-list (the run's split)")
    v_caps = [template(with_trigger(a.trigger, texts[i])) for i in val_idx][:a.val_max]
    leak = [l.strip() for l in open(a.leak_prompts) if l.strip() and not l.startswith("#")] if a.leak_prompts else []
    l_caps = [template(l) for l in leak for _ in range(a.seeds)]
    text = Texts(v_caps + l_caps, device)
    v_x0, v_ids = to_x0(images[val_idx][:a.val_max], device), text.ids(v_caps)
    vn_x0 = to_x0(n_images[val_idx][:a.val_max], device) if a.neg_dir else None
    l_ids, l_seeds = (text.ids(l_caps), [s for _ in leak for s in range(a.seeds)]) if leak else (None, None)

    def drawn(model):
        x = sample_batch(model, text, l_ids, l_seeds, device)
        return np.stack([np.asarray(im) for im in to_images(x)]).astype(np.int16)

    def with_adapters(lora):
        return teacher_with_adapters(device, lora)

    model = load_teacher(device)
    base = fixed_eval(model, text, v_x0, v_ids, device)
    base_neg = fixed_eval(model, text, vn_x0, v_ids, device) if a.neg_dir else None
    base_px = drawn(model) if leak else None
    del model
    print(f"{len(v_caps)} val sprites; base (strength 0) {base:.6f}"
          + (f", minus-end sprites {base_neg:.6f}" if a.neg_dir else ""), flush=True)
    rows = []
    for lora in a.lora:
        rec = {"lora": str(lora), "base": round(base, 6), "val": {}}
        if a.neg_dir:   # slider: the --neg-dir sprites at the same strengths; their best strength should be near -1
            rec["base_neg"], rec["val_neg"] = round(base_neg, 6), {}
        model, set_strength = with_adapters(lora)
        for s in a.strengths:
            set_strength(s)
            rec["val"][f"{s:g}"] = round(fixed_eval(model, text, v_x0, v_ids, device), 6)
            if a.neg_dir:
                rec["val_neg"][f"{s:g}"] = round(fixed_eval(model, text, vn_x0, v_ids, device), 6)
        rec["s_star"] = float(min(rec["val"], key=rec["val"].get))
        if a.neg_dir:
            rec["s_star_neg"] = float(min(rec["val_neg"], key=rec["val_neg"].get))
        if leak:
            set_strength(1.0)
            d = np.abs(drawn(model) - base_px)
            rec["leak_mean_abs"] = round(float(d.mean()), 3)
            rec["leak_changed"] = round(float((d.max(-1) > 8).mean()), 4)
        del model
        rows.append(rec)
        print(json.dumps(rec), flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


# --- sheet ------------------------------------------------------------------------------------------
def sheet(a):
    """Rows: base, then the LoRA at each strength (several --lora files: each file at each strength, e.g. a file and
    its reduced copies). Columns: each prompt at each seed. Teacher sampling. With several files, also writes
    <out>.json: each row's pixel difference from the first file's row at the same strength."""
    from PIL import ImageDraw, ImageFont
    import textwrap
    device = G.resolve_device(a.device)
    prompts = [l.strip() for l in open(hf_prompts(a.prompts)) if l.strip() and not l.startswith("#")]
    text = Texts([template(p) for p in prompts], device)
    ids = text.ids([template(p) for p in prompts for _ in range(a.seeds)])
    seeds = [s for _ in prompts for s in range(a.seeds)]
    loras = a.lora if isinstance(a.lora, list) else [a.lora]
    labels = list(getattr(a, "labels", None) or []) + [Path(l).stem for l in loras[len(getattr(a, "labels", None) or []):]]
    if len(loras) == 1:
        rows = [("base", None, 0.0)] + [(f"strength {s:g}", loras[0], s) for s in a.strengths]
    else:
        rows = [("base", None, 0.0)] + [(lab + (f" x{s:g}" if len(a.strengths) > 1 else ""), l, s)
                                         for l, lab in zip(loras, labels) for s in a.strengths]
    cells = []
    for label, lora, s in rows:
        model = load_teacher(device, lora if s else None, s)
        cells.append(to_images(sample_batch(model, text, ids, seeds, device)))
        del model
    if len(loras) > 1:   # pixel difference from the first file at the same strength (0-255; share changed by > 8)
        px = lambda im: np.stack([np.asarray(i) for i in im]).astype(np.int16)
        first = {s: px(cells[1 + j]) for j, s in enumerate(a.strengths)}
        diffs = []
        for (label, lora, s), c in zip(rows[1:], cells[1:]):
            d = np.abs(px(c) - first[s])
            diffs.append({"row": label, "lora": str(lora), "strength": s, "mean_abs": round(float(d.mean()), 3),
                          "changed": round(float((d.max(-1) > 8).mean()), 4)})
            print(f"{label:30s} vs first file: mean |diff| {diffs[-1]['mean_abs']:.2f}, changed {diffs[-1]['changed']:.1%}")
        Path(str(a.out) + ".json").write_text(json.dumps({"prompts": prompts, "seeds": a.seeds, "rows": diffs},
                                                         indent=1) + "\n")
    z, gap, lw, head = 3, 4, (110 if len(loras) == 1 else 170), 64
    cw = 32 * z + gap
    W, H = lw + len(cells[0]) * cw + 10, head + len(rows) * cw + 6
    im = Image.new("RGB", (W, H), (58, 58, 68))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    for i, p in enumerate(prompts):
        d.multiline_text((lw + i * a.seeds * cw, 6), "\n".join(textwrap.wrap(p, 15 * a.seeds)[:4]),
                         fill=(235, 235, 240), font=font)
    for r, (label, _, _) in enumerate(rows):
        d.text((8, head + r * cw + 40), label, fill=(235, 235, 240), font=font)
        for c, sprite in enumerate(cells[r]):
            tile = Image.new("RGBA", (32, 32), (180, 180, 190, 255))
            tile.alpha_composite(sprite)
            im.paste(tile.convert("RGB").resize((32 * z, 32 * z), Image.NEAREST), (lw + c * cw, head + r * cw))
    im.save(a.out)
    print("saved", a.out)


# --- leak -------------------------------------------------------------------------------------------
@torch.no_grad()
def leak(a):
    """Base drift: does a LoRA change what the teacher does for ordinary, untriggered prompts? Unweighted flow loss
    (MSE of the predicted velocity, all four channels) on a folder of held-out captioned sprites that are not in the
    LoRA's set, at fixed t 0.2 / 0.4 / 0.6 / 0.8 and fixed noise, for the teacher and the teacher + each LoRA at
    strength 1 (unmerged adapters). Captions are used as written (template added, no trigger). A few percent above the
    base is normal; a LoRA whose loss rises much more than its siblings' bleeds its style into every prompt."""
    device = G.resolve_device(a.device)
    open_data(a, splits=False)   # hf: the dataset's training folder, captions as written
    images, texts = read_folder(a.data)
    images, texts = images[:a.n], texts[:a.n]
    caps = [template(t) for t in texts]
    text = Texts(caps, device)
    tok, mask, pool = text.get(text.ids(caps))
    x0 = to_x0(images, device)
    # fixed noise: one draw for the whole set, on the device (CPU and CUDA draws differ, so compare on one device)
    eps = torch.randn(x0.shape, generator=torch.Generator(device=device).manual_seed(a.noise_seed), device=device)
    autocast = dict(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and PRECISION == "bf16")

    def flow_loss(model):
        by_t = {}
        for t in LEAK_TS:
            xt = (1 - t) * x0 + t * eps
            tt = torch.full((len(x0),), t, device=device)
            with torch.autocast(**autocast):
                v = model(xt, tt, pool, tok, mask)
            by_t[f"{t:g}"] = float(((v.float() - (eps - x0)) ** 2).flatten(1).mean(1).mean())
        return sum(by_t.values()) / len(by_t), by_t

    model = load_teacher(device)
    base, base_t = flow_loss(model)
    del model
    res = {"teacher": BASE, "data": a.dataset_meta.get("dataset_repo") or Path(a.data).name, "sprites": len(caps),
           "t": list(LEAK_TS),
           "text_encoder": format_encoders(ENCODERS), "noise_seed": a.noise_seed, "base": round(base, 6), "base_by_t": {k: round(v, 6) for k, v in base_t.items()},
           "loras": []}
    print(f"{len(caps)} sprites from {a.data}; t {', '.join(f'{t:g}' for t in LEAK_TS)}", flush=True)
    print(f"{base:.5f}           base ({BASE})", flush=True)
    for lora in a.lora:
        model, _ = teacher_with_adapters(device, lora)   # scale = alpha / rank: strength 1
        loss, by_t = flow_loss(model)
        del model
        pct = 100 * (loss / base - 1)
        res["loras"].append({"lora": str(lora), "loss": round(loss, 6), "vs_base_pct": round(pct, 2),
                             "by_t": {k: round(v, 6) for k, v in by_t.items()}})
        print(f"{loss:.5f} {pct:+6.1f}%   {lora}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
        print("saved", a.out)
    return res


def add_teacher_args(p, what="teacher to train or sample"):
    p.add_argument("--model", choices=list(MODELS), default=None,
                   help=f"{what}: a release (default d62-1224, 1.0; scan, sheet, leak and reduce default to the base "
                   "named in the LoRA's metadata). Earlier releases: d62-1211 (the beta, same layout), l62-1204 (looped "
                   "core), r80-1202. Weights missing from pytorch/<release>/ are downloaded from the model repository")
    p.add_argument("--checkpoint", default="", help="instead of --model: any Solstice teacher .safetensors (e.g. one "
                   "you fine-tuned); its config comes from its metadata or --config")
    p.add_argument("--config", default="", help="model config for --checkpoint (or to override --model's), e.g. "
                   "configs/d62-1224.json")
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16", help="arithmetic for the model on a GPU: bf16 "
                   "autocast (default; weights and the LoRA stay fp32) or full fp32, which needs more memory and time. The "
                   "CPU always runs fp32")
    p.add_argument("--text-encoder", default=None, metavar="NAME[=SHARE],...", help="text encoders, named as in "
                   "generate.py. train: mixed (default for a new LoRA, recommended) = " + MIXED.replace("%", "%%") + ": "
                   "each training row reads its caption from one of the three, drawn at random by share, so the LoRA "
                   "learns all three; your own list with shares that add up to 1; or one name, e.g. t5gemma, "
                   "which trains as before the option existed. The first one is used for val and drawn priors. A run continued with "
                   "--init-lora keeps its parent's encoders. scan, sheet, leak, reduce: one name (default: the first "
                   "encoder the LoRA was trained on)")
    p.add_argument("--text-device", choices=("auto", "cpu", "cuda"), default="auto", help="where the text encoders "
                   "run for their one pass over the captions (default: the training device). They are unloaded before "
                   "the model loads, so this only sets the peak of that pass: cpu keeps them off a small GPU")
    p.add_argument("--text-encoder-dtype", choices=("bf16", "fp8", "fp32"), default=None, help="precision of the "
                   "t5gemma encoder for that pass: bf16 (GPU default, 4.9 GB), fp8 (converted at load, GPU only, "
                   "2.4 GB) or fp32 (CPU default, about 10.5 GB of RAM). Without --text-encoder it means t5gemma alone")


def add_data_args(p):
    p.add_argument("--data-ids", default="", help="with a pack as --data: a file choosing its rows, one per line: a "
                   "sprite id, or a JSON object {\"id\", \"caption\", \"flip\"} whose caption / flip replace the pack's")
    p.add_argument("--reduce-colours", choices=("merge", "despill+merge"), default=None, help="PNG folders: train on "
                   "the sprites after the base model's colour preparation (solstice_colours.py): merge = near-duplicate "
                   "colours merged within each sprite (generated sprites: a few hundred colours down to about 50); "
                   "despill+merge = magenta-key spill outside the outline cleared first (sprites keyed from a magenta "
                   "background). Also applies to --neg-dir. Default: the PNGs as they are")
    p.add_argument("--reduce-cache", default="", help="with --reduce-colours: folder of the cache of prepared sprites "
                   "(reduced.npz; default <data>/.reduced). Keyed by file content, mode and rule version: a changed "
                   "file or setting is prepared again, everything else is reused")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train a LoRA on a folder of captioned 32x32 sprites")
    t.add_argument("--data", required=True, help="folder of 32x32 PNGs with captions.jsonl, metadata.jsonl or .txt "
                   "sidecars, a pack (pack_32.npz + sprites.jsonl, as build_pack.py writes), whose stored pixels are "
                   "used as they are, a pair folder (pairs.jsonl, or metadata.jsonl with doodle_file_name: paired "
                   "image-to-image training, see --pair-mode), or hf:OWNER/NAME[@REVISION], a Hugging Face imagefolder "
                   "dataset (downloaded to the HF cache; HF_TOKEN for private repos; slider and pair datasets are "
                   "recognised)")
    add_data_args(t)
    t.add_argument("--out", required=True)
    t.add_argument("--trigger", default=None, help='words put before every caption, e.g. "spectral style"; default: '
                   'none, or an hf: dataset\'s dataset_info.json trigger ("" for none)')
    t.add_argument("--steps", type=int, default=2500, help="training steps (default 2500)")
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate (default 1e-4; the published 1.0 LoRAs "
                   "used 2e-4)")
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--schedule", choices=SCHEDULES, default=None, help="lr schedule after the --warmup ramp: "
                   "constant [default]; cosine: decay to --cooldown-floor at --steps; hold-decay: hold the full lr "
                   "for --hold-frac of the run, then decay to the floor; wsd (warmup-stable-decay): hold until "
                   "--cooldown-from or the last --decay-frac of the run, then decay to the floor")
    t.add_argument("--cosine", action="store_true", help="alias of --schedule cosine (decay to 0.1x at --steps)")
    t.add_argument("--hold-frac", type=float, default=0.0, help="hold-decay: share of the run held at the full lr "
                   "before the decay (never less than --warmup) [0]")
    t.add_argument("--decay-frac", type=float, default=None, help="wsd: share of the run at the end spent decaying "
                   "[0.15]")
    t.add_argument("--cooldown-from", type=int, default=None, help="wsd: absolute step the decay starts at "
                   "(overrides --decay-frac), as in train_model.py")
    t.add_argument("--cooldown-floor", type=float, default=None, help="final lr as a fraction of --lr [cosine and "
                   "hold-decay 0.1, wsd 1/30]")
    t.add_argument("--cooldown-shape", choices=["cosine", "linear"], default="cosine", help="decay curve [cosine]")
    t.add_argument("--extend-to", type=int, default=0, help="with --eval-every: at --steps, go on to this step if the "
                   "validation loss is still falling (the mean of the last 3 evaluations is below the 3 before, and one "
                   "of them is the lowest so far); constant schedule only")
    t.add_argument("--epoch-shuffle", action="store_true", help="go through the set in shuffled passes, every sprite "
                   "once per pass, instead of drawing each batch at random")
    t.add_argument("--caption-forms", default="", help="with --caption-mix: a JSONL file with other wordings of the "
                   'captions, {"file": "001.png", "short": "...", ...}')
    t.add_argument("--caption-mix", default="", help='share of the training rows on each wording, e.g. "caption=0.75,'
                   'short=0.15,shuffled=0.1" (caption: the set\'s own; steps of 0.05, adding up to 1)')
    t.add_argument("--score-images", action="store_true", help="experimental: the loss of every training sprite at the "
                   "start, every --score-every steps and at the end, with a histogram and flags (likely wrong captions, stuck "
                   "images, odd ones out, exact copies) in image_flags.md. Report only: training is the same as without it")
    t.add_argument("--score-every", type=int, default=0, help="steps between scorings [--eval-every]")
    t.add_argument("--score-levels", type=float, nargs="+", default=[0.6, 0.7, 0.8, 0.9], help="noise levels each sprite "
                   "is scored at [0.6 0.7 0.8 0.9]")
    t.add_argument("--score-draws", type=int, default=2, help="noise draws per level [2]")
    t.add_argument("--flag-share", type=float, default=0.05, help="share of the set each flag marks at most [0.05]")
    t.add_argument("--adaptive-repeats", nargs="?", const="1-3", default="", metavar="LOW-HIGH", help="experimental, hard example "
                   "mining: after "
                   "each scoring, show the sprites with the highest loss more often until the next one, LOW to HIGH times "
                   "(1-3 when no range is given). Steps, prior and captions stay as they are; sprites flagged wrong-caption "
                   "stay at LOW. Turns on --score-images and --epoch-shuffle")
    t.add_argument("--repeat-by", choices=("detail", "loss"), default="detail", help="which sprites count as worst: detail "
                   "= the highest loss for their level of detail (colours, edges, size) [default]; loss = the highest loss")
    t.add_argument("--repeat-bands", type=int, default=3, help="bands of equal size the sprites are sorted into, lowest to "
                   "highest repeats; a sprite moves one band at a time [3]")
    t.add_argument("--text-cache", default="", help="folder that keeps the encoded captions, so another run with the "
                   "same captions and encoders does not encode them again (about 0.3 MB per caption and encoder)")
    t.add_argument("--wd", type=float, default=0.0, help="AdamW weight decay on the adapters (default 0)")
    t.add_argument("--p-empty", type=float, default=0.1, help="share of training captions replaced by the empty "
                   "prompt, which keeps classifier-free guidance working (default 0.1)")
    t.add_argument("--set-batch", action="store_true", help="tilesets: batches of whole 16-tile sets (files "
                   "<set>__tile0.png .. tile15.png), one noise sample and t per set; needs --prior-frac 0")
    t.add_argument("--consistency", type=float, default=0.0, help="with --set-batch: weight of a loss that makes each "
                   "tile's predicted x0 agree with tile15 / tile0 where the training tiles equal them")
    t.add_argument("--init-b", type=float, default=0.0,
                   help="initialise B ~ N(0, (s * sigma_A)^2) instead of zeros, sigma_A = 1 / sqrt(in_features) "
                        "(A's std); drawn from the run seed. 0 = zero B (the default recipe)")
    t.add_argument("--init-compensate", action="store_true",
                   help="with --init-b: train delta = scale * (B A - B0 A0) so step 0 is exactly the base model; files "
                        "are saved as the equivalent rank-2r adapter (rank and alpha doubled), which every loader reads")
    t.add_argument("--init-lora", default="",
                   help="warm start: load A / B from this LoRA file (same --rank, --alpha, --blocks, --layers; a "
                        "compensated rank-2r file needs --init-compensate and its trained rank). The optimizer state is "
                        "not saved, so AdamW starts fresh and the --warmup ramp runs again from the start step")
    t.add_argument("--start-step", type=int, default=None,
                   help="with --init-lora: the step to continue from (default: the file's train_steps). Steps, save "
                        "names, evals and the recorded train_steps continue from it; --steps is the total "
                        "(12000 -> 18000: --steps 18000)")
    t.add_argument("--flow-shift", type=float, default=1.0,
                   help="shift the training timesteps (logit-normal t, t = 1 noise) by t' = s t / (1 + (s - 1) t): "
                        "s > 1 trains more at high noise (layout), s < 1 more at low noise (detail); 1 = the base "
                        "recipe. Applies to the whole batch, prior included; validation and fixed-train losses stay on "
                        "their fixed unshifted timesteps, so runs with different shifts compare directly")
    t.add_argument("--rank", type=int, default=16, help="adapter rank (default 16; alpha defaults to the rank)")
    t.add_argument("--alpha", type=float, default=0, help="adapter scale alpha / rank; default: equal to rank (scale 1). "
                   "With --rslora the scale is alpha / sqrt(rank) and --alpha must be given (floats are fine, e.g. 1.5)")
    t.add_argument("--rslora", action="store_true", help="rank-stabilised scale alpha / sqrt(rank) (Kalajdzievski 2023) "
                   "instead of alpha / rank, for high ranks; the file stores alpha * sqrt(rank) as its alpha, so it loads "
                   "unchanged everywhere")
    t.add_argument("--blocks", default="all", choices=list(BLOCKS))
    t.add_argument("--layers", default="attn+mlp", choices=list(LAYERS),
                   help="which linears get adapters: attn+mlp (default) every attention and MLP linear; cross: cross-attention "
                        "only; cross+pixfull: cross-attention in every chosen stack plus every linear of the pixel blocks "
                        "(with --blocks all+pix): less drift without the trigger, about a third of the file size")
    t.add_argument("--flip", type=int, default=1, help="1: also train mirrored copies (side words swapped)")
    t.add_argument("--prior-frac", type=float, default=0.5, help="share of each batch from the prior set (0: off)")
    t.add_argument("--prior-prompts", default=None, help="prompts the teacher draws the prior from (default "
                   "prior_prompts.txt next to this file; giving it means drawing, not a published set)")
    t.add_argument("--prior-n", type=int, default=None, help="how many prior prompts to draw (default 400); with "
                   "--prior-dataset, use only its first N sprites (default all)")
    t.add_argument("--prior-dir", default="", help="use your own captioned sprites as the prior instead")
    t.add_argument("--prior-dataset", default="auto", help="auto (default): the published prior drawn by the base "
                   "you train on (d62-1224: ThalisAI/solstice-prior-d62-1224-dataset, 1,000 sprites; d62-1211: 400), "
                   "else the teacher draws one; OWNER/NAME[@REVISION]: that Hugging Face dataset (it must match the "
                   "base: a prior drawn by another model teaches that model's look); none: always draw; matched: the teacher "
                   "draws this training set's own captions without the trigger (long runs and characters: less drift)")
    t.add_argument("--prior-strip", action="append", default=[], help="with --prior-dataset matched: a word or "
                   "phrase to remove from the captions before drawing, e.g. the character's name (repeatable)")
    t.add_argument("--save", type=int, nargs="*", default=[], help="also save at these steps")
    t.add_argument("--val-frac", type=float, default=0.0, help="hold out this share of the set as a validation set (e.g. 0.05)")
    t.add_argument("--val-list", default="", help="file of PNG names to hold out instead of --val-frac (grouped splits: "
                   "whole designs, characters or tilesets); with paired data, pair keys")
    t.add_argument("--val-max", type=int, default=256, help="at most this many sprites in each fixed evaluation")
    t.add_argument("--eval-every", type=int, default=0, help="with --val-frac: validation and fixed-train loss every N steps, "
                   "saving the LoRA at each; val_best.json names the lowest-validation step")
    t.add_argument("--extra-val", action="append", default=[], help="NAME=captions.jsonl: also score the val sprites "
                   "with these prompt texts (as written, no trigger added); logged as val_NAME")
    t.add_argument("--patience", type=int, default=0, help="with --eval-every: stop after N evals without a new val minimum")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    t.add_argument("--save-dtype", choices=("fp32", "bf16"), default="fp32", help="tensor dtype of the final lora.safetensors: "
                   "fp32 (default) or bf16 (half the size; loaders convert to fp32, and training still runs on fp32 LoRA "
                   "weights)")
    t.add_argument("--numbered-save-dtype", choices=("fp32", "bf16"), default="fp32", help="tensor dtype of the numbered "
                   "lora_NNNNNN.safetensors saves (default fp32, the files --init-lora continues from)")
    import lora_benchmark
    lora_benchmark.arguments(t)
    add_optimization_args(t)
    t.add_argument("--log-step-losses", action="store_true",
                   help="include individual losses in each log interval for paired training comparisons")
    t.add_argument("--compile", choices=("off", "default", "reduce-overhead", "blocks"), default="off", help="run the model through "
                   "torch.compile: fewer kernel launches per step after a one-off compile. blocks: compile "
                   "each kind of block once, for a much shorter start (CUDA, --sparse-sc)")
    t.add_argument("--neg-dir", default="", help="double-ended slider: folder of the minus-end sprites, with exactly the "
                   "--data folder's file names and captions; --data trains at strength +1, this folder at -1 (half of "
                   "each batch each, paired by subject); no trigger needed, prior off")
    t.add_argument("--slider-names", default="", help="with --neg-dir: the two ends' names for the metadata, minus "
                   "(strength -1) first, e.g. dark,light")
    t.add_argument("--pair-mode", choices=PAIR_MODES, default="both", help="paired --data (doodle -> sprite): "
                   "img2img = half of the doodle rows start from the doodle (x_t = (1 - t) doodle + t noise, t in "
                   "[--t-lo, --t-hi]) with the sprite as the target; ref = the doodle goes in through the "
                   "self-conditioning input; both (default) = the doodle rows get sc = doodle and half of them also "
                   "start from it")
    t.add_argument("--t-lo", type=float, default=0.3, help="paired data: lowest start t of an img2img row (default 0.3)")
    t.add_argument("--t-hi", type=float, default=0.9, help="paired data: highest start t of an img2img row (default 0.9)")
    t.add_argument("--p-ref", type=float, default=0.9, help="paired data: share of pair rows that get the doodle "
                   "(default 0.9; the rest train as plain caption -> sprite rows)")
    t.add_argument("--slider-range", default="-1,1", help="with --neg-dir: usable strength range for the metadata "
                   "(default -1,1)")
    add_teacher_args(t)
    c = sub.add_parser("scan", help="validation loss of saved LoRAs at several strengths (finds s*), and untriggered leak")
    c.add_argument("--lora", required=True, type=Path, nargs="+")
    c.add_argument("--data", required=True, help="the run's --data (a folder or hf:OWNER/NAME[@REVISION])")
    add_data_args(c)
    c.add_argument("--trigger", default=None, help="the run's --trigger (default: an hf: dataset's trigger)")
    c.add_argument("--val-frac", type=float, default=0.0)
    c.add_argument("--val-list", default="")
    c.add_argument("--val-max", type=int, default=256)
    c.add_argument("--eval-every", type=int, default=0, help="ignored (lets scan take the run's split flags verbatim)")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--strengths", type=float, nargs="*", default=[0.5, 0.75, 1.0, 1.25, 1.5])
    c.add_argument("--neg-dir", default="", help="slider: the run's --neg-dir; also scores its held-out sprites at each "
                   "strength (give negative strengths too) and reports s_star_neg")
    c.add_argument("--leak-prompts", default="", help="untriggered prompts: base vs LoRA x1.0 pixel difference")
    c.add_argument("--seeds", type=int, default=2, help="seeds per leak prompt")
    c.add_argument("--out", default="", help="append one JSON line per LoRA")
    c.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    add_teacher_args(c, "teacher the LoRAs were trained on")
    s = sub.add_parser("sheet", help="base vs LoRA comparison sheet")
    s.add_argument("--lora", required=True, type=Path, nargs="+", help="one LoRA, or several (rows: each file at each "
                   "strength, e.g. a file and its reduced copies; also writes <out>.json with pixel differences)")
    s.add_argument("--labels", nargs="*", default=[], help="row labels for several --lora files (default: file names)")
    s.add_argument("--prompts", required=True, help="one prompt per line; include some without the trigger. "
                   "hf:OWNER/NAME[@REVISION]: the dataset repo's prompts.txt")
    s.add_argument("--strengths", type=float, nargs="*", default=[0.5, 1.0])
    s.add_argument("--seeds", type=int, default=2)
    s.add_argument("--out", required=True)
    s.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    add_teacher_args(s)
    k = sub.add_parser("leak", help="base drift: flow loss of the teacher vs teacher + LoRA on untriggered sprites")
    k.add_argument("--lora", required=True, type=Path, nargs="+")
    k.add_argument("--data", required=True, help="folder of held-out captioned 32x32 sprites (same layout as train "
                   "--data, or hf:OWNER/NAME[@REVISION] for a dataset's training folder), not in any LoRA's set; "
                   "captions used without a trigger")
    k.add_argument("--n", type=int, default=256, help="use the first N sprites (by file name)")
    k.add_argument("--noise-seed", type=int, default=1234)
    k.add_argument("--out", default="", help="write the results as JSON")
    k.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    add_teacher_args(k, "teacher the LoRAs were trained on")
    rd = sub.add_parser("reduce", help="rank analysis and SVD rank reduction: activation-weighted error per layer, "
                        "then one rank everywhere (--rank N or --target E) or a rank per layer (--per-layer --target E)")
    rd.add_argument("--lora", required=True, type=Path)
    rd.add_argument("--out", type=Path, help="the reduced file (not needed with --report)")
    rd.add_argument("--data", default="", help="the LoRA's own sprites (a train --data folder) for the activation "
                    "capture")
    rd.add_argument("--trigger", default="", help="with --data: the trigger the LoRA was trained with")
    rd.add_argument("--n", type=int, default=64, help="with --data: sprites used (a random --seed draw)")
    rd.add_argument("--prompts", default="", help="prompts the LoRA is meant for: it draws them (strength 1) and those "
                    "drawings are used for the capture (with or instead of --data)")
    rd.add_argument("--seeds", type=int, default=2, help="drawings per --prompts line")
    rd.add_argument("--t", type=float, nargs="+", default=[0.2, 0.5, 0.8], help="noise levels for the capture")
    rd.add_argument("--rank", type=int, nargs="*", default=[], help="one rank for every layer (several values: one "
                    "file each, {} in --out is replaced by the rank)")
    rd.add_argument("--target", type=float, nargs="*", default=[], help="activation-weighted error target (0-1): "
                    "with --per-layer each layer's own error, else the pooled error of one rank everywhere (several "
                    "values: one file each, {} in --out is replaced by the target)")
    rd.add_argument("--per-layer", action="store_true", help="a rank per layer (the file lists them in rank_pattern)")
    rd.add_argument("--floor", type=int, default=4, help="lowest rank any layer gets (default 4)")
    rd.add_argument("--cap", type=int, default=0, help="highest rank any layer gets (default: the file's rank)")
    rd.add_argument("--report", action="store_true", help="print the per-layer error / rank table, write nothing")
    rd.add_argument("--report-json", default="", help="also write the analysis as JSON")
    rd.add_argument("--report-targets", type=float, nargs="*", default=[0.05, 0.1, 0.2],
                    help="targets summarised in the report (uniform rank vs per-layer ranks)")
    rd.add_argument("--seed", type=int, default=0)
    rd.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    add_teacher_args(rd, "teacher the LoRA was trained on")
    sh = sub.add_parser("shared", help="the direction a set of LoRAs has in common (CPU, no model): per layer and "
                        "for the whole delta, the top principal component of the exact deltas (alpha / rank * B @ A, "
                        "rsLoRA-aware) and its share of each LoRA's energy; --probe files are measured against it")
    sh.add_argument("--lora", required=True, type=Path, nargs="+", help="the set (two or more files)")
    sh.add_argument("--labels", nargs="*", default=[], help="one label per --lora file (default: file names)")
    sh.add_argument("--probe", type=Path, nargs="*", default=[], help="files measured against the set's shared "
                    "direction (not part of it; shares are of each probe's energy in the set's layers, a layer it lacks counts as "
                    "zero)")
    sh.add_argument("--probe-labels", nargs="*", default=[])
    sh.add_argument("--out", default="", help="write the results (per layer too) as JSON")
    fs = sub.add_parser("flip-slider", help="swap a slider's two ends (negate every B): +x becomes the old -x")
    fs.add_argument("--lora", required=True, type=Path)
    fs.add_argument("--out", required=True, type=Path)
    fs.add_argument("--range", default="", help="usable strength range of the new file (default: the old range "
                    "mirrored)")
    fs.add_argument("--name", default="", help="new ss_output_name")
    a = p.parse_args(argv)
    if a.cmd == "train" and lora_benchmark.dispatch(a, _sys.modules.get(__name__)):
        return
    if a.cmd == "flip-slider":
        return flip_slider(a)
    if a.cmd == "shared":
        return shared_lora(a)
    use_teacher(a)
    if a.cmd == "reduce" and not a.report and not a.out and (a.rank or a.target):
        raise SystemExit("reduce: give --out (or --report)")
    return {"train": train, "scan": scan, "sheet": sheet, "leak": leak, "reduce": reduce_lora}[a.cmd](a)


if __name__ == "__main__":
    main()
