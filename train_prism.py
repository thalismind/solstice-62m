"""Distil a Solstice Prism text encoder: a small student of the frozen T5Gemma-2b encoder, trained on your captions.

Solstice reads 64 token states of width 2304 and their mean from T5Gemma-2b (2.6B parameters, about 5 GB on a GPU).
A Prism encoder gives nearly the same states from a 60M or 140M model. Re-distil one when your fine-tune uses many
words the released Prism encoders never saw.

    # 1. see what a run needs, without loading any model: strings, disk, time
    python train_prism.py --data my-sprites --out runs/my-prism --dry-run

    # 2. train (60M: the T5Gemma small encoder + a projection head; --size 140m: the base encoder)
    python train_prism.py --data my-sprites --out runs/my-prism --size 60m --compile

    # 2b. or continue from a released Prism encoder, which already knows the Solstice captions
    python train_prism.py --data my-sprites --out runs/my-prism --init prism-60m --steps 20000 --compile

    # 3. continue an interrupted run (weights, optimizer, step)
    python train_prism.py --data my-sprites --out runs/my-prism --size 60m --compile --resume

    # 4. use it: the folder loads like the released Prism encoders
    python generate.py pytorch/d62-1224/student-20-step.safetensors --text-encoder runs/my-prism/prism \\
        --prompt "red potion bottle" --output potion.png

Input. --data is the folder train_model.py reads (32x32 PNGs with captions, or a pack); --captions is a text file
with one caption per line, or a .jsonl with a "caption" per line. Captions are written without the "pixel art,
32px, " prefix; the script adds it.

Teacher states. The teacher never runs during training. Its outputs for every training string are read from a
text cache (solstice_textcache.py): by default <data>/text_cache, the cache train_model.py builds and uses, so
caption strings it already holds are not encoded again. Strings the cache lacks are encoded first and added to it,
then the teacher is unloaded. About 152 KB of disk per string.

What the student sees, per batch (the released recipe): 45% caption strings (full captions, their short forms,
design rows and mirrored forms), 20% word variety (typos, capitals, shortened and shuffled captions, and
dictionary words with --words) and 35% order variants (clauses shuffled, the opening phrase moved, clauses dropped,
"with A, B and C" lists reordered, punctuation changes, composed "X wearing A, holding B" prompts in both orders,
and short "material object" names). All of them are encoded by the teacher, so an odd string still has a true
target. --holdout strings are kept out of training; they and held-out variants are scored at every eval.

Student. google/t5gemma-s-s-prefixlm (60m) or google/t5gemma-b-b-prefixlm (140m) as the body, its embedding table
cut to the tokens your strings use (other tokens read <unk>), and a head to width 2304: a linear layer plus a
GELU branch of width 2048. With --init the student starts from a Prism folder instead; its table grows to cover
new tokens (new rows start from the base encoder's embeddings).

Loss on valid tokens: (1 - cosine) per token + 0.5 x MSE of RMS-normalised states, each dimension divided by its
spread + 0.5 x MSE of the log token RMS + (1 - cosine) of the pooled vector (the masked mean of the student's own
states). AdamW (betas 0.9 / 0.98, weight decay 0.01 on matrices), rates --lr for the head, --body-lr for the body
and --emb-lr for the embedding table, gradient norm clipped to 1, bf16 autocast on CUDA. Schedule: linear
--warmup, flat until --hold, then a cosine down to --floor x the rate at --decay-end of the run.

Outputs in --out: metrics.jsonl (one line per --log-every steps, evals included), state.pt (for --resume),
strings.json (the training and test strings), and prism/ when the run ends: config.json, model.safetensors, the
model code, the tokenizer and a NOTICE, in the layout of the released Prism repositories (--onnx adds
onnx/model.onnx and onnx/model_fp16.onnx). --check-model draws a few sprites with a Solstice model, T5Gemma-2b
above the new encoder, into check.png.

Licence. This script is Apache-2.0, like the rest of this repository. An encoder trained with it is not: it starts
from T5Gemma weights and is trained on T5Gemma outputs, so it is a Model Derivative of Gemma and falls under the
Gemma Terms of Use (ai.google.dev/gemma/terms), as do the tokenizer files copied next to it. Keep it apart from
Apache-2.0 files and pass the Gemma terms on to anyone you give it to.

Dependencies: torch transformers safetensors numpy (pillow for --data folders and --check-model; onnx and
onnxruntime for --onnx). The T5Gemma repositories are gated: accept their terms on Hugging Face and log in first.
"""
import argparse
import collections
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- shared with train_model.py ---------------------------------------------------------------------------
# Caption forms and input folders come from solstice_data.py, the teacher's text cache from solstice_textcache.py.
# Nothing of either is copied here.
# python puts the *real* folder of a symlinked script on sys.path; keep the visible one, so the sibling modules
# resolve inside a Hugging Face cache snapshot (files there are symlinks into blobs/)
import os as _os
import sys as _sys
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import solstice_data as SD
import solstice_textcache as TC
# ----------------------------------------------------------------------------------------------------------

ROOT = Path(__file__).absolute().parent
TEACHER = TC.ENCODER_REPO
SIZES = {"60m": "google/t5gemma-s-s-prefixlm", "140m": "google/t5gemma-b-b-prefixlm"}
STEPS = {"60m": 60000, "140m": 70000}            # the released runs
HEAD_HIDDEN = 2048
PROMPT_TEMPLATE = "pixel art, 32px, {caption}"
# RTX A6000, batch 256 x 64 tokens, bf16: (steps per second, peak GB allocated) without and with --compile
MEASURED = {"60m": {"eager": (5.63, 7.19), "compiled": (17.08, 4.47)},
            "140m": {"eager": (2.60, 15.64), "compiled": (6.11, 10.16)}}
COMPILE_MODES = ["default", "max-autotune-no-cudagraphs", "reduce-overhead", "max-autotune"]


class PrismError(SystemExit):
    """A problem with the inputs or the run, reported as a plain message."""


# --- hooks the tests replace ------------------------------------------------------------------------------
def load_tokenizer():
    """The Gemma tokenizer of the teacher (right padding, no BOS/EOS)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TEACHER)
    tok.padding_side = "right"
    return tok


def load_body(repo):
    """The pretrained T5Gemma encoder a student starts from."""
    from transformers import T5GemmaEncoderModel
    return T5GemmaEncoderModel.from_pretrained(repo, dtype=torch.float32, is_encoder_decoder=False)


def body_from_config(config):
    """An untrained T5Gemma encoder of a Prism folder's config (its weights are loaded afterwards)."""
    from transformers import T5GemmaConfig
    from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoderModel
    tc = T5GemmaConfig(**config)
    tc.is_encoder_decoder = False
    tc._attn_implementation = "eager"
    return T5GemmaEncoderModel(tc)


# --- model ------------------------------------------------------------------------------------------------
class Head(nn.Module):
    """Linear projection to the teacher's width plus a GELU branch, so the output is not confined to a subspace as
    wide as the body. The branch starts at zero."""

    def __init__(self, width, out_dim, hidden=None):
        super().__init__()
        hidden = hidden or HEAD_HIDDEN
        self.lin = nn.Linear(width, out_dim)
        self.up, self.down = nn.Linear(width, hidden), nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, h):
        return self.lin(h) + self.down(F.gelu(self.up(h)))


class Student(nn.Module):
    """A Prism encoder: T5Gemma encoder body, pruned embedding table with an id remap, projection head. Its
    state_dict has the keys of the released model.safetensors (body.*, head.*, remap)."""

    def __init__(self, body, out_dim, head_hidden=None):
        super().__init__()
        self.body = body
        self.body.eval()   # dropout off; gradients still flow
        self.head = Head(self.body.config.encoder.hidden_size, out_dim, head_hidden)

    def train(self, mode=True):
        super().train(mode)
        self.body.eval()
        return self

    def embedding(self):
        return self.body.get_input_embeddings()

    def prune(self, keep, vocab_size, unk=3):
        """Keep only these token ids' embedding rows (sorted, pad 0 first); any other token reads <unk>."""
        old = self.embedding()
        idx = torch.tensor(keep, device=old.weight.device)
        new = nn.Embedding(len(keep), old.embedding_dim, padding_idx=0).to(old.weight.device)
        new.weight.data.copy_(old.weight.data[idx])
        self.body.set_input_embeddings(new)
        remap = torch.full((vocab_size,), keep.index(unk), dtype=torch.long, device=old.weight.device)
        remap[idx] = torch.arange(len(keep), device=old.weight.device)
        self.register_buffer("remap", remap)

    def set_table(self, rows, vocab_size):
        """An empty table of `rows` rows and a zero remap, to load a Prism folder's weights into."""
        old = self.embedding()
        self.body.set_input_embeddings(nn.Embedding(rows, old.embedding_dim, padding_idx=0))
        if hasattr(self, "remap"):
            self.remap = torch.zeros(vocab_size, dtype=torch.long)
        else:
            self.register_buffer("remap", torch.zeros(vocab_size, dtype=torch.long))

    def forward(self, ids, mask):
        if hasattr(self, "remap"):
            ids = self.remap[ids]
        return self.head(self.body(input_ids=ids, attention_mask=mask.long()).last_hidden_state)


def keep_of(remap, unk=3):
    """The sorted token ids of a pruned table, from its remap (ids outside the table share the <unk> row)."""
    remap = remap.cpu()
    keep = sorted(set(torch.nonzero(remap != remap[unk]).flatten().tolist()) | {unk})
    assert remap[torch.tensor(keep)].tolist() == list(range(len(keep))), "remap is not a pruned-table remap"
    return keep


def extend(model, old_keep, new_keep, base_rows, unk=3):
    """Grow the pruned table from old_keep to new_keep (sorted id lists, old inside new): old rows keep their
    trained values, new rows start from `base_rows` (the base encoder's embedding table). Returns the old rows'
    new places."""
    assert set(old_keep) <= set(new_keep)
    old = model.embedding().weight.detach()
    dev = old.device
    nk = torch.tensor(new_keep)
    pos = torch.tensor(np.searchsorted(np.array(new_keep), np.array(old_keep)))
    W = base_rows[nk].to(dev).clone()
    W[pos.to(dev)] = old
    new = nn.Embedding(len(new_keep), old.shape[1], padding_idx=0).to(dev)
    new.weight.data.copy_(W)
    model.body.set_input_embeddings(new)
    remap = torch.full((len(model.remap),), new_keep.index(unk), dtype=torch.long)
    remap[nk] = torch.arange(len(new_keep))
    model.remap = remap.to(dev)
    return pos


def resolve_prism(name):
    """A Prism folder from a folder path, a released alias (prism-60m, prism-140m) or a Hugging Face repo id."""
    if Path(name).is_dir():
        return Path(name)
    import generate as G
    from huggingface_hub import snapshot_download
    repo, revision = G.TEXT_ENCODERS.get(name, (name, None))
    return Path(snapshot_download(repo, revision=revision, allow_patterns=["config.json", "model.safetensors"]))


def load_prism(folder, device="cpu"):
    """(student, config dict, keep) from a Prism folder (config.json + model.safetensors)."""
    from safetensors.torch import load_file
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    if cfg.get("model_type") != "solstice_prism":
        raise PrismError(f"{folder}: not a Solstice Prism folder (config.json model_type is {cfg.get('model_type')!r})")
    model = Student(body_from_config(cfg["t5gemma"]), cfg["out_dim"], cfg["head_hidden"])
    model.set_table(cfg["table_rows"], cfg["vocab_size"])
    model.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
    return model.to(device), cfg, keep_of(model.remap)


def encode(model, ids, mask):
    """Student output as Solstice reads it: (states with padding zeroed, pool = masked mean). bf16 on CUDA."""
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=ids.device.type == "cuda"):
        s = model(ids, mask)
    s = torch.where(mask[..., None], s.float(), 0.0)
    pool = s.sum(1) / mask.sum(1).clamp(min=1)[:, None]
    return s, pool


# --- loss -------------------------------------------------------------------------------------------------
def rms(x):
    return x.pow(2).mean(-1, keepdim=True).add(1e-8).sqrt()


def masked_mean(x, mask, dense=False):
    """x[mask].mean(). dense: the same mean as a masked sum, with no data-dependent shape, so torch.compile keeps
    the loss in one graph (equal up to summation order)."""
    if dense:
        return torch.where(mask, x, 0.0).sum() / mask.sum()
    return x[mask].mean()


def losses(s, spool, t, tpool, mask, sigma, dense=False):
    """The distillation loss on valid tokens. Returns (loss, token cosine term, mse, magnitude, pool)."""
    rs, rt = rms(s), rms(t)
    l_cos = masked_mean(1 - F.cosine_similarity(s, t, dim=-1), mask, dense)
    l_mse = masked_mean((((s / rs) - (t / rt)) / sigma).pow(2).mean(-1), mask, dense)
    l_mag = masked_mean((rs.log() - rt.log()).pow(2).squeeze(-1), mask, dense)
    l_pool = (1 - F.cosine_similarity(spool, tpool, dim=-1)).mean()
    return l_cos + 0.5 * l_mse + 0.5 * l_mag + l_pool, l_cos, l_mse, l_mag, l_pool


def train_loss(model, ids, mask, t, tpool, sigma, dense=False):
    """Student forward + loss: the part of a training step that --compile compiles."""
    s, spool = encode(model, ids, mask)
    return losses(s, spool, t, tpool, mask, sigma, dense)


def make_train_loss(a):
    """train_loss, or its compiled form (dense masked means, compiled once: batches are fixed shape)."""
    if not a.compile:
        return train_loss

    def dense_loss(model, ids, mask, t, tpool, sigma):
        return train_loss(model, ids, mask, t, tpool, sigma, dense=True)
    fn = torch.compile(dense_loss, mode=None if a.compile_mode == "default" else a.compile_mode, dynamic=False)
    if a.compile_mode not in ("reduce-overhead", "max-autotune"):
        return fn
    # CUDA graphs: a garbage-collection pass during graph capture can free compile-time kernels inside the capture
    # and abort it. Collect first and keep the collector off through the first steps' captures.
    calls = [0]

    def guarded(*x, **k):
        calls[0] += 1
        if calls[0] <= 4:
            gc.collect()
            gc.disable()
        elif calls[0] == 5:
            gc.enable()
        return fn(*x, **k)
    return guarded


def use_fused(a, device):
    return device.type == "cuda" if a.fused_adam is None else a.fused_adam


def make_optimizer(model, a, device):
    """AdamW in five groups: head matrices / head vectors (--lr), body matrices / body vectors (--body-lr), and
    the embedding table (--emb-lr, no decay: rows without a gradient stay as they are)."""
    emb = model.embedding().weight
    body = [q for q in model.body.parameters() if q is not emb]
    body_ids = {id(q) for q in body}
    rest = [q for q in model.parameters() if id(q) not in body_ids and q is not emb]
    nd = lambda ps: [q for q in ps if q.ndim < 2]   # noqa: E731  no decay: norms, biases
    dc = lambda ps: [q for q in ps if q.ndim >= 2]  # noqa: E731
    groups = [{"params": dc(rest), "lr": a.lr, "weight_decay": 0.01}, {"params": nd(rest), "lr": a.lr, "weight_decay": 0.0},
              {"params": dc(body), "lr": a.body_lr, "weight_decay": 0.01}, {"params": nd(body), "lr": a.body_lr, "weight_decay": 0.0},
              {"params": [emb], "lr": a.emb_lr, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), **({"fused": True} if use_fused(a, device) else {}))


def load_opt(opt, sd):
    """opt.load_state_dict, keeping this run's fused choice (load_state_dict would take the saved groups' flags)
    and putting `step` where that choice wants it."""
    sd = dict(sd)
    sd["param_groups"] = [{**g, "fused": cur.get("fused"), "foreach": cur.get("foreach")}
                          for g, cur in zip(sd["param_groups"], opt.param_groups)]
    opt.load_state_dict(sd)
    for g in opt.param_groups:
        if not (g.get("fused") or g.get("capturable")):
            for q in g["params"]:
                st = opt.state.get(q, {})
                if torch.is_tensor(st.get("step")) and st["step"].device.type != "cpu":
                    st["step"] = st["step"].cpu()


def lr_factor(step, a):
    """Linear warmup, flat until --hold, cosine to --floor at --decay-end of the run, flat after."""
    start, end = max(a.hold, a.warmup), a.decay_end * a.steps
    if step < a.warmup:
        return (step + 1) / a.warmup
    if step < start:
        return 1.0
    t = min((step - start) / max(end - start, 1), 1.0)
    return a.floor + (1 - a.floor) * 0.5 * (1 + math.cos(math.pi * t))


# --- strings ----------------------------------------------------------------------------------------------
# Training strings beyond the captions themselves. Every generator takes a caption without its prefix and returns
# a new string or None; the teacher encodes whatever comes out.
COLOURS = ("red blue green yellow orange purple pink brown black white grey gold silver teal cyan magenta crimson navy "
           "olive tan cream violet turquoise maroon").split()
MATS = ("iron steel gold golden silver bronze copper wooden stone bone crystal glass leather obsidian jade ruby emerald "
        "ice brass rusty ancient magic enchanted cursed tiny large broken glowing").split()
ROLES = ("knight wizard witch elf dwarf goblin orc skeleton robot pirate ninja samurai viking king queen princess farmer "
         "blacksmith archer mage druid paladin rogue thief monk priest soldier guard hunter merchant chef sailor astronaut "
         "cowboy vampire zombie fairy angel demon ghost bear fox cat dog frog rabbit dragon gnome troll bard alchemist "
         "miner fisherman jester").split()
WEAR = "helmet hat cloak cape robe armour boots crown scarf tunic gloves mask dress hood coat apron vest sash belt backpack".split()
HOLD = ("sword shield staff bow axe spear dagger hammer lantern torch book wand mace flag banner key potion scroll pickaxe "
        "club whip").split() + ["fishing rod"]
KEYS = "qwertyuiopasdfghjklzxcvbnm"
NEAR = {c: (KEYS[max(i - 1, 0)] + KEYS[min(i + 1, len(KEYS) - 1)]) for i, c in enumerate(KEYS)}
VIEW = re.compile(r"^(front|side|back|top|three-quarter|rear|bottom)[ -]?(view)?$|^facing |^pointing |^seen from |view$")
ITEM = re.compile(r"^(?:a|an|the|one|two|three|four|five|six|its|his|her|their|\w+ and)\s")
RE_W = re.compile(r"\bwearing ((?:a|an|two|a pair of) [^,]+?)(?=,|$| and holding| holding| while| with)")
RE_H = re.compile(r"\bholding ((?:a|an|two) [^,]+?)(?=,|$| and wearing| wearing| while| in (?:its|his|her|one|each|both))")
RE_IN = re.compile(r"\b(?:woman|man|figure|knight|wizard|witch|elf|soldier|warrior) in ((?:a|an) [^,]+?)(?=,|$| holding| with| and )")
PAIR_T = [("{s} wearing {a}, holding {b}", "{s} holding {b}, wearing {a}"), ("{s} wearing {a} and holding {b}", "{s} holding {b} and wearing {a}"),
          ("{s} with {a} and {b}", "{s} with {b} and {a}"), ("{s}, wearing {a}, holding {b}", "{s}, holding {b}, wearing {a}"),
          ("{s}, {a}, {b}", "{s}, {b}, {a}"), ("{s} wearing {a}, holding {b}", "holding {b}, wearing {a}, {s}"),
          ("{s} in {a}, holding {b}", "{s} holding {b}, in {a}"), ("{s} wearing {a} , holding {b}", "{s} holding {b} , wearing {a}"),
          ("{s} holding {b}", "{b} held by {s}"), ("{s} wearing {a}", "{s} in {a}")]
PAIR_W = [5, 3, 3, 2, 2, 2, 2, 1, 1, 1]
TAILS = ["", "", "", ", front view", ", side view, facing right", ", side view, facing left", ", standing, front view", ", three-quarter view"]
# shares of the generated strings, from the released run: order variants (280,000 strings) and word variety
# (caption edits 147,000; dictionary prompts 123,000)
VARIANT_SHARE = {"shuffle_head_first": 60, "shuffle_head_moved": 40, "shuffle_view_first": 10, "subset": 30, "list_perm": 40,
                 "punct": 12, "composed": 64, "short_synth": 24}
VARIETY_DICT_SHARE = 0.455
AUG_P = [("typo", 0.28), ("caps", 0.07), ("title", 0.07), ("capital", 0.04), ("short", 0.16), ("short_typo", 0.14),
         ("no_view", 0.09), ("shuffled", 0.08), ("short_caps", 0.04), ("no_commas", 0.03)]


def an(x):
    return ("an " if SD._AN.match(x) else "a ") + x


def plural(x):
    return x.endswith("s")


def unclothed(x):
    """A subject that cannot take "wearing ..." in a composed prompt (solstice_data's caption rules, when loaded)."""
    return SD.rule_marked(x)


class Maker:
    """The string generators, all drawing from one seeded random.Random."""

    def __init__(self, seed):
        self.rnd = random.Random(seed)

    @staticmethod
    def cl(t):
        return [c for c in t.split(", ") if c]

    # -- order and phrase structure
    def head_first(self, t):
        c = self.cl(t)
        if len(c) < 3:
            return None
        rest = c[1:]
        for _ in range(8):
            p = rest[:]
            self.rnd.shuffle(p)
            if p != rest:
                return ", ".join([c[0]] + p)

    def head_moved(self, t):
        c = self.cl(t)
        if len(c) < 2:
            return None
        rest = c[1:]
        self.rnd.shuffle(rest)
        rest.insert(self.rnd.randrange(1, len(rest) + 1), c[0])
        return ", ".join(rest)

    def view_first(self, t):
        c = self.cl(t)
        v = [x for x in c[1:] if VIEW.search(x)]
        if not v or len(c) < 2:
            return None
        o = [x for x in c if x not in v]
        if self.rnd.random() < 0.5:
            self.rnd.shuffle(v)
        return ", ".join(v + o)

    def subset(self, t):
        c = self.cl(t)
        if len(c) < 3:
            return None
        k = self.rnd.randrange(1, len(c) - 1)
        rest = [c[i] for i in sorted(self.rnd.sample(range(1, len(c)), k))]
        if self.rnd.random() < 0.5:
            self.rnd.shuffle(rest)
        if self.rnd.random() < 0.25:   # opening phrase not first
            rest.insert(self.rnd.randrange(1, len(rest) + 1), c[0])
            return ", ".join(rest)
        return ", ".join([c[0]] + rest)

    def parse_list(self, t):
        """"X with A, B and C, pose, view" -> (X, [A, B, C], [pose, view]); None without a list of two or more."""
        c = self.cl(t)
        if not c or " with " not in c[0]:
            return None
        head, first = c[0].split(" with ", 1)
        items, k = [first], 1
        while k < len(c) and ITEM.search(c[k]) and not VIEW.search(c[k]):
            items.append(c[k])
            k += 1
        if " and " in items[-1]:
            x, y = items[-1].rsplit(" and ", 1)
            items[-1:] = [x, y]
        items = [i.strip() for i in items if i.strip()]
        return (head, items, c[k:]) if len(items) >= 2 else None

    def list_perm(self, t):
        p = self.parse_list(t)
        if not p:
            return None
        head, items, rest = p
        for _ in range(8):
            q = items[:]
            self.rnd.shuffle(q)
            if q != items:
                break
        else:
            return None
        k = self.rnd.random()
        join = q[0] if len(q) == 1 else ", ".join(q[:-1]) + " and " + q[-1]
        body = (f"{head} with {join}" if k < 0.6 else f"{head} with " + ", ".join(q) if k < 0.8
                else f"{head}, " + ", ".join("with " + i for i in q))
        if rest and self.rnd.random() < 0.3:
            self.rnd.shuffle(rest)
        return ", ".join([body] + rest)

    def punct(self, t):
        if self.rnd.random() >= 0.5:
            t = self.head_first(t) or t
        k = self.rnd.random()
        if k < 0.4:
            return re.sub(", ", lambda m: " , " if self.rnd.random() < 0.6 else ", ", t)
        if k < 0.6:
            return t.replace(", ", ",")
        if k < 0.8:
            return t + "."
        return re.sub(", ", lambda m: " and " if self.rnd.random() < 0.4 else ", ", t)

    def composed(self, subjects, worn, held):
        """Both orders of one composed prompt."""
        s, x, y = self.rnd.choice(subjects), self.rnd.choice(worn), self.rnd.choice(held)
        p, q = self.rnd.choices(PAIR_T, PAIR_W)[0]
        if self.rnd.random() < 0.3 and not plural(s.split()[-1]):
            s = an(s)
        tail = self.rnd.choice(TAILS)
        return p.format(s=s, a=x, b=y) + tail, q.format(s=s, a=x, b=y) + tail

    def short_synth(self, objects):
        o, k = self.rnd.choice(objects), self.rnd.random()
        m = self.rnd.choice(MATS if self.rnd.random() < 0.6 else COLOURS)
        if k < 0.45:
            return f"{m} {o}"
        if k < 0.7:
            return o if plural(o) else an(f"{m} {o}")
        if k < 0.85:
            return o if plural(o) else an(o)
        return f"{self.rnd.choice(COLOURS)} {m} {o}" if k < 0.93 else f"{o}, {m}"

    # -- word variety
    def typo_word(self, w):
        if len(w) < 4 or not w.isalpha():
            return w
        i, k = self.rnd.randrange(1, len(w) - 1), self.rnd.random()
        if k < 0.3:
            return w[:i] + w[i + 1] + w[i] + w[i + 2:]            # swap
        if k < 0.55:
            return w[:i] + w[i + 1:]                               # drop
        if k < 0.75:
            return w[:i] + w[i] + w[i:]                            # double
        return w[:i] + self.rnd.choice(NEAR.get(w[i].lower(), "e")) + w[i + 1:]   # neighbouring key

    def typo(self, text, k=None):
        ws = text.split(" ")
        idx = [i for i, w in enumerate(ws) if len(w.strip(",")) >= 4 and w.strip(",").isalpha()]
        for i in self.rnd.sample(idx, min(len(idx), k or self.rnd.choice([1, 1, 2]))):
            core = ws[i].strip(",")
            ws[i] = ws[i].replace(core, self.typo_word(core))
        return " ".join(ws)

    def short(self, text):
        c = [x.strip() for x in text.split(",") if x.strip()][0]
        return c if self.rnd.random() < 0.6 else ("an " if c[0] in "aeiou" else "a ") + c

    def augment(self, text):
        """(kind, edited caption): one edit drawn with the shares of AUG_P."""
        c = [x.strip() for x in text.split(",") if x.strip()]
        r, acc, kind = self.rnd.random(), 0, "typo"
        for name, p in AUG_P:
            acc += p
            if r < acc:
                kind = name
                break
        if kind == "typo":
            return kind, self.typo(text)
        if kind == "caps":
            return kind, text.upper()
        if kind == "title":
            return kind, text.title()
        if kind == "capital":
            return kind, text[0].upper() + text[1:]
        if kind == "short":
            return kind, self.short(text)
        if kind == "short_typo":
            return kind, self.typo(self.short(text), 1)
        if kind == "no_view":
            keep = [x for x in c if not VIEW.search(x)]
            return kind, ", ".join(keep) if keep else text
        if kind == "shuffled":
            if len(c) < 3:
                return kind, ", ".join(reversed(c))
            rest = c[1:]
            self.rnd.shuffle(rest)
            return kind, ", ".join([c[0]] + rest)
        if kind == "short_caps":
            return kind, self.short(text).upper()
        return kind, text.replace(",", "")

    def word_prompt(self, w, pool):
        w2, c = self.rnd.choice(pool), self.rnd.choice(COLOURS)
        art = "an " if w[0] in "aeiou" else "a "
        pats = [("word", w), ("word", w), ("a_word", art + w), ("colour_word", f"{c} {w}"), ("word_icon", f"{w} icon"),
                ("word_of_word", f"{w} of {w2}"), ("word_with_word", f"{w} with a {w2}"), ("two_words", f"{w} {w2}"),
                ("the_word", f"the {w}"), ("word_caps", w.upper()), ("word_title", w.title()), ("word_typo", self.typo_word(w)),
                ("colour_word_view", f"{c} {w}, front view"), ("holding", f"a {w} holding a {w2}")]
        return self.rnd.choice(pats)


def read_words(path):
    """Lower-case words of 3 to 14 letters from a word list (one per line), sorted."""
    try:
        lines = open(path, encoding="utf-8", errors="ignore").read().split("\n")
    except OSError as e:
        raise PrismError(f"--words {path}: {e}")
    return sorted({w.strip() for w in lines if re.fullmatch(r"[a-z]{3,14}", w.strip())})


def build_strings(captions, main, held, a, words=(), log=print):
    """The strings of a run beyond the caption cache.

    captions: [(native size, caption)] unique full captions; main: every templated caption string (the caption
    source); held: the templated strings kept out of training. Returns {"variety": [...], "variants": [...],
    "tests": [{"group", "text"}], "kinds": {kind: count}}; all strings are templated and none of the training
    strings is a caption string, a test string or a duplicate."""
    mk = Maker(a.seed)
    rnd = mk.rnd
    tpl = lambda px, text: SD.size_template(px) + text   # noqa: E731
    train_caps = [(px, t) for px, t in captions if tpl(px, t) not in held]
    hold_caps = [(px, t) for px, t in captions if tpl(px, t) in held]
    n_main = max(len(main) - len(held), 1)
    n_variety = a.variety if a.variety >= 0 else int(round(0.31 * n_main))
    n_variants = a.variants if a.variants >= 0 else int(round(0.32 * n_main))
    words = list(words)
    rnd.shuffle(words)
    n_test_words = min(3000, len(words) // 10)
    test_words, train_words = words[:n_test_words], words[n_test_words:]

    # phrase banks for composed prompts, cut from the training captions plus small word lists
    cnt_s, cnt_w, cnt_h, cnt_obj = (collections.Counter() for _ in range(4))
    for px, t in train_caps:
        h, tail, _ = SD.short_captions(t)
        for m in RE_W.findall(t) + RE_IN.findall(t):
            if len(m.split()) <= 7:
                cnt_w[m] += 1
        hs = RE_H.findall(t)
        for m in hs:
            if len(m.split()) <= 7:
                cnt_h[m] += 1
        if h and (hs or " wearing " in t) and 1 <= len(h.split()) <= 4 and not unclothed(h):
            cnt_s[h] += 1
        if tail and len(tail.split()) <= 2 and not SD.rule_subject(tail) and not unclothed(tail) and tail.replace(" ", "").replace("-", "").isalpha():
            cnt_obj[tail] += 1
    subjects = [s for s, n in cnt_s.most_common(3000)] + ROLES + [f"{c} {r}" for r in ROLES for c in rnd.sample(COLOURS, 2)]
    worn = [w for w, n in cnt_w.most_common(4000)]
    for g in WEAR:
        for _ in range(40):
            x = f"{rnd.choice(COLOURS + MATS)} {g}"
            worn.append(x if plural(x) else an(x))
    held_items = [w for w, n in cnt_h.most_common(6000)] + [an(f"{rnd.choice(COLOURS + MATS)} {g}") for g in HOLD for _ in range(40)]
    objects = [o for o, n in cnt_obj.most_common() if n >= 3] + WEAR + HOLD
    banks = []
    for b in (subjects, worn, held_items, objects):
        b = sorted(set(b))
        rnd.shuffle(b)
        k = max(int(len(b) * 0.1), 20)
        banks.append((b[k:], b[:k]))                       # (training parts, parts kept for the test prompts)
    (subj_tr, subj_te), (wear_tr, wear_te), (hold_tr, hold_te), (obj_tr, obj_te) = banks

    # test prompts first, so the training strings stay disjoint from them
    tests = []
    base = [c for c in hold_caps if len(mk.cl(c[1])) >= 3]
    rnd.shuffle(base)
    for px, t in base[:800]:
        tests.append({"group": "order/base", "text": tpl(px, t)})
        for g, fn in (("order/head-first", mk.head_first), ("order/head-moved", mk.head_moved), ("order/list", mk.list_perm),
                      ("order/subset", mk.subset)):
            v = fn(t)
            if v and v != t:
                tests.append({"group": g, "text": tpl(px, v)})
    if n_variants:
        n_test = min(600, max(40, n_variants // 16))       # 600 pairs and 400 short names in the released run
        for _ in range(n_test):
            x, y = mk.composed(subj_te, wear_te, hold_te)
            tests.append({"group": "composed/a", "text": tpl(32, x)})
            tests.append({"group": "composed/b", "text": tpl(32, y)})
        for t in sorted({mk.short_synth(obj_te) for _ in range(n_test)})[:400]:
            tests.append({"group": "short/unseen-object", "text": tpl(32, t)})
    if n_variety:
        for px, text in rnd.sample(hold_caps, min(220, len(hold_caps))):
            kind, t = mk.augment(text)
            g = "typo" if "typo" in kind else "case" if kind in ("caps", "title", "capital", "short_caps") else "reworded"
            tests.append({"group": "variety/" + g, "text": tpl(px, t)})
        for w in test_words[:260]:
            tests.append({"group": "variety/words", "text": tpl(32, mk.word_prompt(w, test_words)[1])})
    main_set = set(main)
    seen_t, uniq = set(), []
    for t in tests:                                        # a test string is never a caption string or a repeat
        if t["text"] not in main_set and t["text"] not in seen_t:
            seen_t.add(t["text"])
            uniq.append(t)
    tests = uniq
    test_strings = seen_t

    kinds = collections.Counter()
    seen = set()

    def add(out, kind, px, text):
        s = tpl(px, text)
        if not text or len(text) < 2 or s in main_set or s in test_strings or s in seen:
            return False
        seen.add(s)
        out.append(s)
        kinds[kind] += 1
        return True

    variety = []
    n_dict = min(int(round(n_variety * VARIETY_DICT_SHARE)), 2 * len(train_words)) if train_words else 0
    n_caps = n_variety - n_dict
    if train_caps and n_caps:
        tries = 0
        while len(variety) < n_caps and tries < 6 * n_caps + 100:
            px, text = train_caps[rnd.randrange(len(train_caps))]
            kind, t = mk.augment(text)
            add(variety, "caption_" + kind, px, t)
            tries += 1
    got = 0
    for w in train_words:
        for _ in range(2):
            if got >= n_dict:
                break
            kind, t = mk.word_prompt(w, train_words)
            got += add(variety, "dict_" + kind, 32, t)
    rnd.shuffle(variety)

    variants = []
    total = sum(VARIANT_SHARE.values())
    gens = {"shuffle_head_first": mk.head_first, "shuffle_head_moved": mk.head_moved, "shuffle_view_first": mk.view_first,
            "subset": mk.subset, "list_perm": mk.list_perm, "punct": mk.punct}
    for kind, fn in gens.items():
        quota, got = int(round(n_variants * VARIANT_SHARE[kind] / total)), 0
        for _ in range(3):                                 # a few passes: each pass gives new random orders
            if got >= quota or not train_caps:
                break
            for px, t in rnd.sample(train_caps, len(train_caps)):
                v = fn(t)
                if v and v != t and add(variants, kind, px, v):
                    got += 1
                    if got >= quota:
                        break
    quota, got, tries = int(round(n_variants * VARIANT_SHARE["composed"] / total)) // 2, 0, 0
    while got < quota and tries < 4 * quota + 100:         # both orders of every composed prompt
        x, y = mk.composed(subj_tr, wear_tr, hold_tr)
        px = 16 if rnd.random() < 0.08 else 32
        p, q = add(variants, "composed", px, x), add(variants, "composed", px, y)
        got += p and q
        tries += 1
    quota, got = int(round(n_variants * VARIANT_SHARE["short_synth"] / total)), 0
    for _ in range(16 * quota + 100):
        if got >= quota:
            break
        got += add(variants, "short_synth", 32, mk.short_synth(obj_tr))
    rnd.shuffle(variants)
    return {"variety": variety, "variants": variants, "tests": tests, "kinds": dict(sorted(kinds.items()))}


# --- input ------------------------------------------------------------------------------------------------
def read_captions(a):
    """Records (row, cell, native) from --data (the folder or pack train_model.py reads) or --captions."""
    if bool(a.data) == bool(a.captions):
        raise PrismError("give the captions with --data FOLDER or with --captions FILE (one of them)")
    if a.data:
        if SD.is_pack(a.data):
            return SD.read_records(a.data)
        return SD.read_sprite_folder(a.data)[0]
    p = Path(a.captions)
    if not p.is_file():
        raise PrismError(f"--captions {p}: no such file")
    recs = []
    for k, line in enumerate(open(p, encoding="utf-8"), 1):
        line = line.strip()
        if not line:
            continue
        if p.suffix == ".jsonl":
            try:
                d = json.loads(line)
                text = d["caption"].strip()
            except (ValueError, KeyError, TypeError, AttributeError):
                raise PrismError(f'{p} line {k}: expected a JSON object with a "caption"')
            recs.append({"row": (d.get("row") or "").strip(), "cell": text, "native": int(d.get("native", 32))})
        else:
            recs.append({"row": "", "cell": line, "native": 32})
    recs = [r for r in recs if r["cell"]]
    if not recs:
        raise PrismError(f"{p}: no captions")
    prefixed = sum(r["cell"].lower().startswith("pixel art,") for r in recs)
    if prefixed > len(recs) // 2:
        raise PrismError(f'{p}: {prefixed} of {len(recs)} captions start with "pixel art,": write captions without the '
                         'prefix ("red potion bottle"); the script adds "pixel art, 32px, " itself')
    return recs


def plan_strings(a, log=print):
    """Every string of the run: {"captions", "holdout", "variety", "variants", "tests", "kinds"}. Read back from
    <out>/strings.json when it exists (so a resumed run trains on exactly the same strings), else built and saved."""
    out = Path(a.out)
    key = {"seed": a.seed, "holdout": a.holdout, "variety": a.variety, "variants": a.variants, "words": str(a.words or "")}
    f = out / "strings.json"
    records = read_captions(a)
    main = SD.all_strings(records, template=True)[1:]      # without "", the unconditional prompt
    if f.exists():
        plan = json.loads(f.read_text())
        if plan["key"] == key and plan["captions"] == main:
            return plan
        if a.resume:
            raise PrismError(f"{f} was made from other captions or other --seed / --holdout / --variety / --variants / "
                             "--words: resume with the first run's inputs, or start a new --out")
    if len(main) < 20:
        raise PrismError(f"only {len(main)} caption strings: too few to distil from")
    n_hold = min(a.holdout, max(len(main) // 20, 1))
    perm = np.random.default_rng(0).permutation(len(main))
    held = [main[i] for i in np.sort(perm[:n_hold])]
    captions = list(dict.fromkeys((int(r.get("native", 32)), SD.prompt(r.get("row"), r.get("cell"))) for r in records))
    words = read_words(a.words) if a.words else []
    plan = {"key": key, "captions": main, "holdout": held, **build_strings(captions, main, set(held), a, words, log)}
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(f) + ".tmp")
        tmp.write_text(json.dumps(plan))
        os.replace(tmp, f)
    return plan


def tokenize(tok, strings, length):
    """Token ids [n, length] int32, right-padded with 0."""
    ids = np.zeros((len(strings), length), np.int32)
    for s in range(0, len(strings), 20000):
        ids[s:s + 20000] = tok(strings[s:s + 20000], padding="max_length", max_length=length, truncation=True,
                               return_tensors="np")["input_ids"]
    return ids


# --- data -------------------------------------------------------------------------------------------------
class Reader:
    """Rows of a text cache with their token ids: read(rows) -> (ids int64, int8 states, scale, pool). The cache is
    opened on first use, in whichever process reads (the loader's workers)."""

    def __init__(self, folder, ids):
        self.folder, self.ids, self.text = str(folder), ids, None

    def __getstate__(self):   # a loader worker opens its own memory maps
        return {**self.__dict__, "text": None}

    def read(self, r):
        if self.text is None:
            self.text = TC.TextCache(self.folder)
        r = np.asarray(r, np.int64)
        return (torch.from_numpy(self.ids[r].astype(np.int64)), self.text.tok[r], self.text.scale[r].float(), self.text.pool[r].float())


class Batches(torch.utils.data.Dataset):
    """One item = one whole batch: a fixed number of rows from each source (the caption rows first), drawn without
    replacement from a generator seeded by the step, so batch i is the same whatever step the loader starts from."""

    def __init__(self, reader, sources, steps, seed, first=0):
        self.reader, self.sources, self.steps, self.seed, self.first = reader, sources, steps, seed, first

    def __len__(self):
        return self.steps - self.first

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 1_000_003 + i + self.first)
        parts = [self.reader.read(np.sort(rng.choice(rows, k, replace=len(rows) < k))) for rows, k in self.sources if k]
        return tuple(torch.cat(x) for x in zip(*parts))


def batch_split(batch, fractions):
    """Rows per batch for (captions, extra sources...): each extra source gets round(batch x fraction), the
    captions the rest."""
    extra = [int(round(batch * f)) for f in fractions]
    return [batch - sum(extra)] + extra


def to_dev(b, device):
    ids, tok, sc, pool = [x.to(device, non_blocking=True) for x in b]
    return ids, ids != 0, tok.float() * sc[..., None], pool


def eval_set(reader, rows):
    ids, tok, sc, pool = reader.read(rows)
    return ids, ids != 0, (tok.float() * sc[..., None]).half(), pool


@torch.no_grad()
def evaluate(model, sets, device, batch=256):
    """Per set: token cosine against the teacher (mean over prompts of the mean over a prompt's tokens; its minimum
    and 5th percentile), cosine of the pooled vector, and the relative state error |student - teacher| / |teacher|
    over valid tokens."""
    model.eval()
    out = {}
    for name, (ids, mask, t, pool) in sets.items():
        tc, pc, num, den = [], [], 0.0, 0.0
        for k in range(0, len(ids), batch):
            i, m, tt, pp = [x[k:k + batch].to(device) for x in (ids, mask, t, pool)]
            tt = tt.float()
            s, sp = encode(model, i, m)
            c = F.cosine_similarity(s, tt, dim=-1)
            tc += (torch.where(m, c, 0.0).sum(1) / m.sum(1).clamp(min=1)).tolist()
            pc += F.cosine_similarity(sp, pp.float(), dim=-1).tolist()
            num += (s - tt).pow(2).sum().item()
            den += tt.pow(2).sum().item()
        out[name] = {"token_cos": round(float(np.mean(tc)), 4), "token_cos_min": round(float(np.min(tc)), 4),
                     "token_cos_p5": round(float(np.percentile(tc, 5)), 4), "pool_cos": round(float(np.mean(pc)), 4),
                     "state_err": round(math.sqrt(num / max(den, 1e-12)), 4), "n": len(tc)}
    model.train()
    return out


def state_spread(reader, rows, device):
    """Per-dimension spread of the RMS-normalised teacher states over up to 2,000 training rows, for the MSE term."""
    rows = np.asarray(rows)
    ids, mask, t, _ = to_dev(reader.read(rows[:: max(len(rows) // 2000, 1)][:2000]), device)
    v = (t / rms(t))[mask]
    sd = v.std(0)
    return sd.clamp(min=0.1 * sd.median())


# --- training ---------------------------------------------------------------------------------------------
def save_atomic(obj, path):
    torch.save(obj, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def fmt_time(seconds):
    m = int(seconds // 60)
    return f"{m // 60}h{m % 60:02d}m" if m >= 60 else f"{m}m{int(seconds % 60):02d}s"


def fit(a, model, keep, reader, sources, sets, sigma, device, state=None, log=print):
    """The training loop. sources: [(rows, rows per batch)], the caption rows first; sets: evaluation sets
    {name: (ids, mask, teacher states, pool)}; state: a loaded state.pt to continue from. Returns the last eval."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    opt = make_optimizer(model, a, device)
    step_loss = make_train_loss(a)
    peaks = [g["lr"] for g in opt.param_groups]
    first = 0
    if state is not None:
        load_opt(opt, state["opt"])
        first = state["step"]
        log(f"resumed at step {first}")
    ds = Batches(reader, sources, a.steps, a.seed, first)
    workers = a.workers if len(ds) else 0
    loader = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda",
                                         prefetch_factor=4 if workers else None)
    metrics = open(out / "metrics.jsonl", "a")

    def write(row):
        metrics.write(json.dumps(row) + "\n")
        metrics.flush()

    def show(ev):
        for name, e in ev.items():
            log(f"    {name:22s} token cosine {e['token_cos']:.4f} (5th pct {e['token_cos_p5']:.4f})  pooled cosine "
                f"{e['pool_cos']:.4f}  state error {e['state_err']:.4f}  n {e['n']}")

    last_eval = None
    if first == 0 and not a.no_first_eval:
        last_eval = evaluate(model, sets, device)
        log("  eval at step 0 (before training)")
        show(last_eval)
        write({"step": 0, "eval": last_eval})
    model.train()
    acc, n_acc, t0, t_log, bad = {}, 0, time.time(), time.time(), False
    for step, b in enumerate(loader, start=first):
        ids, mask, t, tpool = to_dev(b, device)
        f = lr_factor(step, a)
        for g, pk in zip(opt.param_groups, peaks):
            g["lr"] = pk * f
        loss, l_cos, l_mse, l_mag, l_pool = step_loss(model, ids, mask, t, tpool, sigma)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for k, x in (("loss", loss), ("cos", l_cos), ("mse", l_mse), ("mag", l_mag), ("pool", l_pool), ("clipped", (gn > 1.0).float())):
            acc[k] = acc.get(k, 0.0) + x.detach()
        n_acc += 1
        done = step + 1
        at_eval = done % a.eval_every == 0 or done == a.steps
        if done % a.log_every == 0 or at_eval:
            row = {"step": done, **{k: round(float(x) / n_acc, 4) for k, x in acc.items()}}
            if not all(math.isfinite(v) for v in row.values()):
                bad = True
                break
            now = time.time()
            rate = (done - first) / (now - t0)
            row.update(lr_factor=round(f, 4), it_s=round(rate, 2), eta_min=round((a.steps - done) / rate / 60, 1))
            if device.type == "cuda":
                row["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            log(f"step {done}/{a.steps}  loss {row['loss']:.4f} (cos {row['cos']:.4f} mse {row['mse']:.4f} mag {row['mag']:.4f} "
                f"pool {row['pool']:.4f})  rate x{f:.2f}  {rate:.2f} it/s  left {fmt_time((a.steps - done) / rate)}")
            acc, n_acc, t_log = {}, 0, now
            if at_eval:
                last_eval = row["eval"] = evaluate(model, sets, device)
                show(last_eval)
                sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                save_atomic({"model": sd, "opt": opt.state_dict(), "step": done, "keep": keep, "eval": last_eval}, out / "state.pt")
            write(row)
    metrics.close()
    if bad:
        raise PrismError(f"the loss became NaN or infinite near step {step + 1}; nothing was saved after the last eval. "
                         f"Continue from {out / 'state.pt'} with --resume and lower rates (--lr, --body-lr, --emb-lr), "
                         "or check the captions for very odd strings")
    return last_eval


# --- export -----------------------------------------------------------------------------------------------
CONFIG_PY = '''"""Configuration for Solstice Prism, the text encoder for Solstice: a small student of the T5Gemma-2b encoder.

A Gemma Model Derivative: see NOTICE in this folder."""
from transformers import PretrainedConfig


class SolsticePrismConfig(PretrainedConfig):
    """
    t5gemma:         the T5Gemma config of the student's body (google/t5gemma-s-s-prefixlm), as a dict
    vocab_size:      Gemma tokenizer size; the remap table takes any id below it
    table_rows:      rows kept in the pruned embedding table; ids outside it read <unk>
    out_dim:         width of the teacher's states (T5Gemma-2b encoder: 2304)
    head_hidden:     hidden width of the projection head's MLP branch
    max_tokens:      token positions Solstice reads (right padding to this length, truncation beyond it)
    prompt_template: how Solstice wraps a caption before tokenizing; the empty unconditional prompt is not wrapped
    """

    model_type = "solstice_prism"

    def __init__(self, t5gemma=None, vocab_size=256000, table_rows=57437, out_dim=2304, head_hidden=2048,
                 max_tokens=64, prompt_template="pixel art, 32px, {caption}", **kwargs):
        self.t5gemma = t5gemma or {}
        self.vocab_size = vocab_size
        self.table_rows = table_rows
        self.out_dim = out_dim
        self.head_hidden = head_hidden
        self.max_tokens = max_tokens
        self.prompt_template = prompt_template
        super().__init__(**kwargs)
'''

MODEL_PY = '''"""Solstice Prism: a small student of the T5Gemma-2b encoder, for Solstice's text conditioning.

    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("path/to/this/folder")
    model = AutoModel.from_pretrained("path/to/this/folder", trust_remote_code=True)
    out = model.encode(["green slime with a blue wizard hat"], tok)   # .tokens [B, 64, 2304], .pool [B, 2304]

The output follows the T5Gemma-2b encoder as Solstice uses it: padding positions zeroed, pool = masked mean.
A Gemma Model Derivative: see NOTICE in this folder."""
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, T5GemmaConfig
from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoderModel
from transformers.utils import ModelOutput

try:
    from .configuration_solstice_prism import SolsticePrismConfig
except ImportError:  # loaded as a plain module
    from configuration_solstice_prism import SolsticePrismConfig


@dataclass
class SolsticePrismOutput(ModelOutput):
    tokens: Optional[torch.FloatTensor] = None   # [B, L, out_dim], padding positions zero
    pool: Optional[torch.FloatTensor] = None     # [B, out_dim], mean over attended positions


class Head(nn.Module):
    """Linear projection to the teacher's width plus a GELU MLP branch."""

    def __init__(self, width, out_dim, hidden):
        super().__init__()
        self.lin = nn.Linear(width, out_dim)
        self.up, self.down = nn.Linear(width, hidden), nn.Linear(hidden, out_dim)

    def forward(self, h):
        return self.lin(h) + self.down(F.gelu(self.up(h)))


class SolsticePrism(PreTrainedModel):
    config_class = SolsticePrismConfig
    base_model_prefix = "solstice_prism"
    main_input_name = "input_ids"

    def __init__(self, config: SolsticePrismConfig):
        super().__init__(config)
        tc = T5GemmaConfig(**config.t5gemma)
        tc.is_encoder_decoder = False
        tc._attn_implementation = "eager"     # T5Gemma's encoder supports eager attention only (transformers 5.x)
        self.body = T5GemmaEncoderModel(tc)
        width = tc.encoder.hidden_size
        self.body.set_input_embeddings(nn.Embedding(config.table_rows, width, padding_idx=0))
        self.head = Head(width, config.out_dim, config.head_hidden)
        # Gemma id -> row of the pruned table; ids outside the table map to the <unk> row
        self.register_buffer("remap", torch.zeros(config.vocab_size, dtype=torch.long))
        self.post_init()

    def forward(self, input_ids, attention_mask=None, **kwargs) -> SolsticePrismOutput:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        m = attention_mask.bool()
        h = self.body(input_ids=self.remap[input_ids], attention_mask=attention_mask.long()).last_hidden_state
        h = self.head(h).float() * m[..., None].float()
        pool = h.sum(1) / m.sum(1, keepdim=True).clamp(min=1).float()
        return SolsticePrismOutput(tokens=h, pool=pool)

    @torch.no_grad()
    def encode(self, captions, tokenizer, template=True):
        """Captions -> Solstice conditioning. Wraps non-empty captions in the prompt template, as Solstice does;
        the empty string is the unconditional prompt (all-zero mask, zero output)."""
        texts = [self.config.prompt_template.format(caption=c) if (template and c) else c for c in captions]
        tokenizer.padding_side = "right"
        b = tokenizer(texts, padding="max_length", max_length=self.config.max_tokens, truncation=True,
                      return_tensors="pt").to(self.device)
        return self(b["input_ids"], b["attention_mask"])
'''

NOTICE = """Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms

This folder contains a Solstice Prism text encoder, a Model Derivative of Gemma: a text encoder initialised from
{base} and trained by distillation on the outputs of the {teacher} encoder. The weights were
modified from the originals (pruned vocabulary table, retrained layers, added projection head). The tokenizer files
are Gemma's, unmodified.

Use of this model is subject to the use restrictions in the Gemma Prohibited Use Policy
(ai.google.dev/gemma/prohibited_use_policy), which are incorporated by reference into the Gemma Terms of Use. Anyone
you distribute this model to must be given a copy of the Gemma Terms of Use and is bound by the same restrictions.
"""


def _prism_classes(folder):
    """(SolsticePrismConfig, SolsticePrism) from the model code written into `folder`."""
    import importlib
    for name in ("configuration_solstice_prism", "modeling_solstice_prism"):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(folder))
    bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True   # no __pycache__ in the folder
    try:
        c = importlib.import_module("configuration_solstice_prism")
        m = importlib.import_module("modeling_solstice_prism")
    finally:
        sys.path.remove(str(folder))
        sys.dont_write_bytecode = bytecode
    return c.SolsticePrismConfig, m.SolsticePrism


class OnnxGraph(nn.Module):
    """Student + the output contract: zero the padding, masked-mean pool."""

    def __init__(self, s):
        super().__init__()
        self.s = s

    def forward(self, input_ids, attention_mask):
        m = attention_mask.bool()
        h = self.s(input_ids, m).float()
        h = h * m[..., None].float()
        pool = h.sum(1) / m.sum(1, keepdim=True).clamp(min=1).float()
        return h, pool


def export_onnx(student, folder, sample_ids, log=print):
    """onnx/model.onnx (fp32) and onnx/model_fp16.onnx (fp16 weights and compute, fp32 inputs and outputs), as the
    released Prism repositories ship them: inputs input_ids / attention_mask int64 [B, L], outputs tokens
    [B, L, D] and pool [B, D]. Both are checked against PyTorch on `sample_ids`."""
    try:
        import onnx
        import onnxruntime as ort
        from onnxruntime.transformers.float16 import convert_float_to_float16
    except ImportError as e:
        raise PrismError(f"--onnx needs the onnx and onnxruntime packages ({e})")
    import solstice_metadata as SM
    folder = Path(folder) / "onnx"
    folder.mkdir(parents=True, exist_ok=True)
    g = OnnxGraph(student).eval()
    for mod in g.modules():                                # eager attention exports cleanly
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            mod.config._attn_implementation = "eager"
    L = sample_ids.shape[1]
    ex_ids = torch.zeros(2, L, dtype=torch.long)
    ex_ids[0, :5] = sample_ids[0, :5]
    ex_mask = (ex_ids != 0).long()
    ex_mask[0, :5] = 1
    fp32 = folder / "model.onnx"
    import warnings
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # tracer notes about constants; the result is checked below
        torch.onnx.export(g, (ex_ids, ex_mask), str(fp32), input_names=["input_ids", "attention_mask"], output_names=["tokens", "pool"],
                          dynamic_axes={"input_ids": {0: "batch"}, "attention_mask": {0: "batch"}, "tokens": {0: "batch"}, "pool": {0: "batch"}},
                          opset_version=18, dynamo=False)
    mdl = onnx.load(str(fp32))
    onnx.checker.check_model(mdl)
    if any(i.data_location == onnx.TensorProto.EXTERNAL for i in mdl.graph.initializer):   # keep one self-contained file
        onnx.save_model(mdl, str(fp32), save_as_external_data=False)
    SM.strip_onnx(fp32)                                    # no export-machine paths in the file
    onnx.save_model(convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True, disable_shape_infer=False),
                    str(folder / "model_fp16.onnx"))
    ids = sample_ids.long()
    mask = (ids != 0).long()
    with torch.no_grad():
        ref_t, ref_p = g(ids, mask)
    rep = {}
    for f in ("model.onnx", "model_fp16.onnx"):
        s = ort.InferenceSession(str(folder / f), providers=["CPUExecutionProvider"])
        tk, pl = s.run(None, {"input_ids": ids.numpy(), "attention_mask": mask.numpy()})
        cos = F.cosine_similarity(torch.from_numpy(pl), ref_p, dim=-1).min().item()
        rep[f] = {"worst_pool_cos": round(cos, 6), "max_abs_diff": float(np.abs(tk - ref_t.numpy()).max()),
                  "mb": round((folder / f).stat().st_size / 1e6, 1)}
        log(f"  onnx/{f}: {rep[f]['mb']} MB, worst pooled cosine against PyTorch {cos:.6f}, largest state difference {rep[f]['max_abs_diff']:.2e}")
        if cos < 0.9999:
            raise PrismError(f"onnx/{f} does not match the PyTorch encoder (pooled cosine {cos:.6f})")
    return rep


def export(student, keep, folder, tok, a, base, step, evals=None, sample_ids=None, log=print):
    """Write the encoder as a Prism folder: config.json, model.safetensors, the model code, the tokenizer and a
    NOTICE (and onnx/ with --onnx). The folder is then reloaded the way generate.py loads it and compared with the
    student."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "configuration_solstice_prism.py").write_text(CONFIG_PY)
    (folder / "modeling_solstice_prism.py").write_text(MODEL_PY)
    Config, Model = _prism_classes(folder)
    student = student.to("cpu").eval().float()
    cfg = Config(t5gemma=student.body.config.to_dict(), vocab_size=len(student.remap), table_rows=len(keep),
                 out_dim=student.head.lin.out_features, head_hidden=student.head.up.out_features,
                 max_tokens=a.tokens, prompt_template=PROMPT_TEMPLATE, architectures=["SolsticePrism"],
                 auto_map={"AutoConfig": "configuration_solstice_prism.SolsticePrismConfig",
                           "AutoModel": "modeling_solstice_prism.SolsticePrism"})
    model = Model(cfg).eval()
    model.load_state_dict(student.state_dict(), strict=True)
    model.save_pretrained(folder, safe_serialization=True)
    cj = json.loads((folder / "config.json").read_text())
    cj.update(dtype="float32", train_step=int(step), teacher=f"{TEACHER} (encoder)", base_model=base)
    if evals:
        cj["eval"] = {k: {m: v[m] for m in ("token_cos", "pool_cos", "state_err", "n")} for k, v in evals.items()}
    (folder / "config.json").write_text(json.dumps(cj, indent=2) + "\n")
    (folder / "NOTICE").write_text(NOTICE.format(base=base, teacher=TEACHER))
    if hasattr(tok, "save_pretrained"):
        load_tokenizer().save_pretrained(folder)           # a fresh copy: no padding or truncation state in the files
        f = folder / "tokenizer_config.json"
        if f.exists():                                     # as in the released folders: the length Solstice reads, no load-time flags
            tc = {k: v for k, v in json.loads(f.read_text()).items() if k not in ("is_local", "local_files_only")}
            tc.update(model_max_length=a.tokens, padding_side="right")
            f.write_text(json.dumps(tc, indent=2, sort_keys=True))
        try:                                               # the sentencepiece file, for slow-tokenizer users
            import shutil
            from huggingface_hub import hf_hub_download
            if not (folder / "tokenizer.model").exists():
                shutil.copy(hf_hub_download(TEACHER, "tokenizer.model"), folder / "tokenizer.model")
        except Exception:  # noqa: BLE001  optional file
            pass
    from transformers import AutoModel
    re_ = AutoModel.from_pretrained(str(folder), trust_remote_code=True).eval()
    if sample_ids is None:
        sample_ids = torch.zeros(2, a.tokens, dtype=torch.long)
        sample_ids[0, :4] = torch.tensor(keep[-4:])
    ids = torch.cat([sample_ids.long(), torch.zeros(1, sample_ids.shape[1], dtype=torch.long)])   # last row: the empty prompt
    mask = ids != 0
    with torch.no_grad():
        o = re_(ids, mask.long())
        ref = student(ids, mask).float() * mask[..., None]
    d = (o.tokens - ref).abs().max().item()
    if d > 1e-4 or o.tokens[-1].abs().max().item() != 0 or o.pool[-1].abs().max().item() != 0:
        raise PrismError(f"{folder}: the saved encoder does not reproduce the trained one (largest difference {d:.2e})")
    log(f"saved {folder}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, {len(keep)} table rows; "
        f"reloaded, largest difference to the trained encoder {d:.1e}")
    if a.onnx:
        export_onnx(student, folder, sample_ids, log)
    return folder


def sprite_check(folder, a, prompts, device, log=print):
    """Draw each prompt with a Solstice model from T5Gemma-2b states and from the new encoder's, same noise. Sheet:
    one pair of rows per prompt, T5Gemma-2b above the new encoder, one column per seed. Returns per-prompt
    differences."""
    import generate as G
    from PIL import Image, ImageDraw
    backend = G.TorchBackend(Path(a.check_model), device)
    drawn = {}
    for name, enc_name in (("T5Gemma-2b", "t5gemma"), ("new Prism", str(folder))):
        enc = G.TextEncoder(enc_name, device)
        drawn[name] = [G.sample(backend, *enc.encode(p), backend.steps, a.check_guidance, a.seed, backend.sampler, a.check_seeds).float().cpu()
                       for p in prompts]
        del enc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    scale, pad, label = 4, 2, 300
    cell = 32 * scale + pad
    sheet = Image.new("RGB", (label + a.check_seeds * cell + pad, len(prompts) * 2 * cell + pad), (200, 200, 200))
    draw = ImageDraw.Draw(sheet)
    rows = []
    for k, p in enumerate(prompts):
        x0, x1 = drawn["T5Gemma-2b"][k], drawn["new Prism"][k]
        a0, a1 = x0[:, 3] > 0, x1[:, 3] > 0
        iou = ((a0 & a1).flatten(1).sum(1).float() / (a0 | a1).flatten(1).sum(1).clamp(min=1).float()).mean().item()
        diff = ((x0 - x1).abs().mean() * 127.5).item()
        rows.append({"prompt": p, "silhouette_overlap": round(iou, 3), "mean_abs_diff_levels": round(diff, 2)})
        for r, (name, x) in enumerate((("T5Gemma-2b", x0), ("new Prism", x1))):
            y = (2 * k + r) * cell + pad
            draw.text((4, y + 4), f"{name}: {p[:44]}" if r == 0 else name, fill=(0, 0, 0))
            for j, im in enumerate(G.to_images(x)):
                big = im.resize((32 * scale, 32 * scale), Image.NEAREST)
                sheet.paste(big, (label + j * cell + pad, y), big)
    path = Path(a.out) / "check.png"
    sheet.save(path)
    log(f"sprite check {path}: {len(prompts)} prompts x {a.check_seeds} seeds, rows T5Gemma-2b then the new encoder")
    for r in rows:
        log(f"    silhouette overlap {r['silhouette_overlap']:.3f}  mean difference {r['mean_abs_diff_levels']:.1f} levels  {r['prompt']}")
    (Path(a.out) / "check.json").write_text(json.dumps(rows, indent=1))
    return rows


# --- command line -----------------------------------------------------------------------------------------
def get_args(argv=None):
    p = argparse.ArgumentParser(description="Distil a Solstice Prism text encoder from the frozen T5Gemma-2b encoder on your captions.",
                                epilog="See the top of this file and docs/fine-tuning.md.")
    p.add_argument("--data", default="", help="sprite folder or pack, as for train_model.py (only the captions are used)")
    p.add_argument("--captions", default="", help="instead of --data: a text file with one caption per line, or a .jsonl with a \"caption\" per line")
    p.add_argument("--out", required=True, help="run folder")
    p.add_argument("--size", choices=list(SIZES), default="60m", help="student size (default 60m)")
    p.add_argument("--init", default="", help="start from a Prism encoder instead of the base T5Gemma encoder: a folder, prism-60m or prism-140m")
    p.add_argument("--cache", default="", help="text cache folder (default: <data>/text_cache, the one train_model.py uses, or <out>/cache with --captions)")
    p.add_argument("--no-cache-build", action="store_true", help="stop if the cache lacks strings, instead of encoding them")
    p.add_argument("--cache-batch", type=int, default=128, help="teacher batch while filling the cache")
    p.add_argument("--device", default="auto", help="auto, cuda, cuda:1 or cpu")
    p.add_argument("--seed", type=int, default=1211, help="seed of the string generators and the batch order")
    g = p.add_argument_group("strings")
    g.add_argument("--holdout", type=int, default=4000, help="caption strings kept out of training (at most 5%% of them)")
    g.add_argument("--variety", type=int, default=-1, help="word-variety strings to make (default: 0.31 per caption string; 0 = none)")
    g.add_argument("--variants", type=int, default=-1, help="order-variant strings to make (default: 0.32 per caption string; 0 = none)")
    g.add_argument("--variety-frac", type=float, default=0.2, help="share of each batch from the word-variety strings")
    g.add_argument("--variants-frac", type=float, default=0.35, help="share of each batch from the order variants")
    g.add_argument("--words", default="", help="a word list (one word per line) for dictionary-word prompts in the variety strings")
    g.add_argument("--new-token-repeat", type=int, default=8, help="with --init: caption strings holding a token new to the encoder are drawn this many times as often")
    g = p.add_argument_group("optimizer and schedule")
    g.add_argument("--steps", type=int, default=0, help="default: 60000 (60m) or 70000 (140m), the released runs")
    g.add_argument("--batch", type=int, default=0, help="default 256, halved until it fits the free GPU memory")
    g.add_argument("--lr", type=float, default=5e-4, help="head learning rate")
    g.add_argument("--body-lr", type=float, default=2e-4, help="body learning rate")
    g.add_argument("--emb-lr", type=float, default=4e-4, help="embedding table learning rate")
    g.add_argument("--warmup", type=int, default=-1, help="default 1000 (a tenth of a run shorter than 10,000 steps)")
    g.add_argument("--hold", type=int, default=-1, help="steps at the full rate before the decay starts; default 6000 (a tenth of a run shorter than 60,000 steps)")
    g.add_argument("--decay-end", type=float, default=0.85, help="fraction of the run at which the floor is reached")
    g.add_argument("--floor", type=float, default=0.2, help="final rate as a fraction of the full rate")
    g = p.add_argument_group("speed")
    g.add_argument("--compile", action="store_true", help="torch.compile the student forward and loss (2.3-3x faster on an RTX A6000, less memory)")
    g.add_argument("--compile-mode", default="default", choices=COMPILE_MODES, help="torch.compile mode; reduce-overhead adds CUDA graphs")
    g.add_argument("--fused-adam", action=argparse.BooleanOptionalAction, default=None, help="fused AdamW kernel (default: on with CUDA)")
    g.add_argument("--workers", type=int, default=4, help="loader processes reading the cache")
    g = p.add_argument_group("run control")
    g.add_argument("--resume", action="store_true", help="continue from <out>/state.pt")
    g.add_argument("--dry-run", action="store_true", help="print strings, disk and time estimates and stop; loads no model")
    g.add_argument("--eval-only", action="store_true", help="score the starting weights (--init or <out>/state.pt with --resume) on the held-out sets and stop")
    g.add_argument("--eval-every", type=int, default=2000)
    g.add_argument("--log-every", type=int, default=100)
    g.add_argument("--no-first-eval", action="store_true", help="skip the eval before the first step")
    g = p.add_argument_group("outputs")
    g.add_argument("--onnx", action="store_true", help="also write prism/onnx/model.onnx and model_fp16.onnx")
    g.add_argument("--check-model", default="", help="a Solstice .safetensors model: draw --check-prompts with T5Gemma-2b and with the new encoder into <out>/check.png")
    g.add_argument("--check-prompts", default="", help="text file, one prompt per line (default: 8 held-out captions)")
    g.add_argument("--check-seeds", type=int, default=4)
    g.add_argument("--check-guidance", type=float, default=4.0)
    a = p.parse_args(argv)
    a.tokens = TC.TOKENS
    return a


def validate(a):
    for name in ("variety_frac", "variants_frac"):
        if not 0 <= getattr(a, name) < 1:
            raise PrismError(f"--{name.replace('_', '-')} must be in [0, 1)")
    if a.variety_frac + a.variants_frac >= 1:
        raise PrismError("--variety-frac + --variants-frac must leave room for the captions (the released mix is 0.2 + 0.35)")
    if not 0 < a.decay_end <= 1 or not 0 <= a.floor <= 1:
        raise PrismError("--decay-end must be in (0, 1] and --floor in [0, 1]")
    if a.steps < 0 or a.eval_every < 1 or a.log_every < 1 or a.holdout < 1:
        raise PrismError("--steps, --eval-every, --log-every and --holdout must be positive")
    if a.check_model and not Path(a.check_model).is_file():
        raise PrismError(f"--check-model {a.check_model}: no such file")
    if a.check_prompts and not Path(a.check_prompts).is_file():
        raise PrismError(f"--check-prompts {a.check_prompts}: no such file")
    a.steps = a.steps or STEPS[a.size]
    if a.warmup < 0:
        a.warmup = max(min(1000, a.steps // 10), 1)
    if a.hold < 0:
        a.hold = min(6000, a.steps // 10)
    a.warmup = max(a.warmup, 1)
    return a


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise PrismError("no CUDA device found; pass --device cpu to run (slowly) on the CPU")
    return torch.device(name)


def pick_batch(a, device, size, log=print):
    """The batch size: --batch as given, else 256 halved until the measured peak (scaled by the batch) fits the free
    GPU memory. The released rates were tuned at 256; smaller batches keep them unchanged (not measured)."""
    peak = MEASURED[size]["compiled" if a.compile else "eager"][1]
    if device.type != "cuda":
        return a.batch or 256
    free = torch.cuda.mem_get_info(device)[0] / 1e9
    if a.batch:
        need = peak * a.batch / 256 + 0.5
        if need > free:
            log(f"note: batch {a.batch} is expected to need about {need:.1f} GB (scaled from the RTX A6000 measurement at 256); {free:.1f} GB is free")
        return a.batch
    batch = 256
    while batch > 16 and peak * batch / 256 + 0.5 > free:
        batch //= 2
    if batch != 256:
        log(f"note: {free:.1f} GB of GPU memory is free; batch 256 needs about {peak + 0.5:.1f} GB "
            f"({'with' if a.compile else 'without'} --compile), so this run uses batch {batch}. The released rates "
            "were tuned at batch 256; results at smaller batches are not measured")
    return batch


def cache_folder(a):
    """--cache, else the cache train_model.py uses for the same --data (<data>/text_cache), else <out>/cache."""
    if a.cache:
        return Path(a.cache)
    return Path(a.data) / "text_cache" if a.data else Path(a.out) / "cache"


def dry_run(a, plan, size, log=print):
    main, held = plan["captions"], plan["holdout"]
    needed = [""] + main + plan["variety"] + plan["variants"] + [t["text"] for t in plan["tests"]]
    cache = cache_folder(a)
    new = TC.missing_strings(cache, needed)
    log(f"strings: {len(main)} caption strings ({len(held)} held out), {len(plan['variety'])} word variety, "
        f"{len(plan['variants'])} order variants, {len(plan['tests'])} test prompts")
    for k, n in plan["kinds"].items():
        log(f"    {k:28s} {n}")
    if not a.words:
        log("    no --words list: the variety strings have no dictionary-word prompts")
    log(f"text cache {cache}: {len(new)} of {len(needed)} strings to encode, about {len(new) * TC.BYTES_PER_STRING / 2**30:.1f} GB "
        f"on disk and about {len(new) / TC.MEASURED_STRINGS_PER_SECOND / 60:.0f} min at the measured "
        f"{TC.MEASURED_STRINGS_PER_SECOND} strings per second (the teacher needs about 5.5 GB of GPU memory)")
    batch = a.batch or 256
    log(f"training: {a.steps} steps at batch {batch} x {a.tokens} tokens, warmup {a.warmup}, full rate until step {max(a.hold, a.warmup)}, "
        f"cosine to {a.floor}x at step {int(a.decay_end * a.steps)}")
    for mode, (rate, peak) in MEASURED[size].items():
        flag = "with --compile" if mode == "compiled" else "without --compile"
        if batch == 256:
            log(f"    {flag}: {fmt_time(a.steps / rate)} and {peak:.1f} GB peak on an RTX A6000 (measured; other GPUs not measured)")
        else:
            log(f"    {flag}: not measured at batch {batch}; at batch 256 an RTX A6000 runs {rate:.1f} steps per second and peaks at {peak:.1f} GB")
    seen = len(main) - len(held) + len(plan["variety"]) + len(plan["variants"])
    log(f"    {a.steps * batch / max(seen, 1):.0f} passes over the {seen} training strings" +
        (" - many passes over few strings: consider fewer --steps" if a.steps * batch / max(seen, 1) > 300 else ""))
    log(f"output: prism/ of about {'0.23' if size == '60m' else '0.55'} GB at the released table size, state.pt of about three times that")


def main(argv=None, log=print):
    a = validate(get_args(argv))
    out = Path(a.out)
    plan = plan_strings(a, log)
    main_strings, held = plan["captions"], set(plan["holdout"])
    size = a.size
    init = resolve_prism(a.init) if a.init and not a.dry_run else None
    if a.dry_run:
        dry_run(a, plan, size, log)
        return None
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(a.device)
    state = None
    if a.resume:
        if not (out / "state.pt").exists():
            raise PrismError(f"--resume: {out / 'state.pt'} does not exist (it is written at every eval)")
        state = torch.load(out / "state.pt", map_location="cpu", weights_only=False)

    # teacher states: reuse the cache, encode what it lacks, unload the teacher
    cache = cache_folder(a)
    tests = plan["tests"]
    needed = [""] + main_strings + plan["variety"] + plan["variants"] + [t["text"] for t in tests]
    TC.ensure_cache(cache, needed, device, batch=a.cache_batch, build=not a.no_cache_build, log=log)
    text = TC.TextCache(cache)
    a.tokens = text.L
    tok = load_tokenizer()
    used = list(dict.fromkeys(needed))
    rows_of = text.ids(used).numpy()
    ids = np.zeros((len(text.strings), text.L), np.int32)
    ids[rows_of] = tokenize(tok, used, text.L)
    counts = (ids[rows_of] != 0).sum(1)
    if not np.array_equal(counts, text.len[rows_of].numpy()):
        raise PrismError(f"{cache}: token counts differ from this tokenizer's for {int((counts != text.len[rows_of].numpy()).sum())} strings; "
                         "the cache was built with another tokenizer or length")
    where = text.where
    reader = Reader(cache, ids)
    rows = lambda strings: np.array([where[s] for s in strings], np.int64)   # noqa: E731
    train_rows = rows([s for s in main_strings if s not in held])

    # vocabulary: the special tokens and every token of every string of the run
    unk = tok.unk_token_id
    keep = sorted({0, 1, 2, 3, unk} | set(tok.all_special_ids) | set(np.unique(ids[rows_of]).tolist()))
    vocab = len(tok)
    torch.manual_seed(0)
    if init is not None:
        model, cfg, old_keep = load_prism(init)
        base = cfg.get("base_model") or SIZES[size]
        size = next((k for k, v in SIZES.items() if v == base), size)
        grown = sorted(set(keep) - set(old_keep))
        keep = sorted(set(keep) | set(old_keep))
        if grown and not a.eval_only:
            new_ids = np.zeros(len(model.remap), bool)
            new_ids[grown] = True
            hit = train_rows[new_ids[ids[train_rows]].any(1)]
            log(f"embedding table grown {len(old_keep)} -> {len(keep)} rows (new rows from {base}); "
                f"{len(hit)} caption strings hold a new token and are drawn {a.new_token_repeat} times as often")
            train_rows = np.concatenate([train_rows, np.repeat(hit, a.new_token_repeat - 1)])
            if state is None:
                extend(model, old_keep, keep, load_body(base).get_input_embeddings().weight.detach(), unk)
            else:
                model.set_table(len(keep), len(model.remap))
        elif a.eval_only:
            keep = old_keep
        if state is not None and state["keep"] != keep:
            raise PrismError(f"{out / 'state.pt'} has another vocabulary ({len(state['keep'])} rows, this run {len(keep)}): "
                             "resume with the first run's inputs")
        model.to(device)
        log(f"starting from {a.init} (step {cfg.get('train_step', '?')})")
    else:
        base = SIZES[size]
        model = Student(load_body(base), text.D).to(device)
        if state is not None and state["keep"] != keep:
            raise PrismError(f"{out / 'state.pt'} has another vocabulary ({len(state['keep'])} rows, this run {len(keep)}): "
                             "resume with the first run's inputs")
        model.prune(keep, vocab, unk)
    if state is not None:
        model.load_state_dict(state["model"])
    emb = model.embedding().weight
    total = sum(q.numel() for q in model.parameters())
    log(f"student {size}: {total / 1e6:.1f}M parameters ({emb.shape[0]} table rows, {emb.numel() / 1e6:.1f}M in the table; "
        f"head {sum(q.numel() for q in model.head.parameters()) / 1e6:.1f}M), body {base}")

    # evaluation sets: held-out caption strings and the held-out variants
    sets = {"holdout": eval_set(reader, rows(plan["holdout"]))}
    groups = collections.defaultdict(list)
    for t in tests:
        groups[t["group"]].append(t["text"])
    for gname in sorted(groups):
        sets[gname] = eval_set(reader, rows(groups[gname]))
    if a.eval_only:
        ev = evaluate(model, sets, device)
        for name, e in ev.items():
            log(f"{name:22s} token cosine {e['token_cos']:.4f}  pooled cosine {e['pool_cos']:.4f}  state error {e['state_err']:.4f}  n {e['n']}")
        (out / "eval.json").write_text(json.dumps(ev, indent=1))
        return ev

    a.batch = pick_batch(a, device, size, log)
    n_main, n_variety, n_variants = batch_split(a.batch, [a.variety_frac if plan["variety"] else 0, a.variants_frac if plan["variants"] else 0])
    sources = [(train_rows, n_main), (rows(plan["variety"]), n_variety), (rows(plan["variants"]), n_variants)]
    log(f"batch {a.batch}: {n_main} caption strings (of {len(train_rows)}), {n_variety} word variety (of {len(plan['variety'])}), "
        f"{n_variants} order variants (of {len(plan['variants'])}); {a.steps} steps, warmup {a.warmup}, decay from {max(a.hold, a.warmup)}")
    (out / "args.json").write_text(json.dumps({k: v for k, v in vars(a).items()}, indent=1))
    sigma = state_spread(reader, train_rows, device)
    try:
        last = fit(a, model, keep, reader, sources, sets, sigma, device, state, log)
    except torch.OutOfMemoryError:
        raise PrismError(f"out of GPU memory at batch {a.batch}: pass a smaller --batch, or --compile (it needs about a third less memory)")
    if last is None and state is not None:
        last = state.get("eval")
    folder = export(model, keep, out / "prism", tok, a, base, a.steps, last, torch.from_numpy(ids[rows(plan["holdout"])[:8]]), log)
    log(f"done. Use it with: python generate.py MODEL.safetensors --text-encoder {folder} --prompt \"...\"")
    log("The encoder in that folder is a Model Derivative of Gemma (see its NOTICE): it falls under the Gemma Terms of Use, not Apache-2.0.")
    if a.check_model:
        prompts = ([x.strip() for x in open(a.check_prompts, encoding="utf-8") if x.strip()] if a.check_prompts
                   else [re.sub(r"^pixel art, \d+px, ", "", s) for s in plan["holdout"][:: max(len(plan["holdout"]) // 8, 1)][:8]])
        del model
        sprite_check(folder, a, prompts, device, log)
    return last


if __name__ == "__main__":
    main()
