"""A ControlNet for Solstice: a small trainable copy of the model's first layers that reads a map of a sprite (its edges,
depth, pose...) and steers the frozen model towards it. Written from Zhang, Rao and Agrawala, https://arxiv.org/abs/2302.05543 (sections 3.1 to 3.3).

  branch    copies of the 32x32 stem and the 16x16 encoder (not of the 8x8 core), with the map added to the stem's input
  links     zero convolutions: 1x1 convolutions that start at zero. Three of them add the branch's 32x32, 16x16 and 8x8
            features to what the frozen decoder reads: its two skip connections and the output of the core

model.py is used as it is: Control adds the features with forward hooks. So it also works inside generate.py's backend, on
Regular and on Turbo. Without a map the hooks do nothing.

    control = attach(model)                  # a fresh branch, copied from the model: changes nothing until it is trained
    control = load(model, "control.safetensors")
    control.map = maps.edge(sprite)          # [1 or B, 3, 32, 32] (more channels for some kinds), see maps.py; None switches it off
"""
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repository's own scripts
import generate as G  # noqa: E402
from model import sinusoidal  # noqa: E402

FORMAT = "solstice-controlnet-v1"
# what the branch copies from the model (the adaLN map only exists in models with ada_rank)
COPIED = ("time_mlp", "pool_mlp", "pool_norm", "text_norm", "text_proj_outer", "stem_conv", "stem_blocks", "down_32",
          "ada_shared_outer", "outer_encoder", "down_16")


def zero_conv(cin, cout):
    conv = nn.Conv2d(cin, cout, 1)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class Branch(nn.Module):
    """forward(map, model inputs) -> the 32x32, 16x16 and 8x8 features to add to the frozen decoder's input."""

    def __init__(self, model, channels=3, hidden=None):
        """channels: of the map. hidden: of the small network that reads it (32, or 128 for a map of many channels)."""
        super().__init__()
        hidden = hidden or (32 if channels <= 32 else 128)
        for name in COPIED:
            if hasattr(model, name):
                setattr(self, name, copy.deepcopy(getattr(model, name)).requires_grad_(True))
        stem, outer, core = self.stem_conv.out_channels, model.outer_dim, model.core_dim
        self.rope = copy.deepcopy(model.rope_16)
        self.read_map = nn.Sequential(nn.Conv2d(channels, hidden, 3, padding=1), nn.SiLU(), zero_conv(hidden, stem))
        self.link_32, self.link_16, self.link_8 = zero_conv(stem, stem), zero_conv(outer, outer), zero_conv(core, core)

    def forward(self, control, x, t, pool, tokens, mask, sc=None):
        """The first half of SolsticeGenerator.forward, with the map read in after the first convolution. Turbo's guidance
        input is left out: the branch is trained on Regular, which has none."""
        if self.stem_conv.in_channels > x.shape[1]:
            x = torch.cat([x, torch.zeros_like(x) if sc is None else sc.to(x.dtype)], 1)
        mask = mask.clone()
        mask[:, 0] = True
        cond = self.time_mlp(sinusoidal(t).to(x.dtype))
        if hasattr(self, "pool_mlp"):
            cond = cond + self.pool_mlp(self.pool_norm(pool))
        text = self.text_proj_outer(self.text_norm(tokens))
        shared = self.ada_shared_outer(cond) if hasattr(self, "ada_shared_outer") else None
        h = self.stem_conv(x) + self.read_map(control)
        for block in self.stem_blocks:
            h = block(h, cond)
        z = self.down_32(h)
        size = z.shape
        z = z.flatten(2).transpose(1, 2)
        for block in self.outer_encoder:
            z = block(z, cond, self.rope, text, mask, shared)
        z = z.transpose(1, 2).reshape(size)
        return self.link_32(h), self.link_16(z), self.link_8(self.down_16(z))


class ReferenceBranch(Branch):
    """A branch that looks at another sprite instead of adding it to its input, for a sprite that doesn't line up with the
    one being drawn (the same character from another side). The sprite goes through the branch's own layers, clean, and in
    every self-attention block each position of the drawing sees its own positions and the sprite's. An untrained branch
    computes what research/reference-attention computes in the encoder; its zero convolutions still add nothing."""

    def __init__(self, model):
        super().__init__(model)
        del self.read_map
        self.mark = nn.Parameter(torch.zeros(model.outer_dim))   # learns to tell the sprite's positions from the drawing's

    def conditions(self, t, pool):
        cond = self.time_mlp(sinusoidal(t).to(pool.dtype))
        if hasattr(self, "pool_mlp"):
            cond = cond + self.pool_mlp(self.pool_norm(pool))
        return cond, self.ada_shared_outer(cond) if hasattr(self, "ada_shared_outer") else None

    def first_layers(self, x, sc, cond):
        h = self.stem_conv(torch.cat([x, sc], 1) if self.stem_conv.in_channels > x.shape[1] else x)
        for block in self.stem_blocks:
            h = block(h, cond)
        return h, self.down_32(h).flatten(2).transpose(1, 2)

    def forward(self, reference, x, t, pool, tokens, mask, sc=None):
        """reference [B, 4, 32, 32]: a finished sprite, -1..1 like x."""
        mask = mask.clone()
        mask[:, 0] = True
        text = self.text_proj_outer(self.text_norm(tokens))
        cond, shared = self.conditions(t, pool)
        cond_r, shared_r = self.conditions(torch.zeros_like(t), pool)
        h, z = self.first_layers(x, torch.zeros_like(x) if sc is None else sc.to(x.dtype), cond)
        r = self.first_layers(reference, reference, cond_r)[1] + self.mark
        for n, block in enumerate(self.outer_encoder):
            z, r = look(block, z, r, cond, cond_r, self.rope, text, mask, shared, shared_r, last=n + 1 == len(self.outer_encoder))
        z = z.transpose(1, 2).reshape(len(x), -1, 16, 16)
        return self.link_32(h), self.link_16(z), self.link_8(self.down_16(z))


def look(block, z, r, cond, cond_r, rope, text, mask, shared, shared_r, last=False):
    """DiTBlock.forward for the drawing z, which also attends to the reference r, and for r, which attends to itself.
    last: r isn't needed after this block."""
    s1, c1, g1, s2, c2, g2 = (v.unsqueeze(1) for v in block.modulation(cond, shared).chunk(6, -1))
    shift, scale = (v.unsqueeze(1) for v in block.modulation(cond_r, shared_r).chunk(6, -1)[:2])
    layer = block.self_attn

    def split(x):
        q, k, v = layer.qkv(x).view(*x.shape[:2], 3, layer.heads, layer.hd).permute(2, 0, 3, 1, 4).unbind(0)
        return *rope(layer.q_norm(q), layer.k_norm(k)), v
    q, k, v = split(block.norm_in(z) * (1 + c1) + s1)
    _, k_r, v_r = split(block.norm_in(r) * (1 + scale) + shift)
    seen = F.scaled_dot_product_attention(q, torch.cat([k, k_r], 2), torch.cat([v, v_r], 2))
    z = z + g1 * layer.proj(seen.transpose(1, 2).reshape(z.shape))
    z = z + block.cross_gate * block.cross_attn(block.cross_norm(z), text, mask)
    z = z + g2 * block.mlp(block.norm_mlp(z) * (1 + c2) + s2)
    return z, r if last else block(r, cond_r, rope, text, mask, shared_r)


class Control:
    """Runs the branch before every forward of `model` and adds its features where the decoder reads them. strength scales
    them. A map of one sprite serves a whole batch; one per row is repeated when guidance doubles the batch."""

    def __init__(self, model, branch):
        self.branch, self.map, self.strength, self.features = branch, None, 1.0, None
        self.start, self.end = 0.0, 1.0   # the part of the drawing it works in: 0 is pure noise, 1 the finished sprite
        self.hook(model)

    def hook(self, model):
        width = model.outer_dim, model.stem_conv.out_channels
        self.hooks = [model.register_forward_pre_hook(self.run, with_kwargs=True),
                      model.up_16.register_forward_pre_hook(lambda m, a: self.add(a, 2, 0)),
                      model.fuse_16.register_forward_pre_hook(lambda m, a: self.add(a, 1, width[0])),
                      model.fuse_32.register_forward_pre_hook(lambda m, a: self.add(a, 0, width[1])),
                      model.register_forward_hook(self.clear)]

    def run(self, model, args, kwargs):
        self.features = None
        if self.map is None or not self.strength:
            return
        given = {**dict(zip(("x", "t", "pool", "tokens", "mask", "w", "sc"), args)), **kwargs}
        given.pop("w", None)
        if (self.start, self.end) != (0.0, 1.0) and not self.now(given["t"]):
            return
        rows, maps = len(given["x"]), self.map.to(given["x"])
        if rows % len(maps):
            raise ValueError(f"{len(maps)} maps for a batch of {rows}")
        self.features = self.branch(maps.repeat(rows // len(maps), 1, 1, 1), **given)

    def now(self, t):
        """Is the drawing, at time t (1 noise, 0 finished), between start and end?"""
        done = 1 - float(t.flatten()[0]) + 1e-6
        return self.start <= done and (done < self.end or self.end >= 1)

    def add(self, args, level, start):
        """Add a feature map to the channels from `start` on (the fuse convolutions read [decoder, skip])."""
        if self.features is None:
            return None
        x, extra = args[0], self.features[level] * self.strength
        return (torch.cat([x[:, :start], x[:, start:] + extra], 1) if start else x + extra,)

    def clear(self, *_):
        self.features = None

    def remove(self):
        for hook in self.hooks:
            hook.remove()


def attach(model, channels=3, hidden=None, reference=False):
    """reference: the map is another sprite, and the branch looks at it (ReferenceBranch)."""
    device = next(model.parameters()).device
    return Control(model, (ReferenceBranch(model) if reference else Branch(model, channels, hidden)).to(device))


def save(control, path, meta):
    from safetensors.torch import save_file
    state = {k: v.detach().float().cpu().contiguous() for k, v in control.branch.state_dict().items()}
    save_file(state, str(path), metadata={"format_version": FORMAT, **{k: str(v) for k, v in meta.items()}})


def load(model, path):
    """Attach a trained branch to Regular or Turbo of the same release -> Control."""
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta, state = f.metadata() or {}, {k: f.get_tensor(k) for k in f.keys()}
    if meta.get("format_version") != FORMAT:
        raise SystemExit(f"{path}: not a control branch")
    hidden, channels = state["read_map.0.weight"].shape[:2] if "mark" not in state else (None, 4)
    control = attach(model, channels, hidden, reference="mark" in state)
    control.branch.load_state_dict(state)
    control.branch.eval().requires_grad_(False)
    control.kind = meta.get("kind")   # the kind of map it was trained on
    return control


def overlap(sprites, inside):
    """Per sprite, the shape drawn against the shape asked for [B, 1, 32, 32]: intersection over union."""
    drawn, asked = sprites[:, 3:] > 0, inside > 0
    return (drawn & asked).sum((1, 2, 3)) / (drawn | asked).sum((1, 2, 3)).clamp(min=1)


def sheet(rows, scale=3):
    """Rows of sprites or maps on one background."""
    cell = 32 * scale + 4
    page = Image.new("RGB", (cell * len(rows[0]), cell * len(rows)), (24, 28, 48))
    for j, row in enumerate(rows):
        if row.shape[1] == 3:   # a map
            row = torch.cat([row * 2 - 1, torch.ones_like(row[:, :1])], 1)
        for i, sprite in enumerate(G.to_images(row)):
            sprite = sprite.resize((32 * scale,) * 2, Image.Resampling.NEAREST)
            page.paste(sprite, (i * cell + 2, j * cell + 2), sprite)
    return page
