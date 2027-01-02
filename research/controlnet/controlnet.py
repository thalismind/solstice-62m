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

One branch for several kinds of map (UnionBranch), trained with train_controlnet.py --kind union:

    control = load(model, "union.safetensors")
    control.map = {"edge": maps.edge(sprite), "pose": figure}       # any of its kinds; what isn't in it is absent
    control = load(model, "union.safetensors@edge")                 # the same file as an edge net: control.map = maps.edge(sprite)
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
UNION_FORMAT = "solstice-controlnet-union-v1"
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
        h, cond = self.read(control, self.stem_conv(x), cond)
        shared = self.ada_shared_outer(cond) if hasattr(self, "ada_shared_outer") else None
        for block in self.stem_blocks:
            h = block(h, cond)
        z = self.down_32(h)
        size = z.shape
        z = z.flatten(2).transpose(1, 2)
        for block in self.outer_encoder:
            z = block(z, cond, self.rope, text, mask, shared)
        z = z.transpose(1, 2).reshape(size)
        return self.link_32(h), self.link_16(z), self.link_8(self.down_16(z))

    def read(self, control, h, cond):
        """Put the map into the stem's input h. cond: what the time and the prompt tell every block."""
        return h + self.read_map(control), cond


class Fusion(nn.Module):
    """What several maps and the drawing tell each other: each one's features, averaged over the whole picture, are one token
    of a transformer layer, and every map gets a shift for each channel back, the same at all positions. Starts at zero."""

    def __init__(self, kinds, width, heads=8):
        super().__init__()
        self.heads = heads
        self.name = nn.Parameter(torch.randn(kinds, width))
        self.norm_1, self.norm_2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.shift = nn.Linear(width, width)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)

    def forward(self, means, present, drawing):
        """means [B, K, C], present [B, K] of bool, drawing [B, C] -> shifts [B, K, C]. Absent maps are not looked at."""
        x = torch.cat([means + self.name, drawing[:, None]], 1)
        b, n, c = x.shape
        seen = F.pad(present, (0, 1), value=True)[:, None, None]
        q, k, v = self.qkv(self.norm_1(x)).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=seen).transpose(1, 2).reshape(b, n, c))
        x = x + self.mlp(self.norm_2(x))
        return self.shift(x[:, :-1])


class UnionBranch(Branch):
    """One branch for several kinds of map, one or more at a time, after xinsir's ControlNet++ for SDXL,
    https://github.com/xinsir6/ControlNetPlus (not the paper of that name, arXiv 2404.07987):

      which maps  one on/off number for each kind, through two layers, added to what the time tells every block
      fusion      the maps' features are added up, each with its shift from Fusion

    Ours: every kind has a small reader of its own, because their maps have different channels. The on/off numbers come from the
    maps themselves, so a kind without a map leaves no trace, and a row without any map gets zeros."""

    def __init__(self, model, channels):
        """channels: {kind: channels of its map}"""
        super().__init__(model)
        del self.read_map
        stem, wide = self.stem_conv.out_channels, self.time_mlp[-1].out_features
        self.kinds = tuple(channels)
        self.readers = nn.ModuleDict({k: nn.Sequential(nn.Conv2d(n, 32, 3, padding=1), nn.SiLU(), zero_conv(32, stem)) for k, n in channels.items()})
        self.which = nn.Sequential(nn.Linear(len(channels), wide), nn.SiLU(), nn.Linear(wide, wide))
        nn.init.zeros_(self.which[-1].weight)
        nn.init.zeros_(self.which[-1].bias)
        self.fusion = Fusion(len(channels), stem)

    def read(self, control, h, cond):
        """control: ({kind: maps [B, C, 32, 32]}, present [B, kinds])"""
        maps, present = control
        on = present[..., None].to(h.dtype)
        seen = {k: self.readers[k](m) for k, m in maps.items()}
        none = torch.zeros_like(h)
        seen = torch.stack([seen.get(k, none) for k in self.kinds], 1)               # [B, kinds, C, 32, 32]
        shift = self.fusion(seen.mean((3, 4)), present, h.mean((2, 3)))
        h = h + ((seen + shift[..., None, None]) * on[..., None, None]).sum(1)
        return h, cond + self.which(present.to(cond.dtype))

    def forward(self, control, *args, **kwargs):
        some = control[1].any(1)[:, None, None, None]
        return tuple(torch.where(some, v, 0.0) for v in super().forward(control, *args, **kwargs))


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
        self.features = self.branch(self.maps_for(given["x"]), **given)

    def maps_for(self, x):
        return self.fit(self.map.to(x), len(x))

    def fit(self, maps, rows):
        if rows % len(maps):
            raise ValueError(f"{len(maps)} maps for a batch of {rows}")
        return maps.repeat(rows // len(maps), *[1] * (maps.dim() - 1))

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


class UnionControl(Control):
    """Control for a UnionBranch. map: {kind: maps}, as in Control for each; an empty one switches it off. present [B, kinds]
    of bool says which rows have which map (None: every row has all that are given)."""

    present = None

    def run(self, model, args, kwargs):
        if self.map is not None and not isinstance(self.map, dict):
            raise TypeError("this net reads several kinds of map: give {kind: map}, or load FILE@KIND")
        if self.map is not None and (odd := set(self.map) - set(self.branch.kinds)):
            raise ValueError(f"no map of this net: {', '.join(sorted(odd))}; it reads {', '.join(self.branch.kinds)}")
        self.features = None
        if self.map:
            super().run(model, args, kwargs)

    def maps_for(self, x):
        maps = {k: self.fit(m.to(x), len(x)) for k, m in self.map.items()}
        if self.present is not None:
            return maps, self.fit(self.present.to(x.device), len(x))
        return maps, torch.tensor([[k in maps for k in self.branch.kinds]], device=x.device).expand(len(x), -1)


class OneKind:
    """A UnionControl used as a net for one kind: map and strength as in Control."""

    def __init__(self, control, kind):
        self.control, self.kind = control, kind

    map = property(lambda self: (self.control.map or {}).get(self.kind), lambda self, m: setattr(self.control, "map", None if m is None else {self.kind: m}))
    strength = property(lambda self: self.control.strength, lambda self, v: setattr(self.control, "strength", v))
    start = property(lambda self: self.control.start, lambda self, v: setattr(self.control, "start", v))
    end = property(lambda self: self.control.end, lambda self, v: setattr(self.control, "end", v))

    def __getattr__(self, name):
        return getattr(self.control, name)


def attach(model, channels=3, hidden=None, reference=False):
    """reference: the map is another sprite, and the branch looks at it (ReferenceBranch). channels: for a net that reads
    several kinds of map, {kind: channels}."""
    device = next(model.parameters()).device
    if isinstance(channels, dict):
        return UnionControl(model, UnionBranch(model, channels).to(device))
    return Control(model, (ReferenceBranch(model) if reference else Branch(model, channels, hidden)).to(device))


def save(control, path, meta):
    from safetensors.torch import save_file
    state = {k: v.detach().float().cpu().contiguous() for k, v in control.branch.state_dict().items()}
    kinds = getattr(control.branch, "kinds", None)
    form = {"format_version": UNION_FORMAT, "kinds": ",".join(kinds)} if kinds else {"format_version": FORMAT}
    save_file(state, str(path), metadata={**form, **{k: str(v) for k, v in meta.items()}})


def load(model, path):
    """Attach a trained branch to Regular or Turbo of the same release -> Control. FILE@KIND: a net for several kinds of map,
    used as a net for this one."""
    from safetensors import safe_open
    path, _, kind = str(path).partition(".safetensors@")
    path += ".safetensors" if kind else ""
    with safe_open(path, framework="pt", device="cpu") as f:
        meta, state = f.metadata() or {}, {k: f.get_tensor(k) for k in f.keys()}
    if meta.get("format_version") == UNION_FORMAT:
        kinds = meta["kinds"].split(",")
        if kind and kind not in kinds:
            raise SystemExit(f"{path} reads {', '.join(kinds)}, not {kind}")
        control = attach(model, {k: state[f"readers.{k}.0.weight"].shape[1] for k in kinds})
        control.branch.load_state_dict(state)
        control.branch.eval().requires_grad_(False)
        control.kind = "union"
        return OneKind(control, kind) if kind else control
    if kind:
        raise SystemExit(f"{path} reads one kind of map: leave out @{kind}")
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
