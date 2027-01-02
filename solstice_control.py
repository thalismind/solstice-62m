"""ControlNets for Solstice 62M (generate.py --control): small trained networks that make the model follow a map.

The files are at https://huggingface.co/ThalisAI/solstice-62m-controlnet. Each one reads its own kind of map:

  inpaint       a sprite with an area erased, and that area: fills the area and keeps the rest
  edge          computed: a one-pixel line around the shape and wherever neighbouring colours differ clearly
  scribble      computed: the outline and the longer inner lines only
  depth         Depth Anything V2 Small on the enlarged sprite, stretched over the sprite's own range (nearest is 1)
  segmentation  SAM 2.1 regions, without names, each in a colour of its own
  pose          15 joints found by ViTPose++, drawn as a stick figure
  palette       4 to 16 colours, without any shape or position
  rough         a placeholder that you draw: flat colours on a transparent background, without an outline

The network is written from Zhang, Rao and Agrawala, https://arxiv.org/abs/2302.05543 (sections 3.1 to 3.3): a copy of the
model's 32x32 stem and 16x16 encoder reads the map, and what it finds is added to the frozen model. Training code, tests and
results: research/controlnet in https://github.com/thalismind/solstice-62m. The maps here must be exactly what the nets were
trained on; a test there compares the two.

    spec = make_control("inpaint.safetensors", image="knight.png", box=(0, 0, 32, 13))
    image = generate.generate("knight wearing a golden crown, front view", control=spec)

Two or more at once, control=[spec, spec]: each reads its own map, and what they find is added up (section 3.4 of the paper).

all-in-one.safetensors reads all of these kinds but palette, one or two at a time in a single pass (UnionBranch). Say which
kind each map is:

    lines = make_control("all-in-one.safetensors", image="knight.png", kind="edge")
    colours = make_control("all-in-one.safetensors", image="placeholder.png", kind="rough")
    image = generate.generate("knight in blue armour, front view", control=[lines, colours])

depth, segmentation and pose need transformers, pose also scipy, and download their model on first use.
"""
import copy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from model import sinusoidal
from palette import oklab, parse_palette

FORMAT = "solstice-controlnet-v1"
UNION_FORMAT = "solstice-controlnet-union-v1"   # the all-in-one net
STRENGTH = {"inpaint": 0.6, "edge": 0.6, "depth": 0.6, "segmentation": 1.2, "scribble": 1.2, "pose": 1.0, "palette": 1.2,
            "rough": 1.2}
UNION_STRENGTH = {"inpaint": 0.8, "edge": 0.6, "depth": 0.8, "segmentation": 1.2, "scribble": 1.2, "pose": 1.2, "rough": 1.0}
# what the branch copies from the model (the adaLN map only exists in models with ada_rank)
COPIED = ("time_mlp", "pool_mlp", "pool_norm", "text_norm", "text_proj_outer", "stem_conv", "stem_blocks", "down_32",
          "ada_shared_outer", "outer_encoder", "down_16")
# Hugging Face model and revision for the estimated maps, all Apache-2.0
MODELS = {
    "depth": ("depth-anything/Depth-Anything-V2-Small-hf", "5426e4f0f36572d16453bbda7a8389317b1bef99"),
    "segmentation": ("facebook/sam2.1-hiera-small", "ee5bba1d82bb8749febdf90f45e84b687142ba03"),
    "pose": ("usyd-community/vitpose-plus-large", "e211df377e49c89dba508ab3e83ddef13c0832b4"),
}
SCALE = 16
JOINTS = ("head", "nose", "neck", "r_shoulder", "r_elbow", "r_hand", "l_shoulder", "l_elbow", "l_hand", "r_hip", "r_knee",
          "r_foot", "l_hip", "l_knee", "l_foot")
BONES = (("neck", "head"), ("head", "nose"), ("neck", "r_shoulder"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_hand"),
         ("neck", "l_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_hand"), ("neck", "r_hip"), ("r_hip", "r_knee"),
         ("r_knee", "r_foot"), ("neck", "l_hip"), ("l_hip", "l_knee"), ("l_knee", "l_foot"))
# one colour a bone: reds and yellows for the character's own right, blues and greens for its left
BONE_COLOURS = ((1, 1, 1), (1, 0, 1), (1, .5, 0), (1, .25, 0), (1, 0, 0), (0, .5, 1), (0, .25, 1), (0, 0, 1), (1, 1, 0),
                (.8, .8, 0), (.6, .6, 0), (0, 1, 1), (0, .8, .6), (0, .6, .3))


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
        self.read_map = nn.Sequential(nn.Conv2d(channels, hidden, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden, stem, 1))
        self.link_32, self.link_16, self.link_8 = (nn.Conv2d(n, n, 1) for n in (stem, outer, core))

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
    of a transformer layer, and every map gets a shift for each channel back, the same at all positions."""

    def __init__(self, kinds, width, heads=8):
        super().__init__()
        self.heads = heads
        self.name = nn.Parameter(torch.zeros(kinds, width))
        self.norm_1, self.norm_2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.shift = nn.Linear(width, width)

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
    """The all-in-one net: one branch for several kinds of map, after xinsir's ControlNet++ for SDXL,
    https://github.com/xinsir6/ControlNetPlus (not the paper of that name, arXiv 2404.07987). Every kind has a small reader of
    its own. One on/off number for each kind tells every block which maps there are, and their features are added up, each with
    its shift from Fusion, before the one pass through the blocks. An absent map leaves no trace."""

    def __init__(self, model, channels):
        """channels: {kind: channels of its map}"""
        super().__init__(model)
        del self.read_map
        stem, wide = self.stem_conv.out_channels, self.time_mlp[-1].out_features
        self.kinds = tuple(channels)
        self.readers = nn.ModuleDict({k: nn.Sequential(nn.Conv2d(n, 32, 3, padding=1), nn.SiLU(), nn.Conv2d(32, stem, 1))
                                      for k, n in channels.items()})
        self.which = nn.Sequential(nn.Linear(len(channels), wide), nn.SiLU(), nn.Linear(wide, wide))
        self.fusion = Fusion(len(channels), stem)

    def read(self, control, h, cond):
        """control: {kind: maps [B, C, 32, 32]}"""
        present = torch.tensor([[k in control for k in self.kinds]], device=h.device).expand(len(h), -1)
        none = torch.zeros_like(h)
        seen = torch.stack([self.readers[k](control[k]) if k in control else none for k in self.kinds], 1)   # [B, kinds, C, 32, 32]
        shift = self.fusion(seen.mean((3, 4)), present, h.mean((2, 3)))
        h = h + ((seen + shift[..., None, None]) * present[..., None, None, None].to(h.dtype)).sum(1)
        return h, cond + self.which(present.to(cond.dtype))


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
        self.features = self.branch(self.fit(self.map, given["x"]), **given)

    def fit(self, maps, x):
        """The map for every row of x."""
        rows, maps = len(x), maps.to(x)
        if rows % len(maps):
            raise ValueError(f"{len(maps)} maps for a batch of {rows}")
        return maps.repeat(rows // len(maps), 1, 1, 1)

    def now(self, t, span=None):
        """Is the drawing, at time t (1 noise, 0 finished), between start and end?"""
        start, end = span or (self.start, self.end)
        done = 1 - float(t.flatten()[0]) + 1e-6
        return start <= done and (done < end or end >= 1)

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
    """Control for a UnionBranch. map: {kind: map}; spans: {kind: (start, end)}. The maps that work at a time share one pass."""

    spans = {}

    def run(self, model, args, kwargs):
        self.features = None
        given = {**dict(zip(("x", "t", "pool", "tokens", "mask", "w", "sc"), args)), **kwargs}
        given.pop("w", None)
        maps = {k: self.fit(m, given["x"]) for k, m in (self.map or {}).items() if self.now(given["t"], self.spans.get(k))}
        if maps and self.strength:
            self.features = self.branch(maps, **given)


# --- the maps -----------------------------------------------------------------------------------------------------------

def shape(sprite):
    return (sprite[:, 3:] > 0).float()


def outline(inside):
    """The shape's pixels with a clear pixel above, below, left or right; the canvas border counts as clear."""
    outside = F.pad(1 - inside, (1, 1, 1, 1), value=1.0)
    return inside * torch.maximum(F.max_pool2d(outside, (3, 1), 1)[..., 1:-1], F.max_pool2d(outside, (1, 3), 1)[..., 1:-1, :])


def inner_lines(sprite, threshold=0.5):
    """Inside the shape: of two neighbours whose colours differ by more than `threshold` (the largest channel, -1..1), the
    darker one. Pixels that already belong to the outline are left out, and so are those right behind it."""
    inside, rgb = shape(sprite), sprite[:, :3]
    deep = inside * (1 - outline(inside))
    light = rgb.mean(1, keepdim=True)
    lines = torch.zeros_like(inside)
    for dim in (2, 3):
        n = rgb.shape[dim] - 1
        a, b = (lambda v: v.narrow(dim, 0, n)), (lambda v: v.narrow(dim, 1, n))
        differ = ((a(rgb) - b(rgb)).abs().amax(1, keepdim=True) > threshold) * a(deep) * b(deep)
        first = differ * (a(light) <= b(light))
        pad = (0, 0, 0, 1) if dim == 2 else (0, 1)
        back = (0, 0, 1, 0) if dim == 2 else (1, 0)
        lines = torch.maximum(lines, torch.maximum(F.pad(first, pad), F.pad(differ - first, back)))
    return lines


def long_lines(lines, least=5):
    """Drop lines of fewer than `least` connected pixels."""
    b = len(lines)
    label = torch.arange(1, 32 * 32 + 1, device=lines.device).float().view(1, 1, 32, 32) * lines
    for _ in range(64):  # long enough for the lines of a 32 px sprite
        label = F.max_pool2d(label, 3, 1, 1) * lines
    flat = label.view(b, -1).long()
    size = torch.zeros(b, 32 * 32 + 1, device=lines.device).scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float))
    return lines * (size.gather(1, flat).view_as(lines) >= least)


def edge(sprite):
    inside = shape(sprite)
    lines = torch.maximum(outline(inside), inner_lines(sprite))
    return torch.cat([lines, inside, torch.zeros_like(inside)], 1)


def scribble(sprite):
    """Lines only, no filled shape. Training also moves and breaks them like an unsteady hand; drawing does not."""
    lines = torch.maximum(outline(shape(sprite)), long_lines(inner_lines(sprite, 0.8)))
    return torch.cat([lines, torch.zeros_like(lines), torch.zeros_like(lines)], 1)


def fill_drawing(pixels):
    """A line drawing, RGBA [32, 32, 4] in 0..1 with dark lines on white or transparent -> the same lines around a white fill, on
    a transparent background, so that edge() and scribble() read it like a sprite. Filled is what the lines close off from the
    border of the canvas; lines that only touch at a corner count as closed."""
    line = pixels[..., 3] * (1 - pixels[..., :3].mean(-1)) > 0.5
    free = np.pad(~line, 1, constant_values=True)
    outside = np.zeros_like(free)
    outside[0] = True
    while True:
        wider = outside.copy()
        wider[1:] |= outside[:-1]
        wider[:-1] |= outside[1:]
        wider[:, 1:] |= outside[:, :-1]
        wider[:, :-1] |= outside[:, 1:]
        wider &= free
        if (wider == outside).all():
            break
        outside = wider
    inside = ~outside[1:-1, 1:-1]
    if (inside == line).all():
        raise ValueError("the line drawing closes off no area: it needs dark lines on white or transparent, and an outline without "
                         "gaps")
    return np.concatenate([np.repeat((inside & ~line)[..., None], 3, -1), inside[..., None]], -1).astype(np.float32)


def draw_pose(joints):
    """joints [B, 15, 3]: x, y in pixels (0..32) and visible (1), hidden (0.5: drawn at half strength) or absent (0)."""
    joints = joints.float()
    b, device = len(joints), joints.device
    centre = torch.arange(32, device=device) + 0.5
    at = torch.stack(torch.meshgrid(centre, centre, indexing="xy"), -1).view(1, -1, 2)  # [1, 1024, x y]
    out = torch.zeros(b, 3, 32 * 32, device=device)
    for (p, q), colour in zip(BONES, BONE_COLOURS):
        p, q = joints[:, JOINTS.index(p)], joints[:, JOINTS.index(q)]
        a, d = p[:, None, :2], (q - p)[:, None, :2]
        along = (((at - a) * d).sum(-1) / (d * d).sum(-1).clamp(min=1e-6)).clamp(0, 1)[..., None]
        near = ((at - a - along * d).norm(dim=-1) <= 0.71).float()
        strength = torch.minimum(p[:, 2], q[:, 2])[:, None, None]
        line = near[:, None] * strength * torch.tensor(colour, device=device).float()[None, :, None]
        out = torch.where((near * strength[:, 0] > 0)[:, None], line, out)  # later bones on top
    return out.view(b, 3, 32, 32)


def region_colours(regions):
    """Region numbers [B, 32, 32] (0: background, black) -> colours. They carry no meaning; these are fixed ones."""
    table = 0.15 + 0.85 * torch.rand(1, 256, 3, generator=torch.Generator().manual_seed(0))
    table[:, 0] = 0
    b = len(regions)
    table = table.expand(b, -1, -1).to(regions.device)
    return table.gather(1, regions.long().view(b, -1, 1).expand(-1, -1, 3)).transpose(1, 2).reshape(b, 3, 32, 32)


def enlarge(rgba, how=Image.Resampling.BICUBIC):
    """16 times, smoothly, on grey: these models are made for photographs and read hard pixels as flat tiles. Colour is
    weighted by alpha, so clear pixels leave no fringe."""
    colour = rgba.astype(np.float32)
    colour[..., :3] *= colour[..., 3:] / 255
    big = np.stack([np.asarray(Image.fromarray(colour[..., c]).resize((32 * SCALE,) * 2, how)) for c in range(4)], -1)
    page = big[..., :3] + (1 - (big[..., 3:] / 255).clip(0, 1)) * np.array((150, 155, 160), np.float32)
    return Image.fromarray(page.clip(0, 255).astype(np.uint8))


def cells(x):
    """[..., H, W] of an enlarged picture -> the mean of every sprite pixel."""
    x = F.interpolate(x[:, None].float(), size=(32 * SCALE,) * 2, mode="bilinear", align_corners=False)
    return F.avg_pool2d(x, SCALE)[:, 0]


def _pil():
    """The processor that resizes with Pillow, as for the training maps; with torchvision the result differs slightly."""
    import transformers

    return {"backend": "pil"} if int(transformers.__version__.split(".")[0]) >= 5 else {"use_fast": False}


class Depth:
    def __init__(self, source, device):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        name, options = source
        self.read, self.device = AutoImageProcessor.from_pretrained(name, **options, **_pil()), device
        self.model = AutoModelForDepthEstimation.from_pretrained(name, **options).to(device).eval()

    def __call__(self, rgba):
        d = self.model(**self.read(images=enlarge(rgba), return_tensors="pt").to(self.device)).predicted_depth
        d, inside = cells(d)[0].cpu().numpy(), rgba[..., 3] > 127
        low, high = d[inside].min(), d[inside].max()
        d = (np.where(inside, 0.1 + 0.9 * (d - low) / max(high - low, 1e-6), 0) * 255).round().astype(np.uint8)
        d, inside = (torch.from_numpy(v)[None, None].float() for v in (d, inside))
        return torch.cat([d / 255, inside, torch.zeros_like(d)], 1)


class Segmentation:
    """Regions from a point on every third pixel: masks SAM is sure of, without near copies, small ones on top."""

    def __init__(self, source, device):
        from transformers import Sam2Model

        name, options = source
        self.device = device
        self.model = Sam2Model.from_pretrained(name, **options).to(device).eval()

    def __call__(self, rgba):
        return region_colours(torch.from_numpy(self.regions(rgba))[None])

    def regions(self, rgba, sure=0.6, same=0.7, least=5):
        inside = rgba[..., 3] > 127
        ys, xs = np.nonzero(inside)
        pick = (ys % 3 == 1) & (xs % 3 == 1)
        if not pick.any():  # smaller than the grid
            return inside.astype(np.uint8)
        # the model's own preparation: 1024 px, ImageNet mean and spread
        page = torch.from_numpy(np.asarray(enlarge(rgba)).copy()).to(self.device).permute(2, 0, 1)[None].float() / 255
        page = F.interpolate(page, size=(1024, 1024), mode="bilinear", align_corners=False)
        mean, spread = (torch.tensor(v, device=self.device).view(1, 3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225)))
        points = torch.tensor(np.stack([xs[pick], ys[pick]], -1) + 0.5, device=self.device).float() * (1024 / 32)
        with torch.autocast("cuda", torch.bfloat16, enabled=page.is_cuda):
            out = self.model(pixel_values=(page - mean) / spread, input_points=points[None, :, None],
                             input_labels=torch.ones(1, len(points), 1, dtype=torch.int, device=self.device))
        masks, scores = out.pred_masks[0].flatten(0, 1).float(), out.iou_scores[0].flatten().float().cpu()
        found = (F.adaptive_avg_pool2d(masks.sigmoid(), 32).cpu().numpy() > 0.5) & inside
        kept = []
        for i in scores.argsort(descending=True).tolist():
            m = found[i]
            if scores[i] < sure or m.sum() < least:
                continue
            if all((m & k).sum() / (m | k).sum() < same for k in kept):
                kept.append(m)
        regions = inside.astype(np.uint8)  # 1: inside the shape, in no region of its own
        for n, m in enumerate(sorted(kept, key=lambda m: -m.sum())[:250]):
            regions[m] = n + 2
        return regions


class Pose:
    def __init__(self, source, device):
        import scipy  # noqa: F401 - the processor imports it late, with a less clear error
        from transformers import AutoImageProcessor, VitPoseForPoseEstimation

        name, options = source
        self.read, self.device = AutoImageProcessor.from_pretrained(name, **options, **_pil()), device
        self.model = VitPoseForPoseEstimation.from_pretrained(name, **options).to(device).eval()

    def __call__(self, rgba):
        """Found twice, on the smooth and on the hard-pixel enlargement: the surer one counts."""
        found = [self.find(rgba, how) for how in (Image.Resampling.BICUBIC, Image.Resampling.NEAREST)]
        return draw_pose(torch.from_numpy(max(found, key=lambda r: r[1])[0])[None])

    def find(self, rgba, how):
        ys, xs = np.nonzero(rgba[..., 3] > 127)
        x0, y0 = xs.min(), ys.min()
        box = [[[v * SCALE for v in (x0, y0, xs.max() + 1 - x0, ys.max() + 1 - y0)]]]
        given = self.read(enlarge(rgba, how), boxes=box, return_tensors="pt").to(self.device)
        out = self.model(**given, dataset_index=torch.zeros(1, dtype=torch.long, device=self.device))  # 0: its COCO head
        r = self.read.post_process_pose_estimation(out, boxes=box)[0][0]
        return coco_joints((r["keypoints"] / SCALE).cpu().numpy()), r["scores"].mean().item()


def coco_joints(k):
    """COCO's 17 points -> the 15 joints. Head: between eyes and ears. Neck: between the shoulders. The ankle point moves
    down 0.7 px, into the foot."""
    j = np.ones((15, 3), np.float32)
    j[0, :2], j[1, :2], j[2, :2] = k[1:5].mean(0), k[0], k[5:7].mean(0)
    for first, points in ((3, (6, 8, 10)), (6, (5, 7, 9)), (9, (12, 14, 16)), (12, (11, 13, 15))):
        j[first:first + 3, :2] = k[list(points)]
    j[[11, 14], 1] += 0.7
    j[:, :2] = j[:, :2].clip(0, 32)
    return j


ESTIMATORS = {"depth": Depth, "segmentation": Segmentation, "pose": Pose}


def inpaint(sprite, area):
    """area [B, 1, 32, 32]: 1 where the sprite is erased. Channels: red, green, blue, transparency (1 opaque), area."""
    left = shape(sprite) * (1 - area)
    return torch.cat([(sprite[:, :3] + 1) / 2 * left, left, area], 1)


def drawing(sprite):
    """A placeholder as the rough net reads it, [1, 4, 32, 32]: red, green, blue (0 where clear), and the filled shape."""
    inside = shape(sprite)
    return torch.cat([(sprite[:, :3] + 1) / 2 * inside, inside], 1)


def palette(colours):
    """colours [B, K, 3] in 0..1 -> [B, 125, 32, 32]: a 5x5x5 grid of colour space, the same at every pixel. Each colour is
    spread over the 8 grid points around it, so its value can be read back. The order of the colours makes no difference, and neither do repeats."""
    b, k = colours.shape[:2]
    at = colours.clamp(0, 1) * 4
    low = at.floor().clamp(max=3)
    share = at - low
    grid = torch.zeros(b, 125, device=colours.device)
    for corner in range(8):
        step = torch.tensor([corner >> 2 & 1, corner >> 1 & 1, corner & 1], device=colours.device)
        weight = torch.where(step.bool(), share, 1 - share).prod(-1)
        place = ((low + step) * torch.tensor([25, 5, 1], device=colours.device)).sum(-1).long()
        grid = grid.scatter_reduce(1, place, weight.to(grid), "amax")
    return grid[:, :, None, None].expand(-1, -1, 32, 32)


def colours_of(sprite, count=16, steps=8):
    """The sprite's own main colours, [1, count, 3] in 0..1: k-means in OKLab on the opaque pixels, starting from the colours
    furthest apart; each centre is then replaced by the sprite's own nearest colour. Fewer colours than `count`: repeats."""
    rgb = ((sprite[0, :3] + 1) / 2).flatten(1).T[shape(sprite).flatten().bool()]
    lab = oklab(rgb)
    centres, distance = [lab[lab[:, 0].argmin()]], None   # the darkest first
    for _ in range(count - 1):
        away = (lab - centres[-1]).norm(dim=-1)
        distance = away if distance is None else torch.minimum(distance, away)
        centres.append(lab[distance.argmax()])
    centres = torch.stack(centres)
    for _ in range(steps):
        mine = F.one_hot(torch.cdist(lab, centres).argmin(-1), count).to(lab)
        size = mine.sum(0)[:, None]
        centres = torch.where(size > 0, mine.T @ lab / size.clamp(min=1), centres)
    return rgb[torch.cdist(centres, lab).argmin(-1)][None]


# --- generate.py --control ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Spec:
    """One net and what it is given: made by make_control, used by attach."""

    path: Path
    kind: str
    strength: float
    source: torch.Tensor = None    # the sprite, [1, 4, 32, 32] in -1..1
    area: torch.Tensor = None      # inpaint: 1 where it is redrawn, [1, 1, 32, 32]
    colours: torch.Tensor = None   # palette: [K, 3] in 0..1
    start: float = 0.0             # the part of the drawing it works in: 0 is pure noise, 1 the finished sprite
    end: float = 1.0
    map: torch.Tensor = None       # the map itself, when it was given ready-made
    union: bool = False            # the net is the all-in-one one; its strength may be None until settle()


def read_meta(path):
    from safetensors import safe_open
    try:
        with safe_open(str(path), framework="pt") as f:
            return f.metadata() or {}
    except Exception as e:   # noqa: BLE001 - safetensors has an error type of its own
        raise ValueError(f"{path} is not a readable .safetensors file: {e}") from e


def read_kind(path, kind=None):
    """The kind of map a file was trained on, and whether it is the all-in-one net: then kind picks one of its kinds."""
    meta = read_meta(path)
    if meta.get("format_version") == UNION_FORMAT:
        kinds = meta["kinds"].split(",")
        if kind not in kinds:
            raise ValueError((f"{path} doesn't read {kind} maps. " if kind else f"{path} reads several kinds of map: say which one this is, "
                              "with --control-kind or kind=. ") + f"It reads {', '.join(kinds)}")
        return kind, True
    if meta.get("format_version") != FORMAT or meta.get("kind") not in STRENGTH:
        raise ValueError(f"{path} is not a Solstice ControlNet; they are at https://huggingface.co/ThalisAI/solstice-62m-controlnet")
    if kind not in (None, meta["kind"]):
        raise ValueError(f"{path} reads {meta['kind']} maps, not {kind}")
    return meta["kind"], False


def read_sprite(picture, lines=False):
    """A 32x32 picture with a transparent background (an image or a path) -> [1, 4, 32, 32] in -1..1. lines: it is a line
    drawing, for fill_drawing."""
    image = picture if isinstance(picture, Image.Image) else Image.open(picture)
    if image.size != (32, 32):
        raise ValueError(f"the control image must be a 32x32 sprite, not {image.width}x{image.height}")
    pixels = np.asarray(image.convert("RGBA"), np.float32) / 255
    pixels = torch.from_numpy(fill_drawing(pixels) if lines else pixels).permute(2, 0, 1)[None]
    opaque = (pixels[:, 3:] > 0.5).float()
    sprite = torch.cat([(pixels[:, :3] * 2 - 1) * opaque, opaque * 2 - 1], 1)
    if not (sprite[:, 3] < 0).any() or not (sprite[:, 3] > 0).any():
        raise ValueError("the control image needs a transparent background and a visible sprite (for a line drawing on white, give "
                         "edge or scribble --control-lines)")
    return sprite


def read_area(mask=None, box=None):
    """What inpaint redraws, from a 32x32 picture (white: redraw) or a box (left, top, right, bottom) -> [1, 1, 32, 32]."""
    if (mask is None) == (box is None):
        raise ValueError("an inpaint net needs a mask or a box (one of them): the area to redraw")
    area = torch.zeros(1, 1, 32, 32)
    if box is not None:
        left, top, right, bottom = box
        if not (0 <= left < right <= 32 and 0 <= top < bottom <= 32):
            raise ValueError("the box is left, top, right, bottom, in pixels from 0 to 32")
        area[..., top:bottom, left:right] = 1
        return area
    image = (mask if isinstance(mask, Image.Image) else Image.open(mask)).convert("RGBA")
    if image.size != (32, 32):
        raise ValueError(f"the control mask must be 32x32, not {image.width}x{image.height}")
    page = Image.new("RGBA", image.size, "black")
    page.alpha_composite(image)
    area[0, 0] = torch.from_numpy(np.array(page.convert("L")) > 127).float()
    if not area.any():
        raise ValueError("the control mask has no white pixels: white is the area to redraw")
    return area


LAYOUT = {
    "edge": "red 255 on the lines and green 255 on the sprite's whole filled shape, lines included; blue 0",
    "scribble": "red 255 on the lines; green and blue 0",
    "depth": "green 255 on the sprite's filled shape, red from 26 (far) to 255 (near) inside it; blue 0",
    "segmentation": "one flat colour per part with red, green and blue all 38 or more; black background",
    "pose": "a stick figure in the bone colours (BONE_COLOURS in solstice_control.py), full or half strength; black background",
    "inpaint": "RGBA; the sprite outside the area, and magenta at half opacity where it is redrawn",
    "palette": "RGBA; 4 to 16 flat colours, clear elsewhere",
    "rough": "RGBA; your placeholder in flat colours, clear elsewhere, without soft edges",
}


def read_ready_map(picture, kind):
    """A finished map of `kind`, as a 32x32 picture (an image or a path) in LAYOUT -> what the net reads, [1, channels, 32, 32], or
    for palette its colours [K, 3]. The same pictures and checks as in our ComfyUI nodes. Two levels of 255 are allowed for."""
    image = picture if isinstance(picture, Image.Image) else Image.open(picture)
    if image.size != (32, 32):
        raise ValueError(f"a control map must be 32x32, not {image.width}x{image.height}. To make one from a sprite, use the control image")
    rgba = kind in ("inpaint", "palette", "rough")
    x = torch.from_numpy(np.array(image.convert("RGBA" if rgba else "RGB"), np.float32) / 255).permute(2, 0, 1)[None]
    slack = 2.01 / 255
    wrong = ValueError(f"this isn't {'an' if kind in ('edge', 'inpaint') else 'a'} {kind} map. It needs: {LAYOUT[kind]}. To make one from a "
                       "sprite, use the control image")

    def flat(v):   # every value 0 or 1
        return bool((torch.minimum(v.abs(), (v - 1).abs()) <= slack).all())

    def empty(v):
        return bool((v.abs() <= slack).all())

    if rgba:
        rgb, alpha = x[:, :3], x[:, 3:]
        inside = (alpha > 0.5).float()
        if "A" not in image.getbands() and "transparency" not in image.info:
            raise wrong
        if kind == "inpaint":
            area = ((alpha - 0.5).abs() <= slack).float()
            marked = ((rgb - torch.tensor((1.0, 0.0, 1.0)).view(1, 3, 1, 1)).abs().amax(1, keepdim=True) <= slack) | (area == 0)
            if not area.any() or not marked.all() or not flat(alpha * (1 - area)):
                raise wrong
            left = inside * (1 - area)
            return torch.cat([rgb * left, left, area], 1)
        if not inside.any() or not flat(alpha):
            raise wrong
        if kind == "rough":
            return torch.cat([rgb * inside, inside], 1)
        colours = torch.unique(rgb[0][:, inside[0, 0] > 0].T, dim=0)
        if not 4 <= len(colours) <= 16:
            raise wrong
        return colours
    (r, g, b), drawn = x[0], x[0].amax(0) > slack
    if kind == "edge":
        ok = flat(r) and flat(g) and empty(b) and not ((r > 0.5) & (g < 0.5)).any()
    elif kind == "scribble":
        ok = flat(r) and empty(g) and empty(b)
    elif kind == "depth":
        ok = flat(g) and empty(b) and empty(r[g < 0.5]) and bool((r[g > 0.5] >= 0.1 - slack).all())
    elif kind == "segmentation":
        ok = bool((x[0].amin(0)[drawn] >= 0.15 - slack).all())
    else:
        colours = torch.tensor([(0, 0, 0), *BONE_COLOURS]).float()
        off = (x[0].permute(1, 2, 0)[..., None, :] - torch.cat([colours, colours / 2])).abs().amax(-1).amin(-1)
        ok = bool((off <= slack).all()) and not (empty(g) and empty(b))   # red alone is a scribble map
    if not ok or not drawn.any():
        raise wrong
    return x


def make_control(path, image=None, mask=None, box=None, colours=None, strength=None, start=0.0, end=1.0, lines=False, kind=None,
                 map=None):   # noqa: A002 - the option's name
    """A ControlNet for generate(control=...).

    image: the 32x32 sprite the map is made from, or for rough the placeholder itself (a PIL image or a path). mask or box: what an inpaint net redraws. colours:
    for a palette net, 4 to 16 of them as for --palette (or give image, and its own main colours are used). strength: default
    the one recommended for the net's kind (STRENGTH). start, end: the part of the drawing the net works in, from 0 (noise) to 1
    (finished): end=0.5 leaves it out of the second half. lines: for edge and scribble, image is a line drawing, dark on white or
    transparent, and is filled up to its outline first.

    kind: for the all-in-one net, which of its kinds this map is. Two specs with that net share one pass and so one strength:
    give it to either, or leave it out for the recommended one. map: a finished map, as a picture in the net's own layout
    (LAYOUT), instead of an image to make it from."""
    kind, union = read_kind(path, kind)
    if not 0 <= start < end <= 1:
        raise ValueError("a net's start and end are parts of the drawing, from 0 to 1, and the start comes first")
    if kind != "inpaint" and (mask is not None or box is not None):
        raise ValueError(f"a mask or a box is for inpaint nets; this is a net for {kind}")
    if kind != "palette" and colours is not None:
        raise ValueError(f"control colours are for palette nets; this is a net for {kind}")
    if lines and kind not in ("edge", "scribble"):
        raise ValueError(f"a line drawing is for edge and scribble nets; this is a net for {kind}")
    usual = (None if union else STRENGTH[kind]) if strength is None else strength
    if map is not None:
        if any(v is not None for v in (image, mask, box, colours)) or lines:
            raise ValueError("a ready-made control map goes alone: leave out the control image, mask, box, colours and lines")
        ready = read_ready_map(map, kind)
        source, area = None, ready[:, 4:] if kind == "inpaint" else None
        if kind == "inpaint":
            source = torch.cat([(ready[:, :3] * 2 - 1) * ready[:, 3:4], ready[:, 3:4] * 2 - 1], 1)
        return Spec(Path(path), kind, usual, source, area, ready if kind == "palette" else None, start, end,
                    None if kind == "palette" else ready, union)
    if image is None and (kind != "palette" or colours is None):
        raise ValueError("a palette net needs colours, or an image to take them from" if kind == "palette" else
                         "a rough net needs a placeholder: the shape in flat colours" if kind == "rough" else
                         f"a net for {kind} needs the sprite its map is made from")
    if image is not None and colours is not None:
        raise ValueError("give a palette net colours or an image, not both")
    source = None if image is None else read_sprite(image, lines)
    if colours is not None:
        colours = parse_palette(colours)
        if not 4 <= len(colours) <= 16:
            raise ValueError(f"a palette net takes 4 to 16 colours, not {len(colours)}")
    elif kind == "palette":
        colours = colours_of(source)[0]
    area = read_area(mask, box) if kind == "inpaint" else None
    return Spec(Path(path), kind, usual, source, area, colours, start, end, union=union)


def settle(specs):
    """specs with the strength of the all-in-one net filled in: one for all its maps. Alone, each kind has its own
    (UNION_STRENGTH). For two or more maps it is 1.0, or 1.2 with a pose among them."""
    done = []
    for spec in specs:
        if spec.union:
            mine = [s for s in specs if s.union and s.path == spec.path]
            kinds, given = [s.kind for s in mine], {s.strength for s in mine} - {None}
            if len(set(kinds)) < len(kinds):
                raise ValueError(f"{spec.path.name} takes one map of each kind, and {spec.kind} is given twice")
            if len(given) > 1:
                raise ValueError(f"{spec.path.name} reads its maps in one pass, so they share one strength: give it once")
            usual = UNION_STRENGTH[spec.kind] if len(mine) == 1 else 1.2 if "pose" in kinds else 1.0
            spec = replace(spec, strength=given.pop() if given else usual)
        done.append(spec)
    return done


@torch.inference_mode()
def make_map(spec, device="cpu"):
    """The map the net reads, [1, channels, 32, 32]."""
    if spec.map is not None:
        return spec.map.to(device)
    if spec.kind == "palette":
        return palette(spec.colours[None].to(device))
    source = spec.source.to(device)
    if spec.kind == "inpaint":
        return inpaint(source, spec.area.to(device))
    if spec.kind in MODELS:
        name, revision = MODELS[spec.kind]
        rgba = torch.cat([(source[0, :3] + 1) * 127.5 * shape(source)[0], shape(source)[0] * 255])
        make = ESTIMATORS[spec.kind]((name, {"revision": revision}), device)
        return make(rgba.round().to(torch.uint8).permute(1, 2, 0).cpu().numpy())
    return {"edge": edge, "scribble": scribble, "rough": drawing}[spec.kind](source)


class KeepRest:
    """Inpaint's sampler hook: outside the area, the model's estimate is the source at every step, and so is the finished
    sprite. inner: another hook (generate.py --palette), applied first, so it only changes the area."""

    def __init__(self, source, area, inner=None):
        self.source, self.area, self.inner = source, area, inner

    def keep(self, x):
        return torch.where(self.area.to(x) > 0, x, self.source.to(x))

    def __call__(self, estimate, t):
        return self.keep(estimate if self.inner is None else self.inner(estimate, t))

    def finish(self, x):
        return self.keep(x if self.inner is None else self.inner.finish(x))


@torch.inference_mode()
def attach(backend, specs, hook=None):
    """Put the net, or each of a list of nets, on a PyTorch backend -> the hook for generate.sample(palette=...). hook: the one
    it would have had. Several nets add up: each one's features go to the same places in the model. Maps for the same all-in-one
    net go through it together."""
    from safetensors.torch import load_file
    specs = settle([specs] if isinstance(specs, Spec) else list(specs))
    if not hasattr(backend, "model") or getattr(backend, "engine", None) is not None or getattr(backend, "compiled", False) \
            or getattr(backend, "cuda_graph", False):
        raise ValueError("a ControlNet needs a .safetensors model with the torch engine, without --compile and --cuda-graph")
    if sum(spec.kind == "inpaint" for spec in specs) > 1:
        raise ValueError("only one inpaint net at a time: each keeps everything outside its own area. Give one net both areas in a mask")
    joined = {}   # the all-in-one nets so far: path -> UnionControl
    for spec in specs:
        if spec.kind == "inpaint":
            hook = KeepRest(spec.source, spec.area, hook)
        drawn = make_map(spec, backend.device).to(backend.device)
        if spec.path in joined:
            joined[spec.path].map[spec.kind], joined[spec.path].spans[spec.kind] = drawn, (spec.start, spec.end)
            continue
        state = load_file(str(spec.path))
        if spec.union:
            branch = UnionBranch(backend.model, {k: state[f"readers.{k}.0.weight"].shape[1] for k in read_meta(spec.path)["kinds"].split(",")})
        else:
            hidden, channels = state["read_map.0.weight"].shape[:2]
            branch = Branch(backend.model, channels, hidden)
        try:
            branch.load_state_dict(state)
        except RuntimeError as e:
            raise ValueError(f"{spec.path.name} doesn't fit this model; the nets are for Solstice 62M 1.0 (d62-1224): {e}") from e
        branch = branch.to(backend.device).eval().requires_grad_(False)
        control = (UnionControl if spec.union else Control)(backend.model, branch)
        control.strength = spec.strength
        if spec.union:
            control.map, control.spans, joined[spec.path] = {spec.kind: drawn}, {spec.kind: (spec.start, spec.end)}, control
        else:
            control.map, control.start, control.end = drawn, spec.start, spec.end
    return hook
