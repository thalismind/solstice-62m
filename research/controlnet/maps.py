"""The maps the nets are trained on, one kind per net, each made from a finished 32x32 sprite.

  edge          computed here: a one-pixel line around the shape and wherever neighbouring colours differ clearly
  scribble      computed here: the outline and the longer inner lines; in training, shifted and broken as by an unsteady hand
  depth         Depth Anything V2 Small on the enlarged sprite, stretched over the sprite's own range (nearest is 1)
  segmentation  SAM 2.1 regions, without names, each in a colour of its own
  pose          15 joints, drawn as a stick figure; marked by hand or found by ViTPose+

Every map is [B, 3, 32, 32] in 0..1. The second channel of edge and depth is the filled shape. estimate.py writes the files
that depth, segmentation and pose read.
"""
import numpy as np
import torch
import torch.nn.functional as F

KINDS = ("edge", "scribble", "depth", "segmentation", "pose")
STORED = ("depth", "segmentation", "pose")
JOINTS = ("head", "nose", "neck", "r_shoulder", "r_elbow", "r_hand", "l_shoulder", "l_elbow", "l_hand", "r_hip", "r_knee",
          "r_foot", "l_hip", "l_knee", "l_foot")
BONES = (("neck", "head"), ("head", "nose"), ("neck", "r_shoulder"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_hand"),
         ("neck", "l_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_hand"), ("neck", "r_hip"), ("r_hip", "r_knee"),
         ("r_knee", "r_foot"), ("neck", "l_hip"), ("l_hip", "l_knee"), ("l_knee", "l_foot"))
# one colour a bone: reds and yellows for the character's own right, blues and greens for its left
BONE_COLOURS = ((1, 1, 1), (1, 0, 1), (1, .5, 0), (1, .25, 0), (1, 0, 0), (0, .5, 1), (0, .25, 1), (0, 0, 1), (1, 1, 0),
                (.8, .8, 0), (.6, .6, 0), (0, 1, 1), (0, .8, .6), (0, .6, .3))
MIRRORED = [JOINTS.index({"r_": "l_", "l_": "r_"}.get(j[:2], j[:2]) + j[2:]) for j in JOINTS]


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


def edge(sprite):
    inside = shape(sprite)
    lines = torch.maximum(outline(inside), inner_lines(sprite))
    return torch.cat([lines, inside, torch.zeros_like(inside)], 1)


def scribble(sprite, generator=None):
    """Lines only, no filled shape: the outline and the longer inner lines, pushed up to a pixel or so off their place by a
    smooth random field, and with a few gaps. Without a generator: the same lines, unmoved and unbroken."""
    lines = torch.maximum(outline(shape(sprite)), long_lines(inner_lines(sprite, 0.8)))
    if generator is not None:
        b, device = len(sprite), sprite.device
        push = F.interpolate(torch.randn(b, 2, 5, 5, generator=generator), size=(32, 32), mode="bicubic", align_corners=True)
        y, x = torch.meshgrid(torch.arange(32.0), torch.arange(32.0), indexing="ij")
        grid = torch.stack([x, y], -1)[None] + 0.8 * push.permute(0, 2, 3, 1).clamp(-1.9, 1.9)
        lines = F.grid_sample(lines, ((grid + 0.5) / 16 - 1).to(device), mode="nearest", align_corners=False)
        gaps = F.interpolate(torch.rand(b, 1, 11, 11, generator=generator), size=(32, 32), mode="nearest") < 0.06
        lines = lines * ~gaps.to(device)
    return torch.cat([lines, torch.zeros_like(lines), torch.zeros_like(lines)], 1)


def long_lines(lines, least=5):
    """Drop lines of fewer than `least` connected pixels."""
    b = len(lines)
    label = torch.arange(1, 32 * 32 + 1, device=lines.device).float().view(1, 1, 32, 32) * lines
    for _ in range(64):   # long enough for the lines of a 32 px sprite; a longer one only counts as several long ones
        label = F.max_pool2d(label, 3, 1, 1) * lines
    flat = label.view(b, -1).long()
    size = torch.zeros(b, 32 * 32 + 1, device=lines.device).scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float))
    return lines * (size.gather(1, flat).view_as(lines) >= least)


def draw_pose(joints):
    """joints [B, 15, 3]: x, y in pixels (0..32) and visible (1), hidden (0.5: drawn at half strength) or absent (0)."""
    joints = joints.float()
    b, device = len(joints), joints.device
    centre = torch.arange(32, device=device) + 0.5
    at = torch.stack(torch.meshgrid(centre, centre, indexing="xy"), -1).view(1, -1, 2)   # [1, 1024, x y]
    out = torch.zeros(b, 3, 32 * 32, device=device)
    for (p, q), colour in zip(BONES, BONE_COLOURS):
        p, q = joints[:, JOINTS.index(p)], joints[:, JOINTS.index(q)]
        a, d = p[:, None, :2], (q - p)[:, None, :2]
        along = (((at - a) * d).sum(-1) / (d * d).sum(-1).clamp(min=1e-6)).clamp(0, 1)[..., None]
        near = ((at - a - along * d).norm(dim=-1) <= 0.71).float()
        strength = torch.minimum(p[:, 2], q[:, 2])[:, None, None]
        line = near[:, None] * strength * torch.tensor(colour, device=device).float()[None, :, None]
        out = torch.where((near * strength[:, 0] > 0)[:, None], line, out)   # later bones on top
    return out.view(b, 3, 32, 32)


class Maps:
    """Maps for rows of a data set. kind: one of KINDS. file: estimate.py's .npz for the STORED kinds; names: the data set's
    sprites, in order. Rows the file has no map for are in `missing`: leave them out of the training."""

    def __init__(self, kind, file=None, names=()):
        self.kind, self.stored, self.missing = kind, None, []
        if kind not in KINDS:
            raise SystemExit(f"map kind {kind}: choose {', '.join(KINDS)}")
        if kind in STORED:
            if not file:
                raise SystemExit(f"{kind} maps are estimated first: give --maps FILE (see estimate.py)")
            with np.load(file) as z:
                if str(z["kind"]) != kind:
                    raise SystemExit(f"{file} holds {z['kind']} maps, not {kind}")
                row = {n: i for i, n in enumerate(z["names"].tolist())}
                self.missing = [i for i, n in enumerate(names) if n not in row]
                data = z["maps"]
                self.stored = torch.from_numpy(np.stack([data[row[n]] if n in row else np.zeros_like(data[0]) for n in names]))

    def keep(self, rows):
        """Only these rows, in this order, as the data set itself is split."""
        if self.stored is not None:
            self.stored = self.stored[torch.as_tensor(rows)]
        return self

    def get(self, sprites, rows=None, flip=None, generator=None):
        """The maps of `sprites` (already mirrored where flip is set); rows: their places in the data set. generator: the
        random parts (the scribble's hand, the regions' colours); None gives the same maps every time."""
        device = sprites.device
        if self.kind == "edge":
            return edge(sprites)
        if self.kind == "scribble":
            return scribble(sprites, generator)
        data = self.stored[rows].to(device)
        flip = torch.zeros(len(data), dtype=torch.bool) if flip is None else flip
        turn = flip.to(device)
        if self.kind == "pose":
            other = data[:, MIRRORED].clone()
            other[..., 0] = 32 - other[..., 0]
            return draw_pose(torch.where(turn[:, None, None], other, data))
        data = torch.where(turn[:, None, None], data.flip(-1), data)
        if self.kind == "depth":
            return torch.cat([data[:, None].float() / 255, shape(sprites), torch.zeros_like(data[:, None].float())], 1)
        return region_colours(data, generator)


def region_colours(regions, generator=None):
    """Region numbers [B, 32, 32] (0: background, black) -> colours. The colours carry no meaning, so training draws new ones
    every time and the net can only read the borders and what belongs together."""
    b = len(regions)
    g = generator or torch.Generator().manual_seed(0)
    table = 0.15 + 0.85 * torch.rand(b if generator else 1, 256, 3, generator=g)
    table[:, 0] = 0
    table = table.expand(b, -1, -1).to(regions.device)
    return table.gather(1, regions.long().view(b, -1, 1).expand(-1, -1, 3)).transpose(1, 2).reshape(b, 3, 32, 32)
