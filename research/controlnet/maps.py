"""The maps the nets are trained on, one kind per net, each made from a finished 32x32 sprite.

  edge          computed here: a one-pixel line around the shape and wherever neighbouring colours differ clearly
  scribble      computed here: the outline and the longer inner lines; in training, shifted and broken as by an unsteady hand
  depth         Depth Anything V2 Small on the enlarged sprite, stretched over the sprite's own range (nearest is 1)
  segmentation  SAM 2.1 regions, without names, each in a colour of its own
  pose          15 joints, drawn as a stick figure; marked by hand or found by ViTPose+

  inpaint       the sprite with an area erased, and the area: 5 channels
  palette       4 to 16 colours without any shape or position: 125 channels, the same value at every pixel
  view          another view of the same character in the same outfit, as it is: 4 channels, -1..1. The net looks at it
  view-map      the same, but added to the net's input like a map, for comparison
  rough         a flat, blocky placeholder for the sprite: its colours and its shape, 4 channels; in training, a new one each time

Every map is [B, 3, 32, 32] in 0..1, except for these last kinds (see CHANNELS). The second channel of edge and depth is
the filled shape. estimate.py writes the files that depth, segmentation and pose read. Inpaint and rough can use a
segmentation file, to erase or simplify whole parts.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from palette import oklab  # noqa: E402

KINDS = ("edge", "scribble", "depth", "segmentation", "pose", "inpaint", "palette", "view", "view-map", "rough")   # one net each
CHANNELS = {"inpaint": 5, "palette": 125, "view": 4, "view-map": 4, "rough": 4}   # all others: 3
UNION = ("edge", "scribble", "depth", "segmentation", "pose", "inpaint", "rough")   # what one net for all of them reads
STORED = ("depth", "segmentation", "pose")
PARTS = ("inpaint", "rough")   # can read a segmentation file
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


# --- inpaint -------------------------------------------------------------------------------------------------------------

def inpaint(sprite, area):
    """area [B, 1, 32, 32]: 1 where the sprite is erased. Channels: red, green, blue, transparency (1 opaque), area."""
    left = shape(sprite) * (1 - area)
    return torch.cat([(sprite[:, :3] + 1) / 2 * left, left, area], 1)


def erased_areas(sprite, generator=None, regions=None):
    """Random areas to erase, [B, 1, 32, 32]: whole parts (40%, needs regions: region numbers [B, 32, 32]), boxes (30%, or
    70% without regions), everything on one side of a line (20%) or the whole canvas (10%). A part is erased as its
    bounding box with 1 to 4 pixels of room, so that the area doesn't give its old outline away."""
    g = generator or torch.Generator().manual_seed(0)
    inside = shape(sprite)[:, 0].bool().cpu().numpy()
    regions = None if regions is None else regions.cpu().numpy()
    draw = lambda low, high: low + (high - low) * torch.rand((), generator=g).item()
    whole = lambda low, high: int(torch.randint(low, high + 1, (), generator=g))
    out = np.zeros((len(inside), 32, 32), np.float32)
    for i, body in enumerate(inside):
        ys, xs = np.nonzero(body)
        top, bottom, left, right = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) if len(ys) else (0, 32, 0, 32)
        tall, wide, kind = bottom - top, right - left, draw(0, 1)
        if kind >= 0.9:
            out[i] = 1
        elif kind >= 0.7:
            part, side = draw(0.25, 0.6), whole(0, 3)
            if side == 0:
                out[i, :top + round(part * tall)] = 1
            elif side == 1:
                out[i, bottom - round(part * tall):] = 1
            elif side == 2:
                out[i, :, :left + round(part * wide)] = 1
            else:
                out[i, :, right - round(part * wide):] = 1
        else:
            part = None
            if kind < 0.4 and regions is not None:
                part = some_parts(regions[i], whole)
            if part is not None:
                ys, xs = np.nonzero(part)
                out[i, max(ys.min() - whole(1, 4), 0):ys.max() + 1 + whole(1, 4), max(xs.min() - whole(1, 4), 0):xs.max() + 1 + whole(1, 4)] = 1
            else:
                h, w = max(3, round(draw(0.25, 0.75) * tall)), max(3, round(draw(0.25, 0.75) * wide))
                y, x = round(draw(top, bottom) - h / 2), round(draw(left, right) - w / 2)
                out[i, max(y, 0):max(y + h, 1), max(x, 0):max(x + w, 1)] = 1
    return torch.from_numpy(out)[:, None].to(sprite)


def some_parts(regions, whole, least=12):
    """One region of at least `least` pixels and up to two that touch it, as one mask; None if there is none."""
    numbers, sizes = np.unique(regions[regions > 0], return_counts=True)
    numbers = numbers[sizes >= least]
    if not len(numbers):
        return None
    part = regions == numbers[whole(0, len(numbers) - 1)]
    for _ in range(whole(0, 2)):
        wider = np.pad(part, 1)
        wider = wider[1:-1, 1:-1] | wider[:-2, 1:-1] | wider[2:, 1:-1] | wider[1:-1, :-2] | wider[1:-1, 2:]
        near = np.setdiff1d(np.unique(regions[wider & ~part]), [0])
        if len(near):
            part = part | (regions == near[whole(0, len(near) - 1)])
    return part


# --- palette -------------------------------------------------------------------------------------------------------------

def palette(colours, present=None):
    """colours [B, K, 3] in 0..1 -> [B, 125, 32, 32]: a 5x5x5 grid of colour space, the same at every pixel. Each colour is
    spread over the 8 grid points around it, so its value can be read back. present [B, K]: which of the K count.
    The order of the colours makes no difference, and neither do repeats."""
    b, k = colours.shape[:2]
    at = colours.clamp(0, 1) * 4
    low = at.floor().clamp(max=3)
    share = at - low
    grid = torch.zeros(b, 125, device=colours.device)
    for corner in range(8):
        step = torch.tensor([corner >> 2 & 1, corner >> 1 & 1, corner & 1], device=colours.device)
        weight = torch.where(step.bool(), share, 1 - share).prod(-1)
        if present is not None:
            weight = weight * present
        place = ((low + step) * torch.tensor([25, 5, 1], device=colours.device)).sum(-1).long()
        grid = grid.scatter_reduce(1, place, weight.to(grid), "amax")
    return grid[:, :, None, None].expand(-1, -1, 32, 32)


def colours_of(sprite, count, steps=8):
    """count [B]: how many colours to find in each sprite (at most 16) -> colours [B, 16, 3] in 0..1 and which of them count
    [B, 16]. K-means in OKLab on the opaque pixels, starting from the colours furthest apart; each centre is then replaced
    by the sprite's own nearest colour."""
    b, rgb = len(sprite), ((sprite[:, :3] + 1) / 2).flatten(2).transpose(1, 2)
    inside = shape(sprite).flatten(1).bool()
    lab, rows = oklab(rgb), torch.arange(b, device=sprite.device)
    distance = torch.where(inside, 2 - lab[..., 0], torch.full_like(lab[..., 0], -1))   # the darkest first
    centres = []
    for k in range(16):
        centres.append(lab[rows, distance.argmax(1)])
        away = (lab - centres[-1][:, None]).norm(dim=-1)
        distance = torch.where(inside, away if k == 0 else torch.minimum(distance, away), distance)
    centres, present = torch.stack(centres, 1), torch.arange(16, device=sprite.device)[None] < count.to(sprite.device)[:, None]
    for _ in range(steps):
        apart = torch.cdist(lab, centres).masked_fill(~present[:, None], float("inf"))
        mine = F.one_hot(apart.argmin(-1), 16).to(lab) * inside[..., None]
        size = mine.sum(1)[..., None]
        centres = torch.where(size > 0, mine.transpose(1, 2) @ lab / size.clamp(min=1), centres)
    apart = torch.cdist(centres, lab).masked_fill(~inside[:, None], float("inf"))
    nearest = apart.argmin(-1)
    return rgb.gather(1, nearest[..., None].expand(-1, -1, 3)), present


def swatches(colours, present=None):
    """A picture of each palette, [B, 3, 32, 32]: for sheets, the nets never see it."""
    b, k = colours.shape[:2]
    out = torch.zeros(b, 3, 32, 32, device=colours.device)
    for i in range(b):
        found = colours[i] if present is None else colours[i][present[i]]
        for j, colour in enumerate(found[:16]):
            y, x = divmod(j, 4)
            out[i, :, y * 8:y * 8 + 8, x * 8:x * 8 + 8] = colour[:, None, None]
    return out


# --- rough art -----------------------------------------------------------------------------------------------------------

def drawing(sprite):
    """A picture as the rough net reads it, [B, 4, 32, 32] in 0..1: red, green, blue (0 where clear), and the filled shape."""
    inside = shape(sprite)
    return torch.cat([(sprite[:, :3] + 1) / 2 * inside, inside], 1)


def dark_lines(sprite):
    """The outline and the inner lines where they are darker than most of the sprite. None if that is the whole sprite."""
    inside, light = shape(sprite), ((sprite[:, :3] + 1) / 2).mean(1, keepdim=True)
    total = lambda v: v.sum((1, 2, 3), keepdim=True)
    lines = torch.maximum(outline(inside), inner_lines(sprite)) * (light < 0.8 * total(light * inside) / total(inside).clamp(min=1))
    return lines * (total(inside - lines) > 0)


def spread(rgb, known, inside):
    """Fill the pixels of `inside` that aren't `known` with the mean colour of their nearest known neighbours."""
    for _ in range(32):
        empty = inside * (1 - known)
        if not empty.any():
            break
        near = F.avg_pool2d(known, 3, 1, 1)
        mean = F.avg_pool2d(rgb * known, 3, 1, 1) / near.clamp(min=1e-6)
        new = empty * (near > 0)
        rgb, known = torch.where(new > 0, mean, rgb), known + new
        if not new.any():
            break
    return rgb


def pieces(labels):
    """Label numbers [B, 32, 32] (0: nothing) -> a number of its own for every connected piece of one label, 0 stays 0."""
    b = len(labels)
    own = np.arange(1, 32 * 32 + 1).reshape(1, 32, 32) * (labels > 0)
    same_y, same_x = labels[:, 1:] == labels[:, :-1], labels[:, :, 1:] == labels[:, :, :-1]
    for _ in range(32 * 32):
        new = own.copy()
        new[:, 1:] = np.maximum(new[:, 1:], own[:, :-1] * same_y)
        new[:, :-1] = np.maximum(new[:, :-1], new[:, 1:] * same_y)
        new[:, :, 1:] = np.maximum(new[:, :, 1:], new[:, :, :-1] * same_x)
        new[:, :, :-1] = np.maximum(new[:, :, :-1], new[:, :, 1:] * same_x)
        if (new == own).all():
            break
        own = new
    return own.reshape(b, 32, 32)


def join(parts, kept):
    """Give the pixels of all other parts of a [32, 32] map to the kept part that touches them. What touches none gets 0."""
    out = np.where(np.isin(parts, kept), parts, 0)
    for _ in range(64):
        wide = np.pad(out, 1)
        near = np.stack([wide[:-2, 1:-1], wide[2:, 1:-1], wide[1:-1, :-2], wide[1:-1, 2:]]).max(0)
        new = np.where((out == 0) & (parts > 0), near, out)
        if (new == out).all():
            break
        out = new
    return out


def simple_shape(part, oval, grow=1.0):
    """The rectangle or oval, turned if need be, with the place, size and slant of a [32, 32] mask."""
    ys, xs = np.nonzero(part)
    centre = np.array([ys.mean(), xs.mean()])
    spread_ = np.cov(np.stack([ys, xs]), bias=True) + np.eye(2) / 12
    sizes, axes = np.linalg.eigh(spread_)
    if sizes[1] < 1.3 * sizes[0]:   # no clear direction: keep it upright
        sizes, axes = np.diag(spread_), np.eye(2)
    at = (np.stack(np.mgrid[:32, :32], -1) - centre) @ axes / np.sqrt(sizes) / grow
    return (at ** 2).sum(-1) <= 4 if oval else (np.abs(at) <= np.sqrt(3)).all(-1)


def rough(sprites, generator=None, regions=None):
    """Placeholder art for finished sprites, as `drawing` gives it. How simple it is, is drawn anew for every sprite: 2 to 8
    colours, and parts below 3 to 30 pixels join a neighbour. The dark outline goes first. Then each part (a patch of one colour or,
    for half of the sprites that have regions [B, 32, 32], a region) is painted in one flat colour, in one of three ways:

      40%  as it is
      40%  as a rectangle or an oval of its size and slant, the large ones first
      20%  in square cells of 2 to 6 pixels

    Parts move by up to a pixel, and their colours are a little off."""
    g = generator or torch.Generator().manual_seed(0)
    draw = np.random.default_rng(torch.randint(2 ** 31, (), generator=g).item())
    x, b = sprites.detach().float().cpu(), len(sprites)
    inside, rgb = shape(x), (x[:, :3] + 1) / 2
    lines = dark_lines(x)
    plain = spread(rgb * inside, inside - lines, inside)
    body = F.avg_pool2d(inside, 3, 1, 1).clamp(min=1e-6)
    soft = torch.where(inside > 0, F.avg_pool2d(plain * inside, 3, 1, 1) / body, plain)
    simple = draw.uniform(0, 1, b)
    colours, present = colours_of(torch.cat([soft * 2 - 1, inside * 2 - 1], 1), torch.from_numpy(np.rint(8 - 6 * simple)).long())
    apart = torch.cdist(oklab(soft.flatten(2).transpose(1, 2)), oklab(colours)).masked_fill(~present[:, None], float("inf"))
    labels = (apart.argmin(-1).view(b, 32, 32) + 1).numpy() * (inside[:, 0].numpy() > 0)
    if regions is not None:
        regions = np.asarray(regions).astype(int)
        use = (draw.uniform(size=b) < 0.5) & ((regions > 1).sum((1, 2)) > 0)
        labels = np.where(use[:, None, None], regions * (labels > 0), labels)
    parts, plain = pieces(labels), plain.permute(0, 2, 3, 1).numpy()
    out = np.zeros((b, 32, 32, 4), np.float32)
    for i in range(b):
        numbers, sizes = np.unique(parts[i][parts[i] > 0], return_counts=True)
        if not len(numbers):
            continue
        kept = numbers[np.argsort(-sizes)][:max(1, int((sizes >= 3 + 27 * simple[i]).sum()))]
        joined, paint, way = join(parts[i], kept), out[i], draw.uniform()
        shade, vivid = draw.normal(0, 0.03), draw.uniform(0.9, 1.3)
        for n, number in enumerate(kept):
            colour, part = np.median(plain[i][parts[i] == number], 0), joined == number
            colour = np.clip(colour.mean() + (colour - colour.mean()) * vivid + shade + draw.normal(0, 0.03, 3), 0, 1)
            if n == 0 and way < 0.4:   # a moved part leaves no hole
                paint[joined > 0] = [*colour, 1]
            if 0.4 <= way < 0.8:
                part = simple_shape(part, draw.uniform() < 0.5, draw.uniform(0.9, 1.1))
            move = draw.integers(-1, 2, 2)
            ys, xs = np.nonzero(part)
            ys, xs = ys + move[0], xs + move[1]
            on = (ys >= 0) & (ys < 32) & (xs >= 0) & (xs < 32)
            paint[ys[on], xs[on]] = [*colour, 1]
        if way >= 0.8:
            out[i] = in_cells(paint, int(draw.integers(2, 7)), draw.integers(0, 6, 2))
    out = torch.from_numpy(out).permute(0, 3, 1, 2)
    return out.to(sprites)


def in_cells(paint, size, start):
    """Every square cell in its most frequent colour, or clear if more than half of it is."""
    out = np.zeros_like(paint)
    for y in range(-int(start[0]) % size - size, 32, size):
        for x in range(-int(start[1]) % size - size, 32, size):
            cell = (slice(max(y, 0), max(y + size, 0)), slice(max(x, 0), max(x + size, 0)))
            pixels = paint[cell].reshape(-1, 4)
            full = pixels[pixels[:, 3] > 0]
            if len(full) and 2 * len(full) >= len(pixels):
                found, count = np.unique(full, axis=0, return_counts=True)
                out[cell] = found[count.argmax()]
    return out


def picture(kind, maps, sprites=None):
    """A map as a [B, 3, 32, 32] picture. Palette: the colours of `sprites`, as Maps.get finds them without a generator."""
    if kind == "inpaint":
        area = maps[:, 4:]
        return maps[:, :3] * (1 - area) + area * torch.tensor([1.0, 0, 1], device=maps.device)[None, :, None, None]
    if kind == "palette":
        return swatches(*colours_of(sprites, palette_sizes(len(sprites))))
    if kind in VIEWS:
        return (maps[:, :3] + 1) / 2 * shape(maps)
    return maps[:, :3]


def palette_sizes(b, generator=None):
    return torch.randint(4, 17, (b,), generator=generator or torch.Generator().manual_seed(0))


# --- other views ---------------------------------------------------------------------------------------------------------

VIEWS = ("view", "view-map")
VIEW_WORDS = re.compile(r"(?:^|, )((?:[a-z]+ )?(?:front|side|back|three-quarter|rear)[ -](?:view|profile|three-quarter)\b.*)$")


def view_words(caption):
    """The end of a caption from its view on ("back view, facing away"), or the whole caption if it names no view."""
    found = VIEW_WORDS.search(caption)
    return found.group(1) if found else caption


class Pairs:
    """Which sprites show the same character in the same outfit. file: a JSON object, {sprite name: [group, view]}; the names
    of groups and views are free. Sprites without another view in their group are in `missing`."""

    def __init__(self, file, names):
        known = json.loads(Path(file).read_text())
        self.of = [tuple(known[n]) if n in known else None for n in names]
        self.arrange()

    def arrange(self):
        self.groups = {}   # group -> view -> rows
        for i, entry in enumerate(self.of):
            if entry:
                self.groups.setdefault(entry[0], {}).setdefault(entry[1], []).append(i)
        self.missing = [i for i, entry in enumerate(self.of) if not entry or len(self.groups[entry[0]]) < 2]
        self.groups = {g: views for g, views in self.groups.items() if len(views) > 1}
        self.names = sorted(self.groups)

    def keep(self, rows):
        self.of = [self.of[i] for i in rows]
        self.arrange()

    def pick(self, count, generator):
        """Rows to train on: every group as often as any other, and in it every view."""
        draw = lambda n: int(torch.randint(n, (), generator=generator))
        out = []
        for _ in range(count):
            views = self.groups[self.names[draw(len(self.names))]]
            rows = views[sorted(views)[draw(len(views))]]
            out.append(rows[draw(len(rows))])
        return torch.tensor(out)

    def partners(self, rows, generator=None):
        """For each row, a sprite of the same group in another view. Without a generator: the same ones every time."""
        g = generator or torch.Generator().manual_seed(0)
        draw = lambda n: int(torch.randint(n, (), generator=g))
        out = []
        for i in torch.as_tensor(rows).tolist():
            group, view = self.of[i]
            others = sorted(v for v in self.groups[group] if v != view)
            found = self.groups[group][others[draw(len(others))]]
            out.append(found[draw(len(found))])
        return torch.tensor(out)


class Maps:
    """Maps for rows of a data set. kind: one of KINDS. file: estimate.py's .npz for the STORED kinds; names: the data set's
    sprites, in order. Rows the file has no map for are in `missing`: leave them out of the training."""

    def __init__(self, kind, file=None, names=()):
        self.kind, self.stored, self.missing = kind, None, []
        if kind not in KINDS:
            raise SystemExit(f"map kind {kind}: choose {', '.join(KINDS)}")
        self.pairs, self.sprites = None, None
        if kind in VIEWS:
            if not file:
                raise SystemExit(f"{kind} needs --maps FILE.json: which sprites show the same character in the same outfit")
            self.pairs = Pairs(file, names)
            self.missing = self.pairs.missing
        if kind in STORED or (kind in PARTS and file):
            if not file:
                raise SystemExit(f"{kind} maps are estimated first: give --maps FILE (see estimate.py)")
            with np.load(file) as z:
                if str(z["kind"]) != ("segmentation" if kind in PARTS else kind):
                    raise SystemExit(f"{file} holds {z['kind']} maps, not {kind}")
                row = {n: i for i, n in enumerate(z["names"].tolist())}
                self.missing = [i for i, n in enumerate(names) if n not in row]
                data = z["maps"]
                self.stored = torch.from_numpy(np.stack([data[row[n]] if n in row else np.zeros_like(data[0]) for n in names]))

    def keep(self, rows):
        """Only these rows, in this order, as the data set itself is split."""
        if self.stored is not None:
            self.stored = self.stored[torch.as_tensor(rows)]
        if self.pairs is not None:
            self.pairs.keep(rows)
            self.missing = self.pairs.missing
        return self

    def get(self, sprites, rows=None, flip=None, generator=None):
        """The maps of `sprites` (already mirrored where flip is set); rows: their places in the data set. generator: the
        random parts (the scribble's hand, the regions' colours, the erased areas, the number of colours, the placeholders); None gives the same maps every time."""
        device = sprites.device
        if self.pairs is not None:   # self.sprites: all sprites of the data set, unmirrored
            other = self.sprites[self.pairs.partners(rows, generator).to(self.sprites.device)].to(device)
            return other if flip is None else torch.where(flip.to(device)[:, None, None, None], other.flip(-1), other)
        if self.kind == "edge":
            return edge(sprites)
        if self.kind == "scribble":
            return scribble(sprites, generator)
        if self.kind == "palette":
            return palette(*colours_of(sprites, palette_sizes(len(sprites), generator)))
        if self.kind in PARTS:
            regions = None if self.stored is None else self.stored[rows].clone()
            if regions is not None and flip is not None:
                regions[flip] = regions[flip].flip(-1)
            return rough(sprites, generator, regions) if self.kind == "rough" else inpaint(sprites, erased_areas(sprites, generator, regions))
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


class Several:
    """Maps of several kinds for the same sprites, for a net that reads any of them together. files: estimate.py's .npz files for
    depth, segmentation and pose; names: the data set's sprites, in order. has [N, kinds]: which maps a sprite can have."""

    def __init__(self, files, names, kinds=UNION):
        found = {}
        for file in files:
            with np.load(file) as z:
                found[str(z["kind"])] = file
        if gone := [k for k in STORED if k in kinds and k not in found]:
            raise SystemExit(f"--maps: no file of {', '.join(gone)} maps")
        self.kinds, self.missing, self.pairs = tuple(kinds), [], None
        self.sources = {k: Maps(k, found.get("segmentation" if k in PARTS else k), names) for k in kinds}
        self.has = torch.ones(len(names), len(kinds), dtype=torch.bool)
        for n, k in enumerate(kinds):
            if k in STORED:   # inpaint and rough only use a segmentation where there is one
                self.has[self.sources[k].missing, n] = False

    def keep(self, rows):
        self.has = self.has[torch.as_tensor(rows)]
        for source in self.sources.values():
            source.keep(rows)
        return self

    def pick(self, count, generator, shares=(0.5, 0.35, 0.15)):
        """What to train on: rows [count] and their maps [count, kinds]. Every kind comes first equally often, with a sprite that
        has it; then more kinds that the sprite has. shares: of one map, two, three..."""
        first = torch.randint(len(self.kinds), (count,), generator=generator)
        place = torch.rand(count, generator=generator)
        rows = torch.empty(count, dtype=torch.long)
        for n in range(len(self.kinds)):
            mine, have = first == n, self.has[:, n].nonzero()[:, 0]
            if mine.any():
                rows[mine] = have[(place[mine] * len(have)).long().clamp(max=len(have) - 1)]
        more = torch.multinomial(torch.tensor(shares), count, replacement=True, generator=generator) + 1
        order = torch.rand(count, len(self.kinds), generator=generator).masked_fill(~self.has[rows], 2.0)
        order[torch.arange(count), first] = -1.0
        return rows, (order.argsort(1).argsort(1) < more[:, None]) & self.has[rows]

    def get(self, sprites, rows, present, flip=None, generator=None):
        """{kind: maps} of `sprites`, as in Maps.get: zeros where present [B, kinds] says no."""
        out = {}
        for n, kind in enumerate(self.kinds):
            out[kind] = torch.zeros(len(sprites), CHANNELS.get(kind, 3), 32, 32, device=sprites.device)
            mine = present[:, n].nonzero()[:, 0]
            if len(mine):
                out[kind][mine.to(sprites.device)] = self.sources[kind].get(
                    sprites[mine.to(sprites.device)], rows[mine], None if flip is None else flip[mine], generator).to(out[kind])
        return out


def region_colours(regions, generator=None):
    """Region numbers [B, 32, 32] (0: background, black) -> colours. The colours carry no meaning, so training draws new ones
    every time and the net can only read the borders and what belongs together."""
    b = len(regions)
    g = generator or torch.Generator().manual_seed(0)
    table = 0.15 + 0.85 * torch.rand(b if generator else 1, 256, 3, generator=g)
    table[:, 0] = 0
    table = table.expand(b, -1, -1).to(regions.device)
    return table.gather(1, regions.long().view(b, -1, 1).expand(-1, -1, 3)).transpose(1, 2).reshape(b, 3, 32, 32)
