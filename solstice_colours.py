"""Colour preparation of sprites, as the Solstice training pack was prepared: optional magenta-key spill removal,
then near-duplicate colours merged within each sprite.

Generated sprites often carry 250-480 colours that are really 20-50, most of them 1-2 RGB steps apart. The pack the
base model trained on stores each sprite after this preparation, so a LoRA trained on raw renders sees slightly
different pixels than the base did. `train_lora.py train --reduce-colours MODE` applies it to a folder of PNGs
(cached), with MODE

    merge           near-duplicate colours merged (radius 8, Euclidean RGB): the most used colour becomes a
                    representative, every other colour joins the nearest representative within the radius or becomes
                    one itself. Representatives keep their value, so no colour is invented. Skipped for sprites whose
                    caption names a shimmering or graded surface (SHIMMER), which keep every colour.
    despill+merge   first clears what a magenta key leaves outside a sprite's dark outline (light-pink rims and
                    specks: despill; dark-purple key shadow and fringe: despill2), then merges. For sprites that were
                    drawn on plain magenta and keyed; on other art it can remove pink or purple detail at the outline.

Alpha becomes binary (opaque from 128), as the trainers read it. More than 255 colours in one sprite are first
quantised to 255 (median cut), as a pack stores at most 255.

    reduce(rgba, spill=True, merge=True)    -> (index [32, 32] uint8, palette [k, 3] uint8), or None if nothing is opaque
    to_rgba(index, palette)                 -> RGBA uint8 [32, 32, 4]
    reduce_folder(paths, captions, mode, cache)  -> RGBA uint8 [N, 32, 32, 4], through the cache

The cache is one file, <cache>/reduced.npz: `key` [n] (blake2b of the PNG's bytes, the mode, whether the merge was
skipped, and VERSION), `index` [n, 32, 32] uint8 (0 = transparent, k = palette[k - 1]) and `palette` [n, 255, 3]
uint8, the layout of a pack's pack_32.npz. A sprite is looked up by its key, so a changed file, mode or caption rule
is prepared again and everything else is reused. Change VERSION whenever the rules below change.
"""
import hashlib
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

VERSION = "1"
MODES = ("merge", "despill+merge")
RADIUS = 8.0
# captions naming a shimmering or graded surface: these sprites keep their full colour range (no merge)
SHIMMER = re.compile(r"\b(opalescent|pearlescent|iridescent|iridescence|rainbow|rainbows|holographic|prismatic|prism|"
                     r"oil-slick|oil slick|aurora|nacre|nacreous|mother-of-pearl|opal|opals|pearly|shimmer\w*|"
                     r"gradient|ombre|multicolou?red|spectrum|chromatic|soap bubbles?)\b", re.I)


# --- near-duplicate colour merge -------------------------------------------------------------------------
def merge_palette(colours, counts, radius=RADIUS):
    """colours [K, 3], counts [K] -> assign [K] (index of each colour's representative)."""
    colours = np.asarray(colours, np.float64)
    reps, assign = [], np.arange(len(colours))
    for k in np.argsort(-np.asarray(counts), kind="stable"):
        if reps:
            dist = np.sqrt(((colours[reps] - colours[k]) ** 2).sum(1))
            j = int(dist.argmin())
            if dist[j] <= radius:
                assign[k] = reps[j]
                continue
        reps.append(k)
    return assign


def merge_indexed(index, palette, count, radius=RADIUS):
    """One indexed sprite: (index [S, S] 1-based, palette [>= count, 3]) -> merged (index, palette)."""
    used = np.bincount(index.ravel().astype(np.int64), minlength=count + 1)[1:count + 1]
    assign = merge_palette(palette[:count], used, radius)
    keep = np.unique(assign)
    new_id = np.zeros(count + 1, np.int64)
    new_id[1:] = np.searchsorted(keep, assign) + 1
    return new_id[index.astype(np.int64)].astype(index.dtype), palette[keep]


# --- magenta-key spill: light-pink rims and specks outside the dark outline ---------------------------------
# candidate = opaque, light pink, touching no opaque "body" pixel (neither dark outline nor light pink) in the
# 4-neighbourhood; component = 8-connected group of candidates. A component is cleared if it touches transparency
# connected to the frame (not a keyed hole inside the sprite), touches the dark outline, every pixel lies within
# NEAR_OUTLINE px (Chebyshev) of the outline, >= HUG of its pixels are 8-adjacent to the outline and >= BG_SHARE touch
# the outside transparency. Pink art outside the outline (steam, glow wisps, sparkle crosses) reaches further from
# the outline or only brushes it, and is kept. Purple / violet art (blue > red + 10) is never a candidate.
DARK_MAX = 70      # outline: brightest channel below this
NEAR_OUTLINE = 2
HUG = 0.6
BG_SHARE = 0.4


def spill_colour(rgb):
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    return (r > 170) & (r >= b - 10) & (b > g + 40) & (r > g + 60) & (b > 110)


def _nb4(m):
    p = np.pad(m, 1)
    return p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]


def _dilate8(m, n):
    out = m.copy()
    for _ in range(n):
        p = np.pad(out, 1)
        out = (p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
               | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:])
    return out


def _components(mask):
    lab = np.zeros(mask.shape, np.int32)
    n = 0
    for y, x in zip(*np.nonzero(mask)):
        if lab[y, x]:
            continue
        n += 1
        stack = [(y, x)]
        lab[y, x] = n
        while stack:
            cy, cx = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = cy + dy, cx + dx
                    if 0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1] and mask[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n
                        stack.append((yy, xx))
    return lab, n


def _outside(bg):
    """Transparent pixels 4-connected to the frame."""
    seen = np.zeros_like(bg)
    h, w = bg.shape
    stack = [(y, x) for y in range(h) for x in (0, w - 1) if bg[y, x]] + \
            [(y, x) for x in range(w) for y in (0, h - 1) if bg[y, x]]
    for y, x in stack:
        seen[y, x] = True
    while stack:
        y, x = stack.pop()
        for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= yy < h and 0 <= xx < w and bg[yy, xx] and not seen[yy, xx]:
                seen[yy, xx] = True
                stack.append((yy, xx))
    return seen


def despill_mask(rgba):
    """Bool mask of the pixels one pass would clear."""
    rgb = rgba[..., :3]
    op = rgba[..., 3] > 0
    dark = op & (rgb.max(-1) < DARK_MAX)
    spill = op & spill_colour(rgb) & ~dark
    body = op & ~dark & ~spill
    cand = spill & ~_nb4(body)
    if not cand.any():
        return cand
    near = _dilate8(dark, NEAR_OUTLINE)
    outside = _outside(~op)
    touch_bg = _nb4(outside)
    touch_dark = _nb4(dark)
    hug_dark = _dilate8(dark, 1)
    lab, n = _components(cand)
    out = np.zeros_like(cand)
    for i in range(1, n + 1):
        c = lab == i
        if (touch_bg[c].any() and touch_dark[c].any() and near[c].all() and hug_dark[c].mean() >= HUG
                and touch_bg[c].mean() >= BG_SHARE):
            out |= c
    return out


def despill(rgba, passes=3):
    """-> (cleaned RGBA uint8 array, cleared pixel count, cleared mask)."""
    a = np.array(rgba, dtype=np.uint8, copy=True)
    total = np.zeros(a.shape[:2], bool)
    for _ in range(passes):
        m = despill_mask(a)
        if not m.any():
            break
        total |= m
        a[m] = 0
    return a, int(total.sum()), total


# --- magenta-key spill 2: dark-purple key shadow and fringe -------------------------------------------------
# Colour (HSV of the opaque pixel): CORE = hue 298..322 deg, S >= 0.70, V 0.28..0.72 (the purple shadow tone, e.g.
# (136, 20, 125)); SOFT = hue 290..328 deg, S >= 0.40, V 0.25..0.62 (CORE blended into the outline or a neighbour).
# Pixels darker than DARK_MAX are outline and never candidates. Candidates = opaque CORE | SOFT pixels; component =
# 8-connected group of candidates holding at least one CORE pixel. art_px = the sprite's pink / purple pixels that are
# not outside spill. A component is cleared when it touches the transparency connected to the frame and
#   tier A (shadow / fringe): it touches no body pixel at all, only the dark outline, other candidates and
#           transparency. If art_px > ART_PX (the sprite has pink / purple art) it must also be shadow-shaped: its
#           lowest row within SHADOW_ROWS rows of the sprite's lowest opaque row, height <= SHADOW_H, width >= SHADOW_W
#           and width >= height;
#   tier B (edge speck): it touches body pixels, none of them pink / purple, and art_px <= ART_PX.
# Never cleared: components with no contact to the outside transparency, components touching pink / purple art, and
# anything outside the CORE / SOFT colour ranges. Passes repeat because clearing a blob can expose a second layer.
CORE_H, CORE_S, CORE_V = (298.0, 322.0), 0.70, (0.28, 0.72)
SOFT_H, SOFT_S, SOFT_V = (290.0, 328.0), 0.40, (0.25, 0.62)
ART_PX = 8
SHADOW_ROWS, SHADOW_H, SHADOW_W = 3, 4, 3
PASSES = 3


def _hsv(rgb):
    p = rgb.astype(np.float32) / 255.0
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    mx, mn = p.max(-1), p.min(-1)
    d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return h, d / (mx + 1e-9), mx


def _colour_masks(rgba):
    rgb = rgba[..., :3]
    op = rgba[..., 3] > 0
    dark = op & (rgb.max(-1) < DARK_MAX)
    h, s, v = _hsv(rgb)
    core = op & ~dark & (h >= CORE_H[0]) & (h <= CORE_H[1]) & (s >= CORE_S) & (v >= CORE_V[0]) & (v <= CORE_V[1])
    soft = op & ~dark & (h >= SOFT_H[0]) & (h <= SOFT_H[1]) & (s >= SOFT_S) & (v >= SOFT_V[0]) & (v <= SOFT_V[1])
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    wide = op & ~dark & (r - g > 20) & (b - g > 20)     # any pink / purple / magenta
    return op, dark, core, soft | core, wide


def _components2(rgba):
    """-> (one dict per 8-connected CORE | SOFT component holding >= 1 CORE pixel, art_px)."""
    op, dark, core, cand, wide = _colour_masks(rgba)
    if not core.any():
        return [], 0
    outside = _outside(~op)
    hole = ~op & ~outside
    body = op & ~dark & ~cand
    ys = np.nonzero(op.any(1))[0]
    y1 = int(ys[-1])
    t_out, t_hole, t_body = _nb4(outside), _nb4(hole), _nb4(body)
    t_art = _nb4(body & wide)
    lab, n = _components(cand)
    out = []
    for i in range(1, n + 1):
        c = lab == i
        if not core[c].any():
            continue
        yy, xx = np.nonzero(c)
        out.append(dict(mask=c, size=int(c.sum()), n_out=int(t_out[c].sum()), hole=int(t_hole[c].sum()),
                        body=int(t_body[c].sum()), art=int(t_art[c].sum()),
                        w=int(xx.max() - xx.min() + 1), h=int(yy.max() - yy.min() + 1),
                        bot_from_bottom=int(y1 - yy.max())))
    art_px = int((wide & ~cand).sum()) + sum(c["size"] for c in out if c["n_out"] == 0)
    return out, art_px


def _shadow_shaped(c):
    return c["bot_from_bottom"] <= SHADOW_ROWS and c["h"] <= SHADOW_H and c["w"] >= SHADOW_W and c["w"] >= c["h"]


def _cleared(c, art_px):
    if c["n_out"] == 0:
        return False
    art_sprite = art_px > ART_PX
    if c["body"] == 0:                                # tier A
        return not art_sprite or _shadow_shaped(c)
    if c["art"] > 0:
        return False
    return not art_sprite                             # tier B


def despill2_mask(rgba):
    """Bool mask of the pixels one pass would clear."""
    comps, art_px = _components2(rgba)
    out = np.zeros(rgba.shape[:2], bool)
    for c in comps:
        if _cleared(c, art_px):
            out |= c["mask"]
    return out


def despill2(rgba, passes=PASSES):
    """-> (cleaned RGBA uint8 array, cleared pixel count, cleared mask)."""
    a = np.array(rgba, dtype=np.uint8, copy=True)
    total = np.zeros(a.shape[:2], bool)
    for _ in range(passes):
        mk = despill2_mask(a)
        if not mk.any():
            break
        total |= mk
        a[mk] = 0
    return a, int(total.sum()), total


# --- one sprite -------------------------------------------------------------------------------------------
def index_rgba(a):
    """RGBA [32, 32, 4] -> (index [32, 32] uint8 with 0 = transparent, palette [255, 3]), or None if nothing is
    opaque. Opaque from alpha 128; colours in sorted order; more than 255 are quantised to 255 (median cut)."""
    op = a[..., 3] >= 128
    if not op.any():
        return None
    rgb = a[..., :3]
    cols, inv = np.unique(rgb[op], axis=0, return_inverse=True)
    if len(cols) > 255:
        q = Image.fromarray(np.where(op[..., None], rgb, 0).astype(np.uint8)).quantize(255, method=Image.Quantize.MEDIANCUT)
        qa = np.array(q)
        qp = np.array(q.getpalette()[:765], np.uint8).reshape(255, 3)
        used, inv = np.unique(qa[op], return_inverse=True)
        cols = qp[used]
    idx = np.zeros(a.shape[:2], np.uint8)
    idx[op] = inv.reshape(-1) + 1
    pal = np.zeros((255, 3), np.uint8)
    pal[:len(cols)] = cols
    return idx, pal


def reduce(rgba, spill=True, merge=True):   # noqa: A001
    """One RGBA sprite -> (index [32, 32] uint8, palette [k, 3] uint8) with k colours in use, or None if nothing is
    opaque (after the spill removal). The steps and their order are the training pack's."""
    a = np.asarray(rgba, np.uint8)
    if spill:
        a = despill(a)[0]
        a = despill2(a)[0]
    got = index_rgba(a)
    if got is None:
        return None
    n_col = int(got[0].max())   # palette entries in use (black is a real colour, so not palette.any())
    if not merge:
        return got[0], got[1][:n_col]
    return merge_indexed(got[0], got[1], n_col)


def to_rgba(index, palette):
    """(index [..., 32, 32] with 0 = transparent, palette [k, 3]) -> RGBA uint8: opaque pixels at alpha 255, zeros under
    transparency."""
    index = np.asarray(index)
    pal = np.concatenate([np.zeros((1, 3), np.uint8), np.asarray(palette, np.uint8)])
    out = np.zeros(index.shape + (4,), np.uint8)
    out[..., :3] = pal[index.astype(np.int64)]
    out[..., 3] = np.where(index > 0, 255, 0)
    return out


# --- a folder, through the cache --------------------------------------------------------------------------
def sprite_key(data, mode, shimmer):
    """The cache key of one PNG (its bytes) under a mode: changes with the file, the mode, the shimmer rule's answer
    for its caption, and VERSION."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{VERSION}|{mode}|{int(bool(shimmer))}|{RADIUS}|".encode())
    h.update(data)
    return h.hexdigest()


def _work(job):
    path, mode, shimmer = job
    a = np.asarray(Image.open(path).convert("RGBA"))
    got = reduce(a, spill=mode == "despill+merge", merge=not shimmer)
    if got is None:
        return None
    pal = np.zeros((255, 3), np.uint8)
    pal[:len(got[1])] = got[1]
    return np.ascontiguousarray(got[0], np.uint8), pal


def load_cache(cache):
    """{key: (index, palette)} rows of <cache>/reduced.npz (empty when there is none)."""
    path = Path(cache) / "reduced.npz"
    if not path.exists():
        return {}
    z = np.load(path)
    return {str(k): (i, p) for k, i, p in zip(z["key"], z["index"], z["palette"])}


def save_cache(cache, rows):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    keys = sorted(rows)
    tmp = cache / f"reduced.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, key=np.array(keys), index=np.stack([rows[k][0] for k in keys]),
                        palette=np.stack([rows[k][1] for k in keys]), version=np.array(VERSION))
    os.replace(tmp, cache / "reduced.npz")


def reduce_folder(paths, captions, modes, cache, workers=None):
    """The sprites at `paths` (PNG files), reduced: RGBA uint8 [N, 32, 32, 4]. modes: one MODES name for all, or one per
    sprite ("off" leaves that sprite as it is read). captions decide the shimmer rule. Sprites already in the cache
    (same file bytes, mode and rule) are not prepared again; new ones are added to it. Returns (rgba, info) with
    info = dict(cached=..., prepared=..., unchanged=..., cache=<file>): sprites taken from the cache, prepared now, and
    left as read."""
    paths = [Path(p) for p in paths]
    modes = [modes] * len(paths) if isinstance(modes, str) else list(modes)
    for m in set(modes) - {"off"}:
        if m not in MODES:
            raise ValueError(f"colour reduction mode {m!r}: expected one of {', '.join(MODES)} or off")
    rows = load_cache(cache)
    known = set(rows)
    keys, jobs = [], {}
    for p, text, mode in zip(paths, captions, modes):
        if mode == "off":
            keys.append(None)
            continue
        shimmer = bool(SHIMMER.search(text or ""))
        k = sprite_key(p.read_bytes(), mode, shimmer)
        keys.append(k)
        if k not in rows and k not in jobs:
            jobs[k] = (str(p), mode, shimmer)
    if jobs:
        todo = list(jobs.items())
        n_workers = min(workers or os.cpu_count() or 1, len(todo))
        if n_workers > 1 and len(todo) >= 256:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(n_workers) as pool:
                done = pool.map(_work, [j for _, j in todo], chunksize=64)
        else:
            done = [_work(j) for _, j in todo]
        for (k, job), got in zip(todo, done):
            if got is None:
                raise SystemExit(f"{job[0]}: nothing opaque is left after the colour preparation ({job[1]})")
            rows[k] = got
        save_cache(cache, rows)
    out = np.zeros((len(paths), 32, 32, 4), np.uint8)
    for n, (p, k) in enumerate(zip(paths, keys)):
        if k is None:
            out[n] = np.asarray(Image.open(p).convert("RGBA"))
        else:
            out[n] = to_rgba(rows[k][0], rows[k][1])
    return out, dict(cached=sum(k in known for k in keys), prepared=sum(k is not None and k not in known for k in keys),
                     unchanged=sum(k is None for k in keys), cache=str(Path(cache) / "reduced.npz"))
