"""Exact pixel-edit styles for Solstice LoRAs: apply one edit to every sprite of a prior set and write a training set.

This is the method of docs/fine-tuning.md, "Colour and outline styles from edited priors": take the published prior
set drawn by the base you train on, run every sprite through the same pixel edit, and train a LoRA on the edited
copies with the unedited prior set as the prior. These are the edits our released style LoRAs were trained on.

    python style_edits.py white-outline --src hf:ThalisAI/solstice-prior-d62-1224-dataset --out edits/white-outline
    python train_lora.py train --model d62-1224 --data edits/white-outline --trigger "white outline" \
        --prior-dataset auto --out runs/white-outline

--src is a folder of 32x32 PNGs with captions (captions.jsonl {"file", "caption"}, metadata.jsonl {"file_name",
"text"} or <name>.txt sidecars), or hf:OWNER/NAME[@REVISION] for a Hugging Face dataset (needs huggingface_hub).
Sprites are read in file-name order; stained glass is seeded by each sprite's position in it. --out gets the edited
PNGs and a captions.jsonl that train_lora.py reads, with each sprite's source caption; train with --trigger set to
the style's trigger below, as our LoRAs were (the script prints the words). --trigger-in-captions writes
"<trigger>, <caption>" instead, for trainers without a --trigger. Rarity has no trigger: each sprite gives four
files, and the tier words start the caption ("legendary rarity glow, ..."). Sprites an edit cannot apply to are
skipped and counted; nothing else is filtered.

Styles (trigger):
    black-and-white  (black and white)       line art: line pixels in dark ink, the rest of the sprite white
    outline          (outline only)          the same line pixels in dark ink, the inside transparent
    white-outline    (white outline)         a 1 px white ring outside the silhouette
    film             (orange and teal film)  a two-dye print: teal from the red channel, orange from green and blue
    flat-shade       (flat colours)          shading ramps inside each region merged into one colour
    square-frame     (square frame)          the sprite centred on a dark tile with a 2 px frame
    silhouette       (silhouette)            every opaque pixel black
    stained-glass    (stained glass)         flat jewel-tone panes between 1 px dark lead lines
    neon-sign        (neon sign)             1 px bright tubes with a soft halo over a very dark fill
    rarity           (tier words)            a 2 px glow outside the sprite in four tiers: common, rare, epic, legendary

Needs numpy and Pillow only. Licence: Apache-2.0, like the rest of this repository.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

S = 32   # sprite size: the edits work on 32x32 RGBA sprites


# --- colour ---------------------------------------------------------------------------------------------------------
def oklab(rgb):
    """sRGB uint8 (..., 3) -> OKLab (..., 3)."""
    c = rgb.astype(np.float64) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lc = 0.4122214708 * c[..., 0] + 0.5363325363 * c[..., 1] + 0.0514459929 * c[..., 2]
    m = 0.2119034982 * c[..., 0] + 0.6806995451 * c[..., 1] + 0.1073969566 * c[..., 2]
    s = 0.0883024619 * c[..., 0] + 0.2817188376 * c[..., 1] + 0.6299787005 * c[..., 2]
    lc, m, s = np.cbrt(lc), np.cbrt(m), np.cbrt(s)
    return np.stack([0.2104542553 * lc + 0.7936177850 * m - 0.0040720468 * s,
                     1.9779984951 * lc - 2.4285922050 * m + 0.4505937099 * s,
                     0.0259040371 * lc + 0.7827717662 * m - 0.8086757660 * s], -1)


def oklab_to_rgb(lab):
    """OKLab (..., 3) -> sRGB uint8 (..., 3), clipped."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    lc = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    r = 4.0767416621 * lc - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * lc + 2.6097574011 * m - 0.3413193965 * s
    bb = -0.0041960863 * lc - 0.7034186147 * m + 1.7076147010 * s
    c = np.clip(np.stack([r, g, bb], -1), 0, 1)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return (np.clip(c, 0, 1) * 255 + 0.5).astype(np.uint8)


def lch(rgb):
    """sRGB uint8 -> OKLab lightness, chroma, hue (radians)."""
    ok = oklab(np.asarray(rgb, np.uint8))
    return ok[..., 0], np.hypot(ok[..., 1], ok[..., 2]), np.arctan2(ok[..., 2], ok[..., 1])


def from_lch(L, C, h):
    return oklab_to_rgb(np.stack([L, C * np.cos(h), C * np.sin(h)], -1))


def cluster(f, w, t):
    """Average-linkage agglomerative clustering (pixel-count weighted centroids) up to distance t; returns labels."""
    cs = [[i] for i in range(len(f))]
    cen = [f[i].copy() for i in range(len(f))]
    wt = [float(x) for x in w]
    while len(cs) > 1:
        C = np.array(cen)
        d = np.linalg.norm(C[:, None] - C[None], axis=-1)
        np.fill_diagonal(d, 9)
        i, j = np.unravel_index(d.argmin(), d.shape)
        if d[i, j] > t:
            break
        cen[i] = (cen[i] * wt[i] + cen[j] * wt[j]) / (wt[i] + wt[j])
        wt[i] += wt[j]
        cs[i] += cs[j]
        del cs[j], cen[j], wt[j]
    lab = np.zeros(len(f), int)
    for k, c in enumerate(cs):
        lab[c] = k
    return lab


# --- masks and regions ----------------------------------------------------------------------------------------------
def nb(m, eight=True):
    """True where any neighbour (8 or 4) is true; outside the canvas counts as false."""
    p = np.pad(m, 1)
    o = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    if eight:
        o = o | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
    return o


def nbmax(v):
    """The largest of the 8 neighbours' values (outside the canvas: -1)."""
    p = np.pad(v, 1, constant_values=-1)
    return np.max([p[1 + dy:S + 1 + dy, 1 + dx:S + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx], 0)


def lines(a):
    """Line pixels: the silhouette edge, plus dark pixels next to something clearly lighter."""
    m = a[..., 3] > 127
    L = np.where(m, oklab(a[..., :3])[..., 0], -1)
    edge = m & nb(np.pad(~m, 1, constant_values=True), False)[1:-1, 1:-1]
    hi = nbmax(L)
    dark = m & (((L < 0.36) & (hi > L + 0.12)) | ((L < 0.48) & (L < 0.5 * hi)))
    return m, edge, dark, L


def regions(fill):
    """4-connected regions of a boolean mask -> (labels 1..n, n)."""
    lab = np.zeros(fill.shape, int)
    n = 0
    for y, x in zip(*np.where(fill)):
        if lab[y, x]:
            continue
        n += 1
        st = [(y, x)]
        lab[y, x] = n
        while st:
            cy, cx = st.pop()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = cy + dy, cx + dx
                if 0 <= yy < S and 0 <= xx < S and fill[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    st.append((yy, xx))
    return lab, n


def label4(mask_lab):
    """4-connected components of equal labels inside the mask (label -1 = outside)."""
    out = np.zeros(mask_lab.shape, int)
    n = 0
    for y, x in zip(*np.where(mask_lab >= 0)):
        if out[y, x]:
            continue
        n += 1
        v = mask_lab[y, x]
        st = [(y, x)]
        out[y, x] = n
        while st:
            cy, cx = st.pop()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = cy + dy, cx + dx
                if 0 <= yy < S and 0 <= xx < S and mask_lab[yy, xx] == v and not out[yy, xx]:
                    out[yy, xx] = n
                    st.append((yy, xx))
    return out, n


def bbox(m):
    ys, xs = np.where(m)
    return ys.min(), ys.max(), xs.min(), xs.max()


def centre(a):
    """The sprite moved, unresized, to the middle of the canvas -> (sprite, height, width)."""
    y0, y1, x0, x1 = bbox(a[..., 3] > 0)
    h, w = y1 - y0 + 1, x1 - x0 + 1
    out = np.zeros_like(a)
    ty, tx = (S - h) // 2, (S - w) // 2
    out[ty:ty + h, tx:tx + w] = a[y0:y1 + 1, x0:x1 + 1]
    return out, h, w


# --- the edits ------------------------------------------------------------------------------------------------------
INK = np.array([24, 20, 37], np.uint8)


def outline(a, clear=False):
    """Black and white (clear=False): line pixels in dark ink, the rest of the sprite white.
    Outline (clear=True): the same line pixels, the inside transparent."""
    m, edge, dark, L = lines(a)
    ln = edge | dark
    out = np.zeros_like(a)
    out[m] = (0, 0, 0, 0) if clear else (255, 255, 255, 255)
    out[ln, :3] = INK
    out[ln, 3] = 255
    return out


def white_outline(a):
    """A one-pixel white ring (8-neighbour) outside the silhouette."""
    m = a[..., 3] > 127
    ring = nb(m, True) & ~m
    out = a.copy()
    out[ring] = (255, 255, 255, 255)
    return out


def film(a):
    """A two-dye print: a teal dye from the red channel and an orange dye from the green and blue channels."""
    c = a[..., :3].astype(np.float64) / 255
    r = c[..., 0]
    g = 0.6 * c[..., 1] + 0.4 * c[..., 2]
    teal, orange = np.array([0.0, 0.58, 0.64]), np.array([1.0, 0.38, 0.16])
    o = 1 - (1 - r)[..., None] * (1 - teal) - (1 - g)[..., None] * (1 - orange)
    out = a.copy()
    out[..., :3] = (np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8)
    return out


def flat(a, wL=0.2, t=0.065, wC=0.5, dark=0.36):
    """Flat shade: within each connected region of non-dark pixels (OKLab lightness >= dark), group colours that
    differ mostly in lightness and replace each group with its pixel-weighted median-lightness colour; dark pixels
    stay as they are."""
    m = a[..., 3] > 127
    L = np.where(m, oklab(a[..., :3])[..., 0], -1)
    out = a.copy()
    fill = m & (L >= dark)
    lab, n = regions(fill)
    for k in range(1, n + 1):
        sel = lab == k
        if sel.sum() < 2:
            continue
        px = a[sel][:, :3]
        uniq, inv, cnt = np.unique(px, axis=0, return_inverse=True, return_counts=True)
        if len(uniq) < 2:
            continue
        ok = oklab(uniq)
        C = np.hypot(ok[:, 1], ok[:, 2])
        h = np.arctan2(ok[:, 2], ok[:, 1])
        # features: lightness (weak), chroma, hue as a chroma-scaled direction, so a ramp that keeps its hue stays together
        Cm = np.maximum(C, 0.02) ** 0.5 * 0.35
        cl = cluster(np.stack([wL * ok[:, 0], wC * C, Cm * np.cos(h), Cm * np.sin(h)], 1), cnt, t)
        new = uniq.copy()
        Lu = oklab(uniq)[..., 0]
        for c in set(cl):
            ids = np.where(cl == c)[0]
            order = ids[np.argsort(Lu[ids])]
            cum = np.cumsum(cnt[order])
            new[ids] = uniq[order[np.searchsorted(cum, cum[-1] * 0.5)]]
        out[sel, :3] = new[inv.ravel()]
    return out


FRAME_HI, FRAME_LO, TILE = (176, 180, 196), (84, 88, 108), (38, 41, 56)


def frame(a):
    """Square frame: the sprite centred, unresized, on a dark tile with a 2 px frame; None when the sprite is
    bigger than 26x26."""
    c, h, w = centre(a)
    if h > 26 or w > 26:
        return None
    out = np.zeros_like(a)
    out[..., :3] = TILE
    out[..., 3] = 255
    out[[0, 31], :, :3] = FRAME_HI
    out[:, [0, 31], :3] = FRAME_HI
    out[[1, 30], 1:31, :3] = FRAME_LO
    out[1:31, [1, 30], :3] = FRAME_LO
    m = c[..., 3] > 0
    out[m] = c[m]
    return out


TIERS = {"common": ((214, 216, 222), (128, 132, 145)), "rare": ((80, 160, 255), (36, 84, 190)),
         "epic": ((196, 96, 255), (112, 44, 176)), "legendary": ((255, 176, 44), (196, 104, 16))}


def glow(a, tier):
    """Rarity: a 2 px glow outside the sprite, the inner ring (8-neighbour) light, the outer ring (4-neighbour) darker."""
    hi, lo = TIERS[tier]
    m = a[..., 3] > 0
    r1 = nb(m, True) & ~m
    r2 = nb(m | r1, False) & ~m & ~r1
    out = a.copy()
    out[r1] = (*hi, 255)
    out[r2] = (*lo, 255)
    return out


def silhouette(a):
    """Every opaque pixel black; transparent pixels (and holes) stay transparent."""
    m = a[..., 3] >= 128
    out = np.zeros_like(a)
    out[m, :3] = (0, 0, 0)
    out[m, 3] = 255
    return out


LEAD = np.array([34, 30, 40], np.uint8)
WALL = np.array([24, 21, 33], np.float64)


def panes(a, t=0.14, minpane=5):
    """Colour regions of a sprite: flat-shade merge, OKLab colour families, dark lines absorbed, majority filter,
    small regions merged. Returns (region labels, small dark features, edge, inner, flattened sprite, mask), or None
    when the sprite has fewer than 8 pixels inside its edge."""
    m = a[..., 3] > 127
    m_, edge, dark, L = lines(a)
    inner = m & ~edge
    if inner.sum() < 8:
        return None
    b = flat(a)   # shading families -> one colour first, so panes follow colour regions, not light and shadow
    px = b[inner][:, :3]
    uniq, inv, cnt = np.unique(px, axis=0, return_inverse=True, return_counts=True)
    ok = oklab(uniq)
    f = np.stack([0.35 * ok[:, 0], ok[:, 1] * 1.4, ok[:, 2] * 1.4], 1)
    cl = cluster(f, cnt, t) if len(uniq) > 1 else np.zeros(1, int)
    lab = np.full((S, S), -1)
    lab[inner] = cl[inv.ravel()]
    # interior dark line pixels join the label most common around them (the lead is drawn afresh at pane boundaries)
    dk = inner & (L < 0.30)
    dl, dn = label4(np.where(dk, 0, -1))
    feat = np.isin(dl, [k for k in range(1, dn + 1) if (dl == k).sum() <= 3])   # eyes, mouths, small marks: kept as lead
    lab[dk & ~feat] = -3
    for _ in range(6):
        todo = np.argwhere(lab == -3)
        if not len(todo):
            break
        new = lab.copy()
        for y, x in todo:
            nbv = lab[max(0, y - 1):y + 2, max(0, x - 1):x + 2].ravel()
            nbv = nbv[nbv >= 0]
            if len(nbv):
                v, c = np.unique(nbv, return_counts=True)
                new[y, x] = v[c.argmax()]
        lab = new
    lab[lab == -3] = -1
    lab[~inner] = -1
    # majority filter (3x3) twice: removes speckle so panes are solid
    for _ in range(2):
        new = lab.copy()
        for y, x in np.argwhere(lab >= 0):
            nbv = lab[max(0, y - 1):y + 2, max(0, x - 1):x + 2].ravel()
            nbv = nbv[nbv >= 0]
            v, c = np.unique(nbv, return_counts=True)
            if c.max() >= 5:
                new[y, x] = v[c.argmax()]
        lab = new
    reg, n = label4(lab)
    # merge small panes into the neighbour they touch most
    for _ in range(3):
        for k in range(1, reg.max() + 1):
            sel = reg == k
            if 0 < sel.sum() < minpane:
                nbm = nb(sel, False) & (reg > 0) & ~sel
                if nbm.any():
                    v, c = np.unique(reg[nbm], return_counts=True)
                    reg[sel] = v[c.argmax()]
    return reg, feat, edge, inner, b, m


def glass(a, seed=0, t=0.14, cut=26, minpane=5):
    """Stained glass: colour panes (panes()), big panes cut into pieces, 1 px dark lead lines between panes and around
    the outside, each pane one flat jewel-tone colour (chroma raised, hue kept) with a slightly lighter centre in big
    panes. seed drives the pane cuts and a small lightness jitter. None when panes() finds too few pixels."""
    rng = np.random.default_rng(seed)
    P = panes(a, t, minpane)
    if P is None:
        return None
    reg, feat, edge, inner, b, m = P
    # cut big panes into pieces (Voronoi of random seeds inside the pane)
    nid = reg.max() + 1
    out_reg = reg.copy()
    for k in np.unique(reg[reg > 0]):
        ys, xs = np.where(reg == k)
        if len(ys) <= cut:
            continue
        q = int(round(len(ys) / cut)) or 1
        if q < 2:
            continue
        pick = rng.choice(len(ys), q, replace=False)
        own = ((ys[:, None] - ys[pick][None]) ** 2 + (xs[:, None] - xs[pick][None]) ** 2).argmin(1)
        for j in range(1, q):
            out_reg[ys[own == j], xs[own == j]] = nid
            nid += 1
    r = out_reg
    lead = edge.copy()
    lead[:, :-1] |= (r[:, :-1] > 0) & (r[:, 1:] > 0) & (r[:, :-1] != r[:, 1:])
    lead[:-1, :] |= (r[:-1, :] > 0) & (r[1:, :] > 0) & (r[:-1, :] != r[1:, :])
    lead |= inner & (r == 0)
    lead |= feat
    out = np.zeros_like(a)
    out[m] = (*LEAD, 255)
    pane = m & ~lead
    pl, pn = label4(np.where(pane, r, -1))
    for k in range(1, pn + 1):
        sel = pl == k
        Lm, Cm, hm = lch(b[sel][:, :3].astype(np.uint8))
        w = Cm + 1e-3
        h = np.arctan2((np.sin(hm) * w).sum(), (np.cos(hm) * w).sum())
        C = float(np.median(Cm))
        Lv = float(np.median(Lm))
        if C < 0.035:   # white / grey: pale clear glass with a cool tint; dark greys smoky
            Lg = np.clip(0.30 + 0.62 * Lv, 0.40, 0.90)
            Cg = 0.035
            hg = np.deg2rad(230)
        else:           # jewel tone: chroma up, lightness into the glowing mid range
            Lg = np.clip(0.38 + 0.40 * Lv, 0.42, 0.80)
            Cg = min(0.24, max(0.15, C * 2.0))
            hg = h
        Lg += rng.uniform(-0.03, 0.03)
        cols = np.full(sel.sum(), Lg)
        far = ~nb(~sel, True)   # light through the glass: pane pixels not touching the lead are a little lighter
        cols[far[sel]] += 0.06
        out[sel, :3] = from_lch(cols, np.full(sel.sum(), Cg), np.full(sel.sum(), hg))
        out[sel, 3] = 255
    return out


def neon(a, glow=0.45):
    """Neon sign: 1 px tubes on the silhouette, the borders between colour regions (panes()) and small dark features,
    in a bright saturated version of the nearest colour (greys become cool-white tubes, browns and tans warm-white),
    with a 1 px soft halo; the inside of the silhouette goes very dark and everything outside the sprite and halo stays
    transparent. None when panes() finds too few pixels."""
    P = panes(a, 0.14, 6)
    if P is None:
        return None
    reg, feat, edge, inner, b, m = P
    r = reg
    bd = np.zeros_like(m)
    bd[:, :-1] |= (r[:, :-1] > 0) & (r[:, 1:] > 0) & (r[:, :-1] != r[:, 1:])
    bd[:-1, :] |= (r[:-1, :] > 0) & (r[1:, :] > 0) & (r[:-1, :] != r[1:, :])
    tube = edge | bd | feat
    Lp, Cp, hp = lch(b[..., :3])
    src = m & ~tube & (r > 0)
    if src.sum() < 3:
        return None
    ys, xs = np.where(src)
    out = np.zeros((S, S, 3))
    out[:] = WALL
    fL = np.where(m, 0.14 + 0.08 * Lp, 0)
    fill = from_lch(fL, np.minimum(Cp, 0.05), hp).astype(np.float64)
    out[m] = fill[m]
    ty, tx = np.where(tube)
    near = ((ty[:, None] - ys[None]) ** 2 + (tx[:, None] - xs[None]) ** 2).argmin(1)
    h = hp[ys[near], xs[near]]
    C = Cp[ys[near], xs[near]]
    hd = (np.rad2deg(h) + 360) % 360
    grey = C < 0.035
    brown = ~grey & (hd > 20) & (hd < 95) & (C < 0.09)   # dull wood, leather, bread, tan
    tL = np.where(grey, 0.94, np.where(brown, 0.90, 0.80))
    tC = np.where(grey, 0.02, np.where(brown, 0.07, 0.24))
    th = np.where(grey, np.deg2rad(220), np.where(brown, np.deg2rad(75), h))
    tc = from_lch(tL, tC, th).astype(np.float64)
    T = np.zeros((S, S, 3))
    T[ty, tx] = tc
    acc = np.zeros((S, S, 3))
    cnt = np.zeros((S, S))
    Pp = np.pad(T, ((1, 1), (1, 1), (0, 0)))
    Pm = np.pad(tube, 1)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if not (dy or dx):
                continue
            acc += Pp[1 + dy:S + 1 + dy, 1 + dx:S + 1 + dx]
            cnt += Pm[1 + dy:S + 1 + dy, 1 + dx:S + 1 + dx]
    halo = (cnt > 0) & ~tube
    out[halo] = (1 - glow) * out[halo] + glow * acc[halo] / cnt[halo][:, None]
    out[tube] = T[tube]
    res = np.zeros((S, S, 4), np.uint8)
    res[..., :3] = np.clip(out + 0.5, 0, 255)
    res[..., 3] = 255
    res[~(m | halo)] = 0   # only the silhouette and its halo are kept
    return res


# --- per-style rules ------------------------------------------------------------------------------------------------
def shift_off_edge(a):
    """White outline: the ring needs a free pixel on every side. A sprite touching one canvas edge is moved one pixel
    away from it; one touching two opposite edges returns None (skipped)."""
    ys, xs = np.where(a[..., 3] > 0)
    if (ys.min() == 0 and ys.max() == S - 1) or (xs.min() == 0 and xs.max() == S - 1):
        return None
    dy = (1 if ys.min() == 0 else 0) - (1 if ys.max() == S - 1 else 0)
    dx = (1 if xs.min() == 0 else 0) - (1 if xs.max() == S - 1 else 0)
    return np.roll(a, (dy, dx), (0, 1)) if dy or dx else a


def fit_for_glow(a):
    """Rarity: the glow needs two free pixels around the sprite. Sprites bigger than 30 px either way return None
    (skipped); sprites bigger than 28 px, or within 2 px of a canvas edge, are centred first."""
    c, h, w = centre(a)
    if h > 30 or w > 30:
        return None
    y0, y1, x0, x1 = bbox(a[..., 3] > 0)
    if h > 28 or w > 28 or min(y0, x0) < 2 or max(y1, x1) > 29:
        return c
    return a


def changed_or_none(fx):
    """black-and-white, outline, white-outline, film, flat-shade: an edit that leaves the sprite unchanged is skipped."""
    def run(a):
        b = fx(a)
        return None if (b == a).all() else b
    return run


# name: (trigger, prepare(a) -> a or None, [(tier words or "", edit(a, index) -> sprite or None)], skip reason)
STYLES = {
    "black-and-white": ("black and white", None, [("", lambda a, i: changed_or_none(outline)(a))], "no change"),
    "outline": ("outline only", None, [("", lambda a, i: changed_or_none(lambda x: outline(x, True))(a))], "no change"),
    "white-outline": ("white outline", shift_off_edge, [("", lambda a, i: changed_or_none(white_outline)(a))],
                      "no change"),
    "film": ("orange and teal film", None, [("", lambda a, i: changed_or_none(film)(a))], "no change"),
    "flat-shade": ("flat colours", None, [("", lambda a, i: changed_or_none(flat)(a))], "no change"),
    "square-frame": ("square frame", None, [("", lambda a, i: frame(a))], "bigger than 26x26"),
    "silhouette": ("silhouette", None, [("", lambda a, i: silhouette(a))], ""),
    "stained-glass": ("stained glass", None, [("", lambda a, i: glass(a, seed=i))], "too small"),
    "neon-sign": ("neon sign", None, [("", lambda a, i: neon(a))], "too small"),
    "rarity": ("", fit_for_glow, [(f"{t} rarity glow", (lambda a, i, t=t: glow(a, t))) for t in TIERS], ""),
}
PREPARE_SKIP = {"white-outline": "touches two opposite edges", "rarity": "bigger than 30 px"}


# --- input / output -------------------------------------------------------------------------------------------------
def source_folder(spec):
    """A folder, or hf:OWNER/NAME[@REVISION] -> the dataset's training folder (data/train/, train/ or the root)."""
    if not spec.startswith("hf:"):
        return Path(spec)
    repo, _, rev = spec[3:].partition("@")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("hf: sources need huggingface_hub (pip install huggingface_hub)")
    root = Path(snapshot_download(repo_id=repo, repo_type="dataset", revision=rev or None))
    for d in (root / "data" / "train", root / "train", root):
        if any(d.glob("*.png")):
            return d
    sys.exit(f"{spec}: no PNGs in data/train/, train/ or the top folder")


def read_sources(folder):
    """[(file name, caption)] in file-name order, from captions.jsonl, metadata.jsonl or .txt sidecars."""
    caps = {}
    for name, key, cap in (("captions.jsonl", "file", "caption"), ("metadata.jsonl", "file_name", "text")):
        if (folder / name).exists():
            for line in open(folder / name, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    caps[r[key]] = (r[cap] or "").strip()
            break
    rows = []
    for p in sorted(folder.glob("*.png")):
        c = caps.get(p.name)
        if c is None and p.with_suffix(".txt").exists():
            c = p.with_suffix(".txt").read_text(encoding="utf-8").strip()
        if c is None:
            sys.exit(f"{p}: no caption")
        rows.append((p.name, c))
    return rows


def load(p):
    """RGBA with binary alpha: alpha above 127 becomes 255, the rest fully transparent (RGB zeroed)."""
    a = np.asarray(Image.open(p).convert("RGBA")).copy()
    if a.shape[:2] != (S, S):
        sys.exit(f"{p}: {a.shape[1]}x{a.shape[0]}; the edits take 32x32 sprites")
    a[a[..., 3] <= 127] = 0
    a[..., 3] = np.where(a[..., 3] > 127, 255, 0)
    return a


def edit(style, a, index):
    """One sprite -> ([(tier words, edited sprite)], skip reason or None). index (the sprite's position in file-name
    order) seeds stained glass."""
    trigger, prepare, outs, why = STYLES[style]
    if prepare is not None:
        a = prepare(a)
        if a is None:
            return [], PREPARE_SKIP[style]
    res = []
    for words, fx in outs:
        b = fx(a, index)
        if b is None:
            return [], why
        res.append((words, b))
    return res, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("style", choices=list(STYLES))
    ap.add_argument("--src", required=True, help="folder of captioned 32x32 PNGs, or hf:OWNER/NAME[@REVISION]")
    ap.add_argument("--out", required=True, help="output folder (edited PNGs + captions.jsonl)")
    ap.add_argument("--trigger-in-captions", action="store_true",
                    help='write "<trigger>, <caption>" (default: the source caption; train with --trigger)')
    a = ap.parse_args()
    src, out = source_folder(a.src), Path(a.out)
    rows = read_sources(src)
    if not rows:
        sys.exit(f"{src}: no PNGs")
    out.mkdir(parents=True, exist_ok=True)
    trigger = STYLES[a.style][0] if a.trigger_in_captions else ""
    kept, skipped, recs = 0, {}, []
    for i, (name, caption) in enumerate(rows):
        res, why = edit(a.style, load(src / name), i)
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        kept += 1
        stem = Path(name).stem
        for words, b in res:
            f = f"{stem}_{words.split()[0]}.png" if words else f"{stem}.png"
            Image.fromarray(b).save(out / f)
            recs.append({"file": f, "caption": ", ".join(s for s in (trigger, words, caption) if s)})
    with open(out / "captions.jsonl", "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    print(f"{a.style}: {len(rows)} sprites, {kept} kept, {sum(skipped.values())} skipped"
          + (f" ({', '.join(f'{k}: {v}' for k, v in skipped.items())})" if skipped else "")
          + f"; {len(recs)} files in {out}")
    if STYLES[a.style][0] and not a.trigger_in_captions:
        print(f'train with --trigger "{STYLES[a.style][0]}"')
    elif not STYLES[a.style][0]:
        print("no trigger: the tier words are in the captions")


if __name__ == "__main__":
    main()
