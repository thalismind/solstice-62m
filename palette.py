"""Palette lock and colour guidance while sampling (generate.py --palette).

A palette is a list of sRGB colours: a preset (pico8, gb, nes, endesga32) or "#rrggbb,#rrggbb,...". Colours are
matched in OKLab with the two colour axes counted twice, so reds stay red and greens stay green (plain RGB distance
sends PICO-8 reds to brown and greens to grey). Two-colour and single-hue palettes (Game Boy greens) are matched by
tone instead: each sprite's light-to-dark range is stretched over the palette's and matched on lightness alone.

Modes, applied to the model's x0 estimate (x - t v) at every evaluation; generate.sample recomputes the velocity from
the edited estimate, v = (x - x0') / t. Opaque pixels only; alpha is never changed.

- lock (default): each pixel's estimate is pulled toward its nearest palette colour, with a weight that is 0 at
  t = 0.5 and rises linearly to 1 at t = 0; the finished sprite is snapped exactly. Starting at 0.5 keeps the drawing
  and the prompt's colours; pulls from t = 0.75 or 1, or a full-strength pull from 0.5, recolour the subject (a red
  dragon turns brown in PICO-8) or redraw it (palette-lock research, 2026-12-15).
- guide: the same pull at a constant small weight and no snap: the sprite leans toward the palette.
- scheme: the user gives 2-4 colours; only their hues count. Each coloured pixel's OKLab hue is turned toward the
  nearest scheme hue (lightness and chroma kept; greys, black and white untouched), then the whole way at the end.
- snap: plain sampling, then nearest-colour quantisation (optionally with ordered dithering).

Options: max_colors keeps only the entries each sprite uses most; outline turns opaque pixels darker than an OKLab
lightness black (outlines in palettes with no black).
"""

import torch

PRESETS = {
    "pico8": "000000 1D2B53 7E2553 008751 AB5236 5F574F C2C3C7 FFF1E8 FF004D FFA300 FFEC27 00E436 29ADFF 83769C "
             "FF77A8 FFCCAA",
    "gb": "0F380F 306230 8BAC0F 9BBC0F",
    "nes": "7C7C7C 0000FC 0000BC 4428BC 940084 A80020 A81000 881400 503000 007800 006800 005800 004058 000000 "
           "BCBCBC 0078F8 0058F8 6844FC D800CC E40058 F83800 E45C10 AC7C00 00B800 00A800 00A844 008888 F8F8F8 "
           "3CBCFC 6888FC 9878F8 F878F8 F85898 F87858 FCA044 F8B800 B8F818 58D854 58F898 00E8D8 787878 A4E4FC "
           "B8B8F8 D8B8F8 F8B8F8 F8A4C0 F0D0B0 FCE0A8 F8D878 D8F878 B8F8B8 B8F8D8 00FCFC",
    "endesga32": "BE4A2F D77643 EAD4AA E4A672 B86F50 733E39 3E2731 A22633 E43B44 F77622 FEAE34 FEE761 63C74D "
                 "3E8948 265C42 193C3E 124E89 0099DB 2CE8F5 FFFFFF C0CBDC 8B9BB4 5A6988 3A4466 262B44 181425 "
                 "FF0044 68386C B55088 F6757A E8B796 C28569",
}
MODES = ("lock", "guide", "scheme", "snap")
DEFAULTS = {"lock": (1.0, 0.5), "guide": (0.3, 0.6), "scheme": (0.6, 0.6), "snap": (0.0, 0.0)}   # (strength, start)
CHROMA_WEIGHT = 2.0
NEUTRAL_CHROMA = 0.04   # scheme: pixels under this OKLab chroma are greys and keep their colour
BAYER4 = torch.tensor([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=torch.float32) / 16 - 15 / 32


def parse_palette(spec):
    """A preset name or "#rrggbb,#rrggbb,..." (commas or spaces) -> float [K, 3] sRGB in [0, 1], duplicates dropped."""
    text = PRESETS.get(spec.strip().lower().replace("-", "").replace(" ", ""), spec)
    colours = []
    for token in text.replace(",", " ").split():
        h = token.strip().lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) != 6 or any(c not in "0123456789abcdefABCDEF" for c in h):
            raise ValueError(f"not a palette preset ({', '.join(PRESETS)}) or #rrggbb colour: {token!r}")
        colour = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
        if colour not in colours:
            colours.append(colour)
    if not colours:
        raise ValueError("the palette has no colours")
    return torch.tensor(colours, dtype=torch.float32) / 255


def oklab(rgb):
    """[..., 3] sRGB in [0, 1] -> OKLab [..., 3]."""
    c = rgb.clamp(0, 1)
    c = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m1 = c.new_tensor([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                       [0.0883024619, 0.2817188376, 0.6299787005]])
    m2 = c.new_tensor([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                       [0.0259040371, 0.7827717662, -0.8086757660]])
    return ((c @ m1.T).clamp(min=0) ** (1 / 3)) @ m2.T


def from_oklab(lab):
    """OKLab [..., 3] -> sRGB [..., 3] in [0, 1] (clipped)."""
    m2 = lab.new_tensor([[1.0, 0.3963377774, 0.2158037573], [1.0, -0.1055613458, -0.0638541728],
                         [1.0, -0.0894841775, -1.2914855480]])
    m1 = lab.new_tensor([[4.0767416621, -3.3077115913, 0.2309699292], [-1.2684380046, 2.6097574011, -0.3413193965],
                         [-0.0041960863, -0.7034186147, 1.7076147010]])
    lin = ((lab @ m2.T) ** 3) @ m1.T
    lin = lin.clamp(0, 1)
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp(min=0.0031308) ** (1 / 2.4) - 0.055).clamp(0, 1)


def _space(rgb):
    lab = oklab(rgb)
    return lab * lab.new_tensor([1.0, CHROMA_WEIGHT, CHROMA_WEIGHT])


def _rgb(x):
    """Model space x [B, 4, H, W] -> sRGB [B, H, W, 3] in [0, 1]."""
    return ((x[:, :3].float().permute(0, 2, 3, 1) + 1) / 2).clamp(0, 1)


def _model(rgb, x):
    """sRGB [B, H, W, 3] back into x's RGB channels (alpha from x)."""
    return torch.cat([(rgb * 2 - 1).permute(0, 3, 1, 2).to(x.dtype), x[:, 3:]], 1)


def tone_palette(colours):
    """True for palettes better matched by tone than by colour: two colours, or every coloured entry within 50
    degrees of hue (Game Boy greens, sepia ramps, one-hue sets)."""
    if len(colours) <= 2:
        return True
    lab = oklab(colours.float())
    chroma = lab[:, 1:].norm(dim=-1)
    hue = torch.atan2(lab[:, 2], lab[:, 1])[chroma > NEUTRAL_CHROMA]
    if len(hue) < 2:
        return True
    diff = torch.remainder(hue[:, None] - hue[None] + torch.pi, 2 * torch.pi) - torch.pi
    return bool(diff.abs().max() < torch.pi * 50 / 180)


def _tone(x, q, p):
    """Tone matching: each sprite's opaque lightness, 2nd to 98th percentile, stretched over the palette's lightness
    range; distance on lightness alone."""
    L = q[..., 0]
    out = torch.empty_like(L)
    for i in range(len(L)):
        m = x[i, 3] > 0
        vals = L[i][m] if m.any() else L[i].reshape(-1)
        lo, hi = torch.quantile(vals, 0.02), torch.quantile(vals, 0.98)
        out[i] = (L[i] - lo) / (hi - lo).clamp(min=1e-3)
    pl = p[:, 0]
    return out[..., None] * (pl.max() - pl.min()) + pl.min(), pl


def assign(x, colours, allowed=None, dither=0.0, match="colour"):
    """x [B, 4, H, W] -> long [B, H, W]: each pixel's nearest palette entry. allowed: bool [B, K] limiting each row to
    some entries. dither: ordered (4x4 Bayer) dithering, offsets of this size in OKLab lightness added before matching.
    match: colour (weighted OKLab), tone (lightness stretched to the palette's range, see _tone) or auto (tone for
    tone_palette palettes)."""
    p = _space(colours.to(x.device).float())
    q = _space(_rgb(x))
    if match == "auto":
        match = "tone" if tone_palette(colours) else "colour"
    if match == "tone":
        lq, lp = _tone(x, q, p)
        q, p = torch.cat([lq, 0 * q[..., 1:]], -1), torch.stack([lp, 0 * lp, 0 * lp], -1)
    if dither:
        h, w = q.shape[1:3]
        bayer = BAYER4.to(q.device).repeat((h + 3) // 4, (w + 3) // 4)[:h, :w]
        q = q + torch.stack([bayer * dither, 0 * bayer, 0 * bayer], -1)
    d = ((q[..., None, :] - p) ** 2).sum(-1)    # [B, H, W, K]
    if allowed is not None:
        d = d + (~allowed.to(d.device))[:, None, None, :] * 1e4
    return d.argmin(-1)


def nearest(x, colours, allowed=None, dither=0.0, match="colour"):
    """x [B, 4, H, W] -> x with every pixel's RGB set to its nearest palette colour (alpha kept); see assign."""
    return _model(colours.to(x.device).float()[assign(x, colours, allowed, dither, match)], x)


def opaque(x):
    return x[:, 3:] > 0


def limit(x, colours, max_colors, match="auto"):
    """bool [B, K]: for each sprite the max_colors palette entries its opaque pixels use most."""
    k = len(colours)
    idx = assign(x, colours, match=match)
    counts = torch.stack([torch.bincount(i[m], minlength=k) for i, m in zip(idx, opaque(x)[:, 0])])
    top = torch.sort(counts, dim=1, descending=True, stable=True).indices[:, :max_colors]
    return torch.zeros(len(x), k, dtype=torch.bool, device=x.device).scatter_(1, top, True)


def _outline(x, threshold):
    """Opaque pixels darker than this OKLab lightness: [B, 1, H, W]."""
    return (oklab(_rgb(x))[..., 0] < threshold)[:, None] & opaque(x)


def snap(x, colours, dither=0.0, allowed=None, outline=0.0, match="auto", max_colors=0):
    """The finished sprite: every opaque pixel takes its nearest palette colour; transparent pixels unchanged.
    max_colors > 0 (when `allowed` is not given): each sprite keeps the max_colors entries it uses most.
    outline > 0: opaque pixels darker than that OKLab lightness become black (#000000), outlines in palettes with
    no black."""
    if allowed is None and 0 < max_colors < len(colours):
        allowed = limit(x, colours, max_colors, match)
    out = torch.where(opaque(x), nearest(x, colours, allowed, dither, match), x)
    if outline:
        out = torch.where(_outline(x, outline), torch.cat([-torch.ones_like(x[:, :3]), x[:, 3:]], 1), out)
    return out


def scheme_shift(x, hues_rgb, amount):
    """Turn each coloured pixel's OKLab hue toward the nearest of the scheme colours' hues by `amount` (0-1),
    keeping its lightness and chroma; greys stay grey."""
    lab = oklab(_rgb(x))
    target = oklab(hues_rgb.to(x.device))
    target = target[target[:, 1:].norm(dim=-1) > NEUTRAL_CHROMA]   # greys in the scheme give no hue
    if not len(target):
        return x
    hue = torch.atan2(lab[..., 2], lab[..., 1])
    chroma = lab[..., 1:].norm(dim=-1)
    goal = torch.atan2(target[:, 2], target[:, 1])
    diff = torch.remainder(goal - hue[..., None] + torch.pi, 2 * torch.pi) - torch.pi   # [B, H, W, K] in (-pi, pi]
    pick = diff.abs().argmin(-1, keepdim=True)
    turn = diff.gather(-1, pick)[..., 0] * amount * (chroma > NEUTRAL_CHROMA)
    new = hue + turn
    lab = torch.stack([lab[..., 0], chroma * torch.cos(new), chroma * torch.sin(new)], -1)
    return _model(from_oklab(lab), x)


class PaletteHook:
    """Edits the x0 estimate at each evaluation; see the module docstring for the modes.

    strength: the pull's weight (lock: at t = 0; guide and scheme: constant). t_start: the pull starts below this t
    (lock ramps linearly from 0 at t_start to strength at t = 0). max_colors > 0 (lock): when the pull starts, each
    sprite keeps only the max_colors palette entries its estimate uses most (snap: the finished sprite). outline > 0:
    pixels darker than this OKLab lightness are pulled to black (outlines kept in palettes with no black). dither
    (snap): ordered dithering amount. match: colour, tone or auto (see assign).
    """

    def __init__(self, colours, mode="lock", strength=1.0, t_start=0.75, max_colors=0, outline=0.0, dither=0.0,
                 match="auto"):
        if mode not in MODES:
            raise ValueError(f"palette mode must be one of {', '.join(MODES)}")
        self.colours, self.mode, self.strength, self.t_start = colours, mode, float(strength), float(t_start)
        self.max_colors, self.outline, self.dither = int(max_colors), float(outline), float(dither)
        self.match = ("tone" if tone_palette(colours) else "colour") if match == "auto" else match
        self.allowed = None

    def weight(self, t):
        if self.mode == "snap" or t > self.t_start + 1e-6 or self.strength == 0:
            return 0.0
        if self.mode == "lock":
            return self.strength * min(1.0, (self.t_start - t) / max(self.t_start, 1e-6))
        return self.strength

    def __call__(self, x0, t):
        w = self.weight(t)
        if not w:
            return x0
        x0 = x0.clamp(-1, 1)
        if self.mode == "scheme":
            target = scheme_shift(x0, self.colours, w)
        else:
            if self.max_colors and self.allowed is None and self.max_colors < len(self.colours):
                self.allowed = limit(x0, self.colours, self.max_colors, self.match)
            target = nearest(x0, self.colours, self.allowed, match=self.match)
        if self.outline and self.mode != "scheme":
            target = torch.where(_outline(x0, self.outline), -torch.ones_like(target), target)
        mask = opaque(x0)
        if self.mode == "scheme":
            w = 1.0   # the amount is already in the hue turn
        rgb = x0[:, :3] + w * (target[:, :3] - x0[:, :3])
        return torch.cat([torch.where(mask, rgb, x0[:, :3]), x0[:, 3:]], 1)

    def finish(self, x):
        if self.mode in ("lock", "snap"):
            return snap(x, self.colours, self.dither if self.mode == "snap" else 0.0, self.allowed, self.outline,
                        self.match, self.max_colors)
        if self.mode == "scheme":   # the rest of the way, so every coloured pixel ends on a scheme hue
            return torch.where(opaque(x), scheme_shift(x, self.colours, 1.0), x)
        return x
