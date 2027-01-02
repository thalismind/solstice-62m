"""Enlarge a finished sprite to 48x48 or 64x64 with hard pixels and none but its own colours."""
import numpy as np


def merge_colours(sprite, distance=24):
    """Turn each colour into a more common one within this RGB distance. The model's pixels are nearly all slightly
    different, and Scale3x only acts where neighbours are equal."""
    sprite, inside = sprite.copy(), sprite[..., 3] > 0
    sprite[~inside] = 0
    colours, index, counts = np.unique(sprite[inside][:, :3], axis=0, return_inverse=True, return_counts=True)
    kept, becomes = [], np.arange(len(colours))
    for i in np.argsort(-counts, kind="stable"):
        away = np.linalg.norm(colours[kept].astype(float) - colours[i], axis=1) if kept else np.array([np.inf])
        if away.min() < distance:
            becomes[i] = kept[away.argmin()]
        else:
            kept.append(i)
    sprite[inside, :3] = colours[becomes[index.ravel()]]
    return sprite


def scale2x(sprite):
    """The Scale2x rules, https://www.scale2x.it/algorithm"""
    p = np.pad(sprite, ((1, 1), (1, 1), (0, 0)), mode="edge")
    b, d, f, h = p[:-2, 1:-1], p[1:-1, :-2], p[1:-1, 2:], p[2:, 1:-1]

    def same(u, v):
        return (u == v).all(-1)
    edge = ~same(b, h) & ~same(d, f)
    out = np.repeat(np.repeat(sprite, 2, 0), 2, 1)
    for y, x, where, colour in ((0, 0, same(d, b), d), (0, 1, same(b, f), f), (1, 0, same(d, h), d), (1, 1, same(h, f), f)):
        out[y::2, x::2][where & edge] = colour[where & edge]
    return out


def scale3x(sprite):
    """The Scale3x rules, https://www.scale2x.it/algorithm"""
    p = np.pad(sprite, ((1, 1), (1, 1), (0, 0)), mode="edge")
    (a, b, c), (d, e, f), (g, h, i) = [[p[y:y + len(sprite), x:x + len(sprite)] for x in range(3)] for y in range(3)]

    def same(u, v):
        return (u == v).all(-1)
    top_left = same(d, b) & ~same(b, f) & ~same(d, h)
    top_right = same(b, f) & ~same(b, d) & ~same(f, h)
    low_left = same(d, h) & ~same(d, b) & ~same(h, f)
    low_right = same(h, f) & ~same(d, h) & ~same(b, f)
    rules = [[(top_left, d), (top_left & ~same(e, c) | top_right & ~same(e, a), b), (top_right, f)],
             [(top_left & ~same(e, g) | low_left & ~same(e, a), d), (np.zeros_like(top_left), e),
              (top_right & ~same(e, i) | low_right & ~same(e, c), f)],
             [(low_left, d), (low_left & ~same(e, i) | low_right & ~same(e, g), h), (low_right, f)]]
    out = np.repeat(np.repeat(sprite, 3, 0), 3, 1)
    for y, row in enumerate(rules):
        for x, (where, colour) in enumerate(row):
            out[y::3, x::3][where] = colour[where]
    return out


def enlarge(sprite, size=48):
    """RGBA uint8 [32, 32, 4] -> [size, size, 4]. 48: Scale3x to 96, then each 2x2 block becomes its most typical pixel.
    64: Scale2x, an exact doubling. A 48x48 sprite goes to 64 through 192: Scale2x twice, then 3x3 blocks."""
    big = merge_colours(sprite)
    if size == 48:
        big = scale3x(big)
    else:
        big = scale2x(big) if len(big) == 32 else scale2x(scale2x(big))
    k = len(big) // size
    blocks = big.reshape(size, k, size, k, 4).swapaxes(1, 2).reshape(size, size, k * k, 4).astype(float)
    inside = blocks[..., 3] > 0
    count = inside.sum(-1)
    mean = (blocks[..., :3] * inside[..., None]).sum(2) / np.maximum(count, 1)[..., None]
    away = np.where(inside, np.linalg.norm(blocks[..., :3] - mean[:, :, None], axis=-1), np.inf)
    out = np.take_along_axis(blocks, away.argmin(-1)[..., None, None], 2)[:, :, 0]
    out[count * 2 < k * k] = 0
    return out.astype(np.uint8)
