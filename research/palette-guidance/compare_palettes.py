"""Draw the same sprites inside a palette in several ways, and measure them.

    python research/palette-guidance/compare_palettes.py --palette pico8 --out pico8.png
    python research/palette-guidance/compare_palettes.py "red dragon" --palette "#1b1f3b,#e8e3d3" --methods plain snap lock --out duo.png

Without prompts it draws the 16 of the test (prompts.txt). One row for each prompt, one column for each method, and the
seeds side by side in each cell.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from pulls import Flat, colours, interval, isolated, recoloured, reshaped, rewrite

import generate as G
import palette as P

HERE = Path(__file__).resolve().parent

HOOK = P.PaletteHook
METHODS = {   # name: (title, hook class, its settings, written into x)
    "plain": ("no palette", None, {}, False),
    "snap": ("snap at the end", HOOK, dict(mode="snap"), False),
    "dither": ("snap, dithered", HOOK, dict(mode="snap", dither=0.08), False),
    "lock": ("lock (default)", HOOK, dict(t_start=0.5), False),
    "lock-6": ("lock, 6 colours", HOOK, dict(t_start=0.5, max_colors=6), False),
    "lock-4": ("lock, 4 colours", HOOK, dict(t_start=0.5, max_colors=4), False),
    "lock-outline": ("lock, outline", HOOK, dict(t_start=0.5, outline=0.22), False),
    "guide": ("guide 0.3", HOOK, dict(mode="guide", strength=0.3, t_start=0.6), False),
    "guide-0.6": ("guide 0.6", HOOK, dict(mode="guide", strength=0.6, t_start=0.6), False),
    "full-0.5": ("full from 0.5", Flat, dict(t_start=0.5), False),
    "rewrite-0.5": ("full 0.5, in x", Flat, dict(t_start=0.5), True),
    "rewrite-0.75": ("full 0.75, in x", Flat, dict(t_start=0.75), True),
    "rewrite-ramp-1": ("slow from 1, in x", HOOK, dict(t_start=1.0), True),
}


def draw(backend, encoder, prompts, seeds, colour_list, methods, match="auto", guidance=4.0):
    """{method: uint8 sprites [prompts, seeds, 32, 32, 4]}"""
    condition, empty = encoder.encode_many(prompts)
    n = len(prompts) * len(seeds)
    condition = tuple(c.repeat_interleave(len(seeds), 0) for c in condition)
    empty = tuple(c.expand(n, *c.shape[1:]) for c in empty)
    all_seeds = list(seeds) * len(prompts)

    def sample(hook=None):
        return G.sample(backend, condition, empty, backend.steps, guidance, 0, backend.sampler, n, palette=hook,
                        seeds=all_seeds)
    plain, out = sample(), {}
    for name in methods:
        _, kind, settings, into_x = METHODS[name]
        hook = kind and kind(colour_list, match=match, **settings)
        if hook is None:
            x = plain
        elif hook.mode == "snap":
            x = hook.finish(plain)
        elif into_x:
            x = rewrite(backend, condition, empty, backend.steps, guidance, all_seeds, hook)
        else:
            x = sample(hook)
        out[name] = np.stack([np.asarray(i) for i in G.to_images(x)]).reshape(len(prompts), len(seeds), 32, 32, 4)
    return out


def measure(out):
    """{method: {measure: [mean, low, high]}}; `less_isolated` is snap minus the method, sprite by sprite."""
    plain, snapped = out["plain"], out["snap"]
    table = {}
    for name, sprites in out.items():
        def each(f):
            return [[f(s, plain[i, j], snapped[i, j]) for j, s in enumerate(row)] for i, row in enumerate(sprites)]
        table[name] = {"isolated": interval(each(lambda s, p, q: isolated(s))),
                       "less_isolated": interval(each(lambda s, p, q: isolated(q) - isolated(s))),
                       "colours": interval(each(lambda s, p, q: colours(s))),
                       "reshaped": interval(each(lambda s, p, q: reshaped(s, p))),
                       "recoloured": interval(each(lambda s, p, q: recoloured(s, q)))}
    return table


def sheet(out, prompts, colour_list, scale=3):
    seeds = next(iter(out.values())).shape[1]
    cell, left, top = 32 * scale + 4, 150, 34
    width = cell * seeds + 8
    page = Image.new("RGB", (left + width * len(out), top + cell * len(prompts)), (68, 74, 96))
    pen = ImageDraw.Draw(page)
    swatch = min(12, (left - 12) // max(1, min(len(colour_list), 27)))
    for k, c in enumerate((colour_list * 255).round().int().tolist()):
        x, y = 6 + k % 27 * swatch, 4 + k // 27 * swatch
        pen.rectangle((x, y, x + swatch - 1, y + swatch - 1), fill=tuple(c))
    for m, (name, sprites) in enumerate(out.items()):
        pen.text((left + m * width + 4, 12), METHODS[name][0], fill="white")
        for i, row in enumerate(sprites):
            for j, s in enumerate(row):
                s = Image.fromarray(s).resize((32 * scale,) * 2, Image.Resampling.NEAREST)
                page.paste(s, (left + m * width + j * cell, top + i * cell), s)
    for i, prompt in enumerate(prompts):
        words, lines = prompt.split(), [""]
        for w in words:
            if len(lines[-1]) + len(w) > 20:
                lines.append("")
            lines[-1] += w + " "
        pen.multiline_text((6, top + i * cell + cell // 2 - 8 * len(lines)), "\n".join(lines), fill="white")
    return page


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompts", nargs="*")
    p.add_argument("--palette", default="pico8", help=f"{', '.join(P.PRESETS)}, or your own colours as #rrggbb,#rrggbb")
    p.add_argument("--match", choices=("auto", "colour", "tone"), default="auto")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    p.add_argument("--checkpoint", default="pytorch/d62-1224/teacher.safetensors",
                   help="default Regular, as in the test; rewriting x was tried on Regular only")
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--out", type=Path, required=True, help="the sheet; the numbers go beside it as .json")
    a = p.parse_args(argv)
    prompts = a.prompts or (HERE / "prompts.txt").read_text().splitlines()
    colour_list = P.parse_palette(a.palette)
    device = G.resolve_device(a.device)
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device, cuda_graph=device.type == "cuda")
    encoder = G.TextEncoder(a.text_encoder, device)
    out = draw(backend, encoder, prompts, a.seeds, colour_list, dict.fromkeys(["plain", "snap", *a.methods]), a.match)
    table = measure(out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(out, prompts, colour_list).save(a.out, optimize=True)
    a.out.with_suffix(".json").write_text(json.dumps(table, indent=1))
    print(f"{'method':16}isolated  less than snap (95%)       colours  reshaped  recoloured")
    for name, t in table.items():
        less = t["less_isolated"]
        print(f"{name:16}{t['isolated'][0]:8.3f}  {less[0]:6.3f} ({less[1]:6.3f} to {less[2]:6.3f})  {t['colours'][0]:8.1f}"
              f"  {t['reshaped'][0]:8.2%}  {t['recoloured'][0]:10.1%}")
    return out


if __name__ == "__main__":
    main()
