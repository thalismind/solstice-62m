"""Draw with a sprite in the model's self-conditioning input, next to img2img from the same sprite.

    python research/self-conditioning-injection/compare_injection.py --out injection.png
    python research/self-conditioning-injection/compare_injection.py "green slime" --source sprite.png --out slime.png

Without prompts, the model first draws the 8 sources of the test (prompts.txt), and then each is used twice: with its own
prompt, and with one that has nothing to do with it (--other). --source takes a 32x32 PNG with a transparent background.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from injection import Injected, dark_edge, overlap
from PIL import Image, ImageDraw

import generate as G

HERE = Path(__file__).resolve().parent
METHODS = {   # name: (title, settings)
    "none": ("no source", None),
    "0.6-8": ("60%, 8 steps", dict(amount=0.6, steps=8)),
    "1-15": ("100%, 15 steps", dict(amount=1, steps=15)),
    "1-30": ("100%, all 30 steps", dict(amount=1, steps=30)),
    "img2img-0.7": ("img2img 0.7", 0.7),
}


def tidy(x):
    """A finished sprite as clean input: fully opaque or empty, and no colour where it is empty."""
    inside = (x[:, 3:] > 0).to(x)
    return torch.cat([x[:, :3].clamp(-1, 1) * inside, inside * 2 - 1], 1)


def draw(backend, rows, empty, sources, seeds, methods, guidance=4.0):
    """{method: finished sprites, a row for each source and seed}"""
    n = len(rows[0])
    empty = tuple(c.expand(n, *c.shape[1:]) for c in empty)
    out = {}
    for name in methods:
        how = METHODS[name][1]
        more = dict(init=sources, strength=how) if isinstance(how, float) else {}
        model = Injected(backend, empty, sources, **how) if isinstance(how, dict) else backend
        out[name] = G.sample(model, rows, empty, backend.steps, guidance, 0, backend.sampler, n, seeds=seeds, **more)
    return out


def interval(values, draws=10_000, seed=0):
    """Mean and 95% bootstrap interval. values: [sources, seeds]; whole sources are redrawn."""
    values = np.asarray(values, float).mean(1)
    means = values[np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))].mean(1)
    return values.mean(), *np.quantile(means, [0.025, 0.975])


def sheet(sources, blocks, labels, seeds, scale=3):
    """A row for each source: the source, then for each prompt and method its seeds."""
    cell, left, top = 32 * scale + 4, 110, 40
    methods = len(next(iter(blocks.values())))
    page = Image.new("RGB", (left + len(blocks) * (methods * cell * seeds + 12), top + cell * len(sources)), (68, 74, 96))
    pen = ImageDraw.Draw(page)
    pen.text((6, 22), "source", fill="white")

    def paste(x, y, sprite):
        sprite = sprite.resize((32 * scale,) * 2, Image.Resampling.NEAREST)
        page.paste(sprite, (x, y), sprite)
    for i, s in enumerate(G.to_images(sources)):
        paste(4, top + i * cell, s)
    for b, (title, out) in enumerate(blocks.items()):
        start = left + b * (methods * cell * seeds + 12)
        pen.text((start + 4, 4), title, fill=(255, 220, 120))
        for m, (name, x) in enumerate(out.items()):
            pen.text((start + m * cell * seeds + 4, 22), labels[name], fill="white")
            for k, s in enumerate(G.to_images(x)):
                paste(start + (m * seeds + k % seeds) * cell, top + k // seeds * cell, s)
    return page


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompts", nargs="*")
    p.add_argument("--source", type=Path, help="a sprite of your own for every prompt")
    p.add_argument("--other", default="blue slime", help='a prompt unrelated to the sources; "" for none')
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", default="pytorch/d62-1224/teacher.safetensors")
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--out", type=Path, required=True, help="the sheet; the numbers go beside it as .json")
    a = p.parse_args(argv)
    prompts = a.prompts or (HERE / "prompts.txt").read_text().splitlines()
    device = G.resolve_device(a.device)
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device, cuda_graph=device.type == "cuda")
    condition, empty = G.TextEncoder(a.text_encoder, device).encode_many([*prompts, a.other or prompts[0]])
    n, seeds = len(prompts), [s for _ in prompts for s in range(a.seed, a.seed + a.seeds)]
    own = tuple(c[:n].repeat_interleave(a.seeds, 0) for c in condition)
    other = tuple(c[n:].expand(len(seeds), *c.shape[1:]) for c in condition)
    if a.source:
        sources = tidy(G.init_from_image(Image.open(a.source)).to(device)).expand(n, -1, -1, -1)
    else:   # from noise that isn't used again below
        sources = tidy(G.sample(backend, tuple(c[:n] for c in condition), empty, backend.steps, 4.0, 0, backend.sampler, n,
                                seeds=[a.seed + 1000 + i for i in range(n)]))
    each = sources.repeat_interleave(a.seeds, 0)
    blocks = {"the source's own prompt" if not a.source else "the prompt": draw(backend, own, empty, each, seeds, a.methods)}
    if a.other:
        blocks[a.other] = draw(backend, other, empty, each, seeds, a.methods)
    table = {title: {name: {"overlap": interval(overlap(x, each).view(n, -1).cpu()),
                            "dark_edge": interval(dark_edge(x).view(n, -1).cpu())} for name, x in out.items()}
             for title, out in blocks.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(sources, blocks, {k: v[0] for k, v in METHODS.items()}, a.seeds).save(a.out, optimize=True)
    a.out.with_suffix(".json").write_text(json.dumps(table, indent=1))
    for title, rows in table.items():
        print(title)
        for name, r in rows.items():
            print(f"  {name:12} outline overlap {r['overlap'][0]:.3f} ({r['overlap'][1]:.3f} to {r['overlap'][2]:.3f})"
                  f"   dark edge {r['dark_edge'][0]:.1%} ({r['dark_edge'][1]:.1%} to {r['dark_edge'][2]:.1%})")
    return blocks


if __name__ == "__main__":
    main()
