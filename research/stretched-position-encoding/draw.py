"""Draw 48x48 or 64x64 sprites with the 32x32 model, one row for each way of doing it.

    python research/stretched-position-encoding/draw.py "owl on a branch, front view" --out owl.png
    python research/stretched-position-encoding/draw.py "red apple, front view" --methods sprite hires --seeds 8 --out apple.png
    python research/stretched-position-encoding/draw.py "red apple, front view" --size 64 --out apple64.png
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from canvas import Patches, Whole, finer_noise, sample
from enlarge import enlarge
from PIL import Image, ImageDraw

import generate as G

METHODS = {"sprite": "the 32x32 sprite", "extended": "direct, extended", "stretched": "direct, stretched",
           "patches": "direct, patches", "hires": "hires fix, stretched", "partial": "partial pass, stretched",
           "hires-patches": "hires fix, patches", "two-steps": "hires fix to 48, then 64"}
AT = {48: [m for m in METHODS if m != "two-steps"], 64: ["sprite", "stretched", "hires", "partial", "two-steps"]}


def noise(seeds, size, device):
    return torch.cat([torch.randn((1, 4, size, size), generator=torch.Generator(device).manual_seed(s), device=device)
                      for s in seeds])


def enlarged(x, size):
    """Finished (or nearly finished) sprites as clean larger ones, in the form the model learned."""
    big = np.stack([enlarge(np.asarray(image), size) for image in G.to_images(x)])
    big = torch.from_numpy(big).to(x).permute(0, 3, 1, 2) / 255
    inside = (big[:, 3:] > 0.5).to(x)
    return torch.cat([(big[:, :3] * 2 - 1) * inside, inside * 2 - 1], 1)


def draw(backend, condition, empty, seeds, methods, level=0.6, steps=None, size=48):
    """{method: sprites}. level: the noise level at which hires fix and the partial pass go to the large canvas."""
    whole, device = Whole(backend), backend.device
    small, large = noise(seeds, 32, device), noise(seeds, size, device)

    def run(runner, x, **more):
        return sample(backend, runner, condition, empty, x, steps=steps, **more)
    out = {}
    if {"sprite", "hires", "hires-patches", "two-steps"} & set(methods):
        finished = run(backend, small)[0]
        start = (1 - level) * enlarged(finished, size) + level * large
    for name in methods:
        if name == "sprite":
            out[name] = finished
        elif name == "partial":   # stop at the level, enlarge the estimate, keep the noise that was left
            x, estimate = run(backend, small, stop=level)
            left = (x - (1 - level) * estimate) / level
            # at 64 the added noise needs its own seeds: with the sprite's, it could repeat numbers from the first pass
            fresh = noise(seeds, 96, device) if size == 48 else noise([s + 500_000 for s in seeds], 64, device)
            x = (1 - level) * enlarged(estimate, size) + level * finer_noise(left, fresh)
            out[name] = run(whole, x, start=level)[0]
        elif name == "two-steps":
            x = (1 - level) * enlarged(finished, 48) + level * noise(seeds, 48, device)
            x = (1 - level) * enlarged(run(whole, x, start=level)[0], size) + level * large
            out[name] = run(whole, x, start=level)[0]
        elif name.startswith("hires"):
            out[name] = run(Patches(backend) if name.endswith("patches") else whole, start, start=level)[0]
        else:
            runner = Patches(backend) if name == "patches" else Whole(backend, name)
            out[name] = run(runner, large)[0]
    return out


def sheet(rows, side=192):
    cell, left = side + 8, 160
    page = Image.new("RGB", (left + cell * len(next(iter(rows.values()))), cell * len(rows)), (24, 28, 48))
    for j, (name, x) in enumerate(rows.items()):
        ImageDraw.Draw(page).text((6, j * cell + cell // 2 - 6), METHODS[name], fill="white")
        for i, sprite in enumerate(G.to_images(x)):
            sprite = sprite.resize((side, side), Image.Resampling.NEAREST)
            page.paste(sprite, (left + i * cell, j * cell + 4), sprite)
    return page


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, help="default: all that work at this size")
    p.add_argument("--size", type=int, choices=AT, default=48, help="of the large canvas (default 48)")
    p.add_argument("--level", type=float, default=0.6, help="where hires fix and the partial pass start (default 0.6)")
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT,
                   help="default Turbo 20-step; the results page used pytorch/d62-1224/teacher.safetensors (Regular)")
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    if not 0 < a.level < 1:
        p.error("--level must be between 0 and 1")
    methods = a.methods or AT[a.size]
    if set(methods) - set(AT[a.size]):
        p.error(f"--size {a.size} has these methods: {', '.join(AT[a.size])}")
    device = G.resolve_device(a.device)
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device)
    condition, empty = (tuple(v.expand(a.seeds, *v.shape[1:]) for v in c)
                        for c in G.TextEncoder(a.text_encoder, device).encode_many([a.prompt]))
    rows = draw(backend, condition, empty, range(a.seed, a.seed + a.seeds), methods, a.level, size=a.size)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(rows).save(a.out)
    print("saved", a.out)
    return rows


if __name__ == "__main__":
    main()
