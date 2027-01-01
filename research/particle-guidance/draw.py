"""Draw a batch of one prompt with and without particle guidance. The same column starts from the same noise.
Only `eddy` changes its start: it takes the batch mean out of that noise first.

    python research/particle-guidance/draw.py "wizard tower, front view" --out towers.png
    python research/particle-guidance/draw.py "green frog, front view" --feature colour --strength 0.25 --out frogs.png
"""
import argparse
import sys
from pathlib import Path

import torch
from particles import FEATURES, Push, sample
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G  # noqa: E402


def noise(seeds, device):
    return torch.cat([torch.randn((1, 4, 32, 32), generator=torch.Generator(device).manual_seed(s), device=device)
                      for s in seeds])


def sheet(rows, show=16, scale=3):
    cell, left = 32 * scale + 6, 110
    page = Image.new("RGB", (left + cell * min(show, len(next(iter(rows.values())))), cell * len(rows)), (24, 28, 48))
    for j, (name, x) in enumerate(rows.items()):
        ImageDraw.Draw(page).text((6, j * cell + cell // 2 - 6), name, fill="white")
        for i, sprite in enumerate(G.to_images(x[:show])):
            sprite = sprite.resize((32 * scale,) * 2, Image.Resampling.NEAREST)
            page.paste(sprite, (left + i * cell, j * cell + 3), sprite)
    return page


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--feature", choices=FEATURES, default="outline")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=6, help="how many of the 20 steps push (default 6)")
    p.add_argument("--margin", type=int, default=2, help="outer pixels where the push may not add opacity (default 2)")
    p.add_argument("--guidance", type=float, default=4.0)
    p.add_argument("--batch", type=int, default=64, help="sprites that push each other (default 64, as tested)")
    p.add_argument("--show", type=int, default=16, help="how many go on the sheet")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    if a.batch < 3:
        p.error("--batch needs at least 3 sprites to push apart")
    device = G.resolve_device(a.device)
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device)
    condition, empty = (tuple(v.expand(a.batch, *v.shape[1:]) for v in c)
                        for c in G.TextEncoder(a.text_encoder, device).encode_many([a.prompt]))
    start = noise(range(a.seed, a.seed + a.batch), device)
    rows = {name: sample(backend, condition, empty, start, pushes, a.guidance)[0]
            for name, pushes in (("plain", []), ("pushed apart", [Push(a.feature, a.strength, a.steps, a.margin)]))}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(rows, a.show).save(a.out)
    print("saved", a.out)
    return rows


if __name__ == "__main__":
    main()
