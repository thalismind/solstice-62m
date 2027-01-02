"""Draw a prompt with and without topological guidance, from the same seeds.

    python research/topological-guidance/draw.py "four copper coins in two rows" --parts 4 --holes 0 --out coins.png
    python research/topological-guidance/draw.py "playing card, five of hearts" --parts 5 --colour b9281e --ground f0eae2 --out hearts.png
    python research/topological-guidance/draw.py --prompts research/topological-guidance/prompts.csv --seeds 8 --out test.png

You get a sheet with a row for each method and a column for each seed, the computed parts and holes under every sprite, and
the number of sprites where they match the target. That is a count of separate shapes, not of objects: two coins that touch
are one part. Look at the sheet to count objects.
"""
import argparse
import csv
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
import generate as G  # noqa: E402
from topology import ThroughModel, Topology, count  # noqa: E402

METHODS = {"none": "no guidance", "guided": "guided", "direct": "estimate only"}


def rgb(text):
    return tuple(int(text.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) if text else None


def number(text):
    return None if text in (None, "", "any") else int(text)


def read(path):
    """[{prompt, parts, holes, colour, ground}] from a CSV file."""
    with open(path, encoding="utf-8", newline="") as f:
        return [dict(prompt=r["prompt"], parts=number(r["parts"]), holes=number(r["holes"]), colour=rgb(r["colour"]),
                     ground=rgb(r["ground"])) for r in csv.DictReader(f)]


def tally(x, item):
    """[(parts, holes)] of sprites x, and how many match the target. On transparency, a part under 12 pixels or a hole of one
    pixel means no match (shown with a +); on a colour, regions under 3 pixels and holes of one are left out."""
    masks = (Topology(colour=item["colour"], ground=item["ground"]).mask(x) > 0.5).cpu().numpy()
    found, matches = [], 0
    for m in masks:
        small = (3, 2) if item["colour"] else (12, 2)
        c = count(m, *small)
        stray = not item["colour"] and c != count(m)
        matches += not stray and all(w is None or w == n for w, n in zip((item["parts"], item["holes"]), c))
        found.append(f"{c[0]}, {c[1]}" + "+" * stray)
    return found, matches


def draw(backend, encoder, item, seeds, methods, strength=0.6, t_end=0.6, batch=16):
    """{method: sprites}, all from the same noise."""
    condition, empty = encoder.encode_many([item["prompt"]])
    want = {k: item[k] for k in ("parts", "holes", "colour", "ground")}
    out = {}
    for name in methods:
        model = ThroughModel(backend, Topology(t_end=t_end, **want), strength) if name == "guided" else backend
        hook = Topology(t_end=0.3, blur=0.7, **want) if name == "direct" else None
        rows = [list(seeds[i:i + batch]) for i in range(0, len(seeds), batch)]
        out[name] = torch.cat([G.sample(model, condition, empty, backend.steps, 4.0, 0, backend.sampler, len(row),
                                        palette=hook, seeds=row) for row in rows])
    return out


def sheet(blocks, columns, scale=3):
    """blocks: [(title, {method: (sprites, counts)})]"""
    cell, left, head = 32 * scale + 6, 110, 22
    page = Image.new("RGB", (left + cell * columns, sum(head + (cell + 12) * len(rows) for _, rows in blocks)), (70, 84, 120))
    pen, y = ImageDraw.Draw(page), 0
    for title, rows in blocks:
        pen.text((6, y + 5), title, fill=(255, 214, 110))
        y += head
        for name, (x, counts) in rows.items():
            pen.text((6, y + cell // 2 - 6), METHODS[name], fill="white")
            for i, sprite in enumerate(G.to_images(x)):
                sprite = sprite.resize((32 * scale,) * 2, Image.Resampling.NEAREST)
                page.paste(sprite, (left + i * cell, y + 2), sprite)
                pen.text((left + i * cell + 2, y + cell - 2), counts[i], fill="white")
            y += cell + 12
    return page


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt", nargs="?")
    p.add_argument("--parts", help="separate parts (a number, or any)")
    p.add_argument("--holes", help="holes (a number, or any)")
    p.add_argument("--colour", help="count areas of this colour (hex) instead of the sprite's transparency")
    p.add_argument("--ground", help="the colour around those areas (hex)")
    p.add_argument("--prompts", type=Path, help="a CSV file with prompt, parts, holes, colour, ground")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=["none", "guided"])
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--strength", type=float, default=0.6)
    p.add_argument("--t-end", type=float, default=0.6, help="the noise level where the guidance stops")
    p.add_argument("--checkpoint", default="pytorch/d62-1224/student-20-step.safetensors")
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    if bool(a.prompt) == bool(a.prompts):
        p.error("give a prompt, or --prompts")
    if bool(a.colour) != bool(a.ground):
        p.error("--colour and --ground go together")
    items = read(a.prompts) if a.prompts else [dict(prompt=a.prompt, parts=number(a.parts), holes=number(a.holes),
                                                    colour=rgb(a.colour), ground=rgb(a.ground))]
    if any(i["parts"] is None and i["holes"] is None for i in items):
        p.error("say how many --parts or --holes you want")
    device = G.resolve_device(a.device)
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device)
    if not backend.guided and a.t_end <= 0.75 and "guided" in a.methods:
        p.error("the Regular model needs --t-end 0.76 or more (see README.md)")
    encoder, seeds, blocks = G.TextEncoder(a.text_encoder, device), range(a.seed, a.seed + a.seeds), []
    for item in items:
        rows = {}
        for name, x in draw(backend, encoder, item, seeds, a.methods, a.strength, a.t_end).items():
            found, matches = tally(x, item)
            rows[name] = (x, found)
            print(f"{item['prompt'][:52]:54s}{METHODS[name]:15s}{matches:3d} of {len(seeds)} match the target")
        blocks.append((item["prompt"], rows))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(blocks, a.seeds).save(a.out)
    print("saved", a.out)
    return blocks


if __name__ == "__main__":
    main()
