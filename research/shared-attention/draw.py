"""Draw matching sets of sprites, with and without shared attention.

    python research/shared-attention/draw.py "iron sword, side view" "gold sword, side view" "wooden sword, side view" --out swords.png
    python research/shared-attention/draw.py --sets research/shared-attention/sets.txt --methods all --out test.png      # the test in README.md

You get a row for each method, with one set after another: a set is the prompts from left to right, from one seed.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from sharing import Shared, agreement

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G  # noqa: E402

CORE = ("core",)
METHODS = {   # label, the same noise for the whole set, options of Shared
    "seeds": ("a seed for each sprite", False, None),
    "same": ("same seed", True, None),
    "first": ("same seed, first, enc+dec", True, {}),
    "first-core": ("same seed, first, core", True, {"blocks": CORE}),
    "others-core": ("same seed, all, core", True, {"blocks": CORE, "mutual": True}),
    "no-positions": ("first, core, no positions", True, {"blocks": CORE, "positions": False}),
    "adain": ("first, core, AdaIN", True, {"blocks": CORE, "match": True}),
    "others-seeds": ("a seed each, all, core", False, {"blocks": CORE, "mutual": True}),
}
DEFAULT = ["seeds", "same", "first"]


@torch.inference_mode()
def draw(backend, encoder, sets, seeds, methods):
    """[{method: sprites}] for each list of prompts, seed by seed. Sets of the same size are drawn in one batch."""
    out = [{} for _ in sets]
    for size in sorted({len(prompts) for prompts in sets}):
        members = [n for n, prompts in enumerate(sets) if len(prompts) == size]
        conditions, empty = encoder.encode_many([p for n in members for _ in seeds for p in sets[n]])
        for name in methods:
            _, same, options = METHODS[name]
            noise = [s if same else 1000 + s * size + i for _ in members for s in seeds for i in range(size)]
            model = backend if options is None else Shared(backend, size, **options)
            x = G.sample(model, conditions, empty, backend.steps, 4.0, 0, backend.sampler, len(noise), seeds=noise)
            for n, mine in zip(members, x.split(size * len(seeds))):
                out[n][name] = mine
    return out


def sheet(blocks, scale=2):
    """blocks: [(title, sprites in a set, {method: sprites})]"""
    cell, left, head, gap = 32 * scale + 4, 190, 22, 14
    wide = max(len(next(iter(rows.values()))) * cell + len(next(iter(rows.values()))) // size * gap for _, size, rows in blocks)
    page = Image.new("RGB", (left + wide, sum(head + cell * len(rows) for _, _, rows in blocks)), (24, 28, 48))
    pen, y = ImageDraw.Draw(page), 0
    for title, size, rows in blocks:
        pen.text((6, y + 5), title, fill=(255, 214, 110))
        y += head
        for name, x in rows.items():
            pen.text((6, y + cell // 2 - 6), METHODS[name][0], fill="white")
            for i, sprite in enumerate(G.to_images(x)):
                sprite = sprite.resize((32 * scale,) * 2, Image.Resampling.NEAREST)
                page.paste(sprite, (left + i * cell + i // size * gap, y + 2), sprite)
            y += cell
    return page


def read_sets(path):
    """[(name, prompts)]"""
    sets = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("["):
            sets.append((line.strip("[]"), []))
        elif line and line[0] != "#":
            sets[-1][1].append(line)
    return sets


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt", nargs="*", help="the sprites of one set; the first is the one the others look at")
    p.add_argument("--sets", type=Path, help="a file of sets instead")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=[*METHODS, "all"], default=DEFAULT)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--json", type=Path, help="also save the agreement of every set")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    sets = read_sets(a.sets) if a.sets else [("your set", a.prompt)]
    if any(len(prompts) < 2 for _, prompts in sets):
        p.error("a set needs two prompts or more")
    methods = list(METHODS) if "all" in a.methods else a.methods
    device = G.resolve_device(a.device)
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device)
    encoder, seeds = G.TextEncoder(a.text_encoder, device), range(a.seed, a.seed + a.seeds)
    blocks = [(name, len(prompts), rows) for (name, prompts), rows in zip(sets, draw(backend, encoder, [p for _, p in sets], seeds, methods))]
    scores = {m: {name: agreement(rows[m], size).tolist() for name, size, rows in blocks} for m in methods}
    print("How far the outlines of a set agree (mean overlap of every two)")
    for name, _, _ in blocks:
        print(f"  {name}")
        for m in methods:
            print(f"    {METHODS[m][0]:30s}{torch.tensor(scores[m][name]).mean():6.2f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(blocks).save(a.out)
    if a.json:
        a.json.write_text(json.dumps(scores))
    print("saved", a.out)
    return blocks


if __name__ == "__main__":
    main()
