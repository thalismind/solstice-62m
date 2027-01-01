"""Give parts of a sprite, or cells of a larger canvas, their own prompts.

    python research/regional-prompting/draw.py parts "two potion bottles side by side" --left "red potion bottle" --right "blue potion bottle" --out potions.png
    python research/regional-prompting/draw.py grid "one large tree, leafy green tree crown, dense foliage" "one large tree, one thick brown tree trunk with roots on grass" --columns 1 --out tree.png

The tests in README.md:

    python research/regional-prompting/draw.py parts --tests research/regional-prompting/parts.txt --out parts.png
    python research/regional-prompting/draw.py grid --tests research/regional-prompting/grids.txt --out grids.png

Columns are seeds.
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G  # noqa: E402
from regions import Grid, Parts, noise, part  # noqa: E402

PARTS = {"one": "one prompt", "phrases": "whole + phrase", "phrases-whole": "whole + phrase, and whole at 0.3",
         "short": "phrase only, and whole at 0.3"}


def encode(encoder, prompts):
    """Each prompt as a condition with one row, and the empty prompt."""
    conditions, empty = encoder.encode_many(prompts)
    return [tuple(c[i:i + 1] for c in conditions) for i in range(len(prompts))], empty


def draw_parts(backend, encoder, whole, phrases, one, seeds):
    """{method: sprites}. phrases: {side: phrase}. one: a single prompt that says everything, or None."""
    sides = list(phrases)
    texts = [whole, *phrases.values(), *(f"{whole}, {p}" for p in phrases.values()), one or whole]
    prompts, empty = encode(encoder, texts)
    short, full = prompts[1:1 + len(sides)], prompts[1 + len(sides):-1]
    start = noise(seeds, 32, 32, backend.device)
    masks = [part(s) for s in sides]
    out = {}
    if one:   # a single region that covers everything is the ordinary sampler
        out["one"] = Parts(backend, [(prompts[-1], torch.ones(1, 1, 32, 32))]).sample(start, empty)
    out["phrases"] = Parts(backend, list(zip(full, masks))).sample(start, empty)
    out["phrases-whole"] = Parts(backend, list(zip(full, masks)), prompts[0]).sample(start, empty)
    out["short"] = Parts(backend, list(zip(short, masks)), prompts[0]).sample(start, empty)
    return {PARTS[k]: v for k, v in out.items()}


def draw_grid(backend, encoder, prompts, columns, seeds, seam=0.3):
    """{method: canvases}, separate cells first."""
    conditions, empty = encode(encoder, prompts)
    out = {}
    for label, weight in (("separate cells", 0), ("joined", seam)):
        grid = Grid(backend, conditions, columns, weight)
        out[label] = grid.sample(noise(seeds, grid.height, grid.width, backend.device), empty)
    return out


def sheet(blocks, scale=3):
    """blocks: [(title, {label: pictures})]"""
    gap, left, head = 8, 220, 24
    page = Image.new("RGB", (left + max(len(x) * (x.shape[-1] * scale + gap) for _, rows in blocks for x in rows.values()),
                             sum(head + sum(x.shape[-2] * scale + gap for x in rows.values()) for _, rows in blocks)),
                     (24, 28, 48))
    pen, y = ImageDraw.Draw(page), 0
    for title, rows in blocks:
        pen.text((6, y + 5), title, fill=(255, 214, 110))
        y += head
        for label, x in rows.items():
            height, width = x.shape[-2] * scale, x.shape[-1] * scale
            pen.text((6, y + height // 2 - 6), label, fill="white")
            for i, picture in enumerate(G.to_images(x)):
                picture = picture.resize((width, height), Image.Resampling.NEAREST)
                page.paste(picture, (left + i * (width + gap), y), picture)
            y += height + gap
    return page


def read(path, task):
    """parts: [(whole, {side: phrase}, one prompt)]. grid: [(name, prompts, columns)]"""
    tests = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line[0] == "#":
            continue
        if task == "parts":
            whole, *phrases, one = (p.strip() for p in line.split("|"))
            tests.append((whole, dict(p.split(": ", 1) for p in phrases), one))
        elif line[0] == "[":
            name, columns = line.strip("[]").rsplit(",", 1)
            tests.append((name, [], int(columns)))
        else:
            tests[-1][1].append(line)
    return tests


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=("parts", "grid"))
    p.add_argument("prompt", nargs="*", help="parts: the prompt for all of it. grid: a prompt for each cell, in reading order")
    for side in ("top", "bottom", "left", "right"):
        p.add_argument(f"--{side}", metavar="PHRASE", help="parts: what this side should be")
    p.add_argument("--one", help="parts: a single prompt that says everything, to compare with")
    p.add_argument("--columns", type=int, default=1, help="grid: cells in a row (default 1)")
    p.add_argument("--seam", type=float, default=0.3, help="grid: how much the windows across the borders count (default 0.3)")
    p.add_argument("--tests", type=Path, help="a file of tests instead of a prompt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    phrases = {s: getattr(a, s) for s in ("top", "bottom", "left", "right") if getattr(a, s)}
    if bool(a.tests) == bool(a.prompt):
        p.error("give a prompt or --tests")
    if a.prompt and a.task == "parts" and (len(a.prompt) != 1 or set(phrases) not in ({"top", "bottom"}, {"left", "right"})):
        p.error("parts needs one prompt, with --top and --bottom or --left and --right")
    if a.prompt and a.task == "grid" and (a.columns < 1 or len(a.prompt) % a.columns):
        p.error("grid needs a prompt for every cell")
    tests = read(a.tests, a.task) if a.tests else (
        [(a.prompt[0], phrases, a.one)] if a.task == "parts" else [("your canvas", a.prompt, a.columns)])
    device, seeds = G.resolve_device(a.device), range(a.seed, a.seed + a.seeds)
    backend, encoder = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device), G.TextEncoder(a.text_encoder, device)
    blocks = []
    for first, second, third in tests:
        if a.task == "parts":
            title = f"{first} | " + " | ".join(f"{side}: {phrase}" for side, phrase in second.items())
            blocks.append((title, draw_parts(backend, encoder, first, second, third, seeds)))
        else:
            blocks.append((first, draw_grid(backend, encoder, second, third, seeds, a.seam)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(blocks).save(a.out)
    print("saved", a.out)
    return blocks


if __name__ == "__main__":
    main()
