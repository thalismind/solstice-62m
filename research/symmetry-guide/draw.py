"""Draw front views with and without the symmetry guide.

    python research/symmetry-guide/draw.py "stone castle gate, front view" --out gate.png
    python research/symmetry-guide/draw.py --prompts research/symmetry-guide/prompts.txt --seeds 8 --out test.png      # the test in README.md

You get a sheet with a row for each method and a column for each seed, and the mean symmetry of the outlines.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from symmetry import BothWays, Mirror, swap_sides, symmetry

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G  # noqa: E402

METHODS = {"none": "no guide", "half": "strength 0.5", "full": "strength 1", "all": "strength 1, to the end",
           "centre": "strength 1, sprite's own middle", "both": "model run both ways"}
GUIDES = {"half": {"strength": 0.5}, "full": {}, "all": {"t_end": 0.0}, "centre": {"centre": "sprite"}}


@torch.inference_mode()
def draw(backend, encoder, prompt, seeds, methods):
    """{method: sprites}, all from the same noise."""
    conditions, empty = encoder.encode_many([prompt, swap_sides(prompt)])
    condition, swapped = (tuple(v[i:i + 1] for v in conditions) for i in (0, 1))
    out = {}
    for name in methods:
        model = BothWays(backend, condition, swapped) if name == "both" else backend
        guide = Mirror(**GUIDES[name]) if name in GUIDES else None
        out[name] = G.sample(model, condition, empty, backend.steps, 4.0, 0, backend.sampler, len(seeds), palette=guide,
                             seeds=list(seeds))
    return out


def sheet(blocks, columns, scale=3):
    """blocks: [(title, {method: sprites})]"""
    cell, left, head = 32 * scale + 6, 200, 22
    page = Image.new("RGB", (left + cell * columns, sum(head + cell * len(rows) for _, rows in blocks)), (24, 28, 48))
    pen, y = ImageDraw.Draw(page), 0
    for title, rows in blocks:
        pen.text((6, y + 5), title, fill=(255, 214, 110))
        y += head
        for name, x in rows.items():
            pen.text((6, y + cell // 2 - 6), METHODS[name], fill="white")
            for i, sprite in enumerate(G.to_images(x[:columns])):
                sprite = sprite.resize((32 * scale,) * 2, Image.Resampling.NEAREST)
                page.paste(sprite, (left + i * cell, y + 3), sprite)
            y += cell
    return page


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt", nargs="*")
    p.add_argument("--prompts", type=Path, help="a file with one prompt per line")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--json", type=Path, help="also save the symmetry of every sprite")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    prompts = list(a.prompt)
    if a.prompts:
        prompts += [line for line in a.prompts.read_text(encoding="utf-8").splitlines() if line.strip() and line[0] != "#"]
    if not prompts:
        p.error("give a prompt, or --prompts")
    device = G.resolve_device(a.device)
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device)
    encoder, seeds = G.TextEncoder(a.text_encoder, device), range(a.seed, a.seed + a.seeds)
    blocks = [(prompt, draw(backend, encoder, prompt, seeds, a.methods)) for prompt in prompts]
    scores = {m: [symmetry(rows[m]).tolist() for _, rows in blocks] for m in a.methods}
    print(f"{'':34s}symmetry   (mean overlap of the outline with its mirror image)")
    for m, found in scores.items():
        print(f"{METHODS[m]:34s}{torch.tensor(found).mean():8.3f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(blocks, a.seeds).save(a.out)
    if a.json:
        a.json.write_text(json.dumps({"prompts": prompts, "symmetry": scores}))
    print("saved", a.out)
    return blocks


if __name__ == "__main__":
    main()
