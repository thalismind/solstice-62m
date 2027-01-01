"""Draw a character again from another side, or in another pose or colour, with a finished sprite as the reference.

    python research/reference-attention/draw.py views "knight in silver armour with a red cape, holding a sword" --out knight.png
    python research/reference-attention/draw.py poses --old "blue knight" --new "blue knight, running" --out running.png
    python research/reference-attention/draw.py poses --source sprite.png --old "blue knight" --new "blue knight, running" --out running.png

The tests in README.md:

    python research/reference-attention/draw.py views --subjects research/reference-attention/subjects.txt --methods all --seed 42 --seeds 2 --out views.png
    python research/reference-attention/draw.py poses --poses research/reference-attention/poses.txt --methods all --out poses.png
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from reference import ALL, Reference, same_colours, same_outline

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G  # noqa: E402

FRONT = "front view, facing the viewer"
VIEWS = ["side view, facing left", "side view, facing right", "back view, facing away", "three-quarter view, facing front-right"]
ENC_DEC = ("enc", "dec")
METHODS = {   # label, options of Reference; "strength" is image to image instead
    "views": {
        "none": ("same seed", None),
        "img2img": ("image to image, 0.85", {"strength": 0.85}),
        "1": ("enc+dec, every step", {"until": 1}),
        "0.8": ("enc+dec, 0.8 and below", {"until": 0.8}),
        "0.7": ("enc+dec, 0.7 and below", {"until": 0.7}),
        "0.6": ("enc+dec, 0.6 and below", {}),
        "0.4": ("enc+dec, 0.4 and below", {"until": 0.4}),
        "all-0.6": ("all blocks, 0.6 and below", {"blocks": ALL}),
        "all-0.7": ("all blocks, 0.7 and below", {"blocks": ALL, "until": 0.7}),
        "dec-pix-0.6": ("dec+pix, 0.6 and below", {"blocks": ("dec", "pix")}),
    },
    "poses": {
        "none": ("no reference", None),
        "core": ("core, weight 1", {"blocks": ("core",), "until": 1}),
        "core-2": ("core, weight 2", {"blocks": ("core",), "until": 1, "weight": 2}),
        "all": ("all blocks, weight 1", {"blocks": ALL, "until": 1}),
        "all-2": ("all blocks, weight 2", {"blocks": ALL, "until": 1, "weight": 2}),
        "enc-dec-2": ("enc+dec, weight 2", {"blocks": ENC_DEC, "until": 1, "weight": 2}),
    },
}
DEFAULT = {"views": ["none", "1", "0.6"], "poses": ["none", "core", "enc-dec-2"]}


def tidy(x):
    """A finished sprite as the model learned them: clear pixels are 0 in colour and -1 in transparency."""
    inside = (x[:, 3:] > 0).to(x)
    return torch.cat([x[:, :3].clamp(-1, 1) * inside, inside * 2 - 1], 1)


@torch.inference_mode()
def sample(backend, prompts, empty, seeds, **more):
    return G.sample(backend, prompts, empty, backend.steps, 4.0, 0, backend.sampler, len(seeds), seeds=seeds, **more)


def draw(backend, encoder, task, references, olds, news, which, seeds, methods):
    """{method: sprites}. Sprite i is drawn from news[i] and seeds[i], with reference number which[i]."""
    prompts, empty = encoder.encode_many(news)
    old, _ = encoder.encode_many(olds)
    out = {}
    for name in methods:
        options = METHODS[task][name][1]
        if options and "strength" in options:
            out[name] = sample(backend, prompts, empty, seeds, init=references[which], **options)
        else:
            model = backend if options is None else Reference(backend, references, old, which, **options)
            out[name] = sample(model, prompts, empty, seeds)
    return out


def sheet(blocks, labels, scale=2):
    """blocks: [(title, [(label, sprites)])]"""
    cell, left, head = 32 * scale + 4, 190, 22
    columns = max(len(x) for _, rows in blocks for _, x in rows)
    page = Image.new("RGB", (left + cell * columns, sum(head + cell * len(rows) for _, rows in blocks) + 18), (24, 28, 48))
    pen, y = ImageDraw.Draw(page), 18
    for i, text in enumerate(labels):
        pen.text((left + i * cell + 2, 4), text, fill=(170, 200, 255))
    for title, rows in blocks:
        pen.text((6, y + 5), title, fill=(255, 214, 110))
        y += head
        for label, x in rows:
            pen.text((6, y + cell // 2 - 6), label, fill="white")
            for i, sprite in enumerate(G.to_images(x)):
                sprite = sprite.resize((32 * scale,) * 2, Image.Resampling.NEAREST)
                page.paste(sprite, (left + i * cell, y + 2), sprite)
            y += cell
    return page


def lines(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and line[0] != "#"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=METHODS)
    p.add_argument("subject", nargs="*", help="views: the subject, without the view")
    p.add_argument("--subjects", type=Path, help="views: a file with one subject per line")
    p.add_argument("--old", help="poses: what the reference shows")
    p.add_argument("--new", help="poses: what to draw")
    p.add_argument("--poses", type=Path, help="poses: a file of old prompt | new prompt")
    p.add_argument("--source", type=Path, help="poses: your own 32x32 sprite as the reference, with a transparent background")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--methods", nargs="+", default=None, help="one or more of these, or all. " + "; ".join(
        f"{task}: {' '.join(m)}" for task, m in METHODS.items()))
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--json", type=Path, help="also save the scores of every sprite")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    methods = a.methods or DEFAULT[a.task]
    methods = list(METHODS[a.task]) if "all" in methods else methods
    if set(methods) - set(METHODS[a.task]):
        p.error(f"--methods for {a.task}: {' '.join(METHODS[a.task])}")
    device, seeds = G.resolve_device(a.device), list(range(a.seed, a.seed + a.seeds))
    if a.task == "views":
        subjects = a.subject + (lines(a.subjects) if a.subjects else [])
        if not subjects:
            p.error("give a subject, or --subjects")
        pairs = [(f"{s}, {FRONT}", [f"{s}, {view}" for view in VIEWS]) for s in subjects]
    else:
        if bool(a.poses) == bool(a.old and a.new):
            p.error("give --old and --new, or --poses")
        pairs = [(a.old, [a.new])] if a.old else [(old.strip(), [new.strip()]) for old, new in
                                                 (line.split("|") for line in lines(a.poses))]
    backend, encoder = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device), G.TextEncoder(a.text_encoder, device)
    # views: a front for each seed. poses: one reference for all seeds
    first, per = seeds if a.task == "views" else seeds[:1], len(pairs[0][1])
    olds = [old for old, _ in pairs for _ in first]
    if a.source:
        with Image.open(a.source) as image:
            if image.size != (32, 32):
                p.error(f"--source must be 32x32 pixels, not {image.width}x{image.height}")
            references = G.init_from_image(image).to(device)
        if not (references[:, 3] < 0).any():
            p.error("--source needs a transparent background")
    else:
        prompts, empty = encoder.encode_many(olds)
        references = tidy(sample(backend, prompts, empty, first * len(pairs)))
    # every pair, seed and view in one batch
    which = [n * len(first) + i % len(first) for n in range(len(pairs)) for i in range(len(seeds)) for _ in range(per)]
    drawn = draw(backend, encoder, a.task, references, olds, [new for _, news in pairs for _ in seeds for new in news], which,
                 [s for _ in pairs for s in seeds for _ in range(per)], methods)
    size = per * len(seeds)
    scores = {m: {name: score(references[which], x).reshape(-1, size).tolist()
                  for name, score in (("colours", same_colours), ("outline", same_outline))} for m, x in drawn.items()}
    blocks = []
    for n, (old, news) in enumerate(pairs):
        rows = [(METHODS[a.task][m][0], x[n * size:][:size]) for m, x in drawn.items()]
        mine = references[n * len(first):][:len(first)]
        if a.task == "views":   # front, then the views, for each seed
            named = [(label, torch.cat([torch.cat([mine[i:i + 1], x[i * per:][:per]]) for i in range(len(seeds))])) for label, x in rows]
            blocks.append((old.removesuffix(f", {FRONT}"), named))
        else:
            blocks.append((f"{old}  ->  {news[0]}"[:170], [("reference", mine), *rows]))
    print(f"{'':32s}colours   outline   (shared with the reference)")
    for m in methods:
        print(f"{METHODS[a.task][m][0]:32s}" + "".join(f"{torch.tensor(v).mean():7.2f}   " for v in scores[m].values()))
    labels = ["front", "left", "right", "back", "3/4"] * len(seeds) if a.task == "views" else []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(blocks, labels).save(a.out)
    if a.json:
        a.json.write_text(json.dumps(scores))
    print("saved", a.out)
    return blocks


if __name__ == "__main__":
    main()
