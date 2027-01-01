"""Change one thing in a sprite and keep every other pixel: DiffEdit finds the pixels, RePaint redraws them.

    python research/diffedit/draw.py --old "knight holding a sword" --new "knight holding a battle axe" --out axe.png
    python research/diffedit/draw.py --old "wizard in a blue robe" --new "wizard in a red robe" --recolour blue --out red.png
    python research/diffedit/draw.py --source sprite.png --old "knight holding a sword" --new "knight holding a battle axe" --out axe.png

--old describes the sprite. Without --source it is drawn from --old. The tests in README.md:

    python research/diffedit/draw.py --swaps research/diffedit/swaps.txt --out swaps.png
    python research/diffedit/draw.py --items research/diffedit/items.txt --out items.png
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G  # noqa: E402
from diffedit import GREYS, HUES, Noise, colour_mask, difference, redraw, tidy, to_mask  # noqa: E402


class Prompts:
    """Encoded prompts, as batches with a row for each (prompt, seed)."""

    def __init__(self, encoder, texts, seeds):
        self.texts, self.count = list(dict.fromkeys(texts)), len(seeds)
        self.rows, self.empty = encoder.encode_many(self.texts)

    def __call__(self, texts):
        where = torch.tensor([self.texts.index(t) for t in texts], device=self.rows[0].device)
        return tuple(r[where].repeat_interleave(self.count, 0) for r in self.rows)

    def nothing(self, texts):
        return tuple(r.expand(len(texts) * self.count, *r.shape[1:]) for r in self.empty)


@torch.inference_mode()
def sources(backend, prompts, olds, seeds):
    """Each old prompt's sprite for each seed, drawn once."""
    texts = list(dict.fromkeys(olds))
    start = Noise(list(seeds) * len(texts), backend.device)()
    grid = torch.linspace(1, 0, backend.steps + 1).tolist()
    x = tidy(G._integrate(backend, start, grid, backend.sampler, prompts(texts), prompts.nothing(texts), 4.0))
    return torch.cat([x[texts.index(t) * len(seeds):][:len(seeds)] for t in olds])


def swaps(backend, encoder, tests, seeds, source=None):
    """tests: [(name, kind, old, new)], kind "swap", "add" or, for a recolour, the old colour.
    {column: pictures}, test by test, and the seeds of each together."""
    olds, news = [t[2] for t in tests], [t[3] for t in tests]
    prompts, every = Prompts(encoder, olds + news, seeds), list(seeds) * len(tests)
    empty = prompts.nothing(tests)
    sprite = sources(backend, prompts, olds, seeds) if source is None else source.expand(len(every), -1, -1, -1)
    found = difference(backend, sprite, prompts(olds), prompts(news), empty, every)
    out = {"source": sprite}
    colour = [None if t[1] in ("swap", "add") else t[1] for t in tests for _ in seeds]
    plain, recolour = [i for i, c in enumerate(colour) if not c], [i for i, c in enumerate(colour) if c]
    for room in (0, 3):
        mask = to_mask(found, sprite, room=room)
        result = torch.full_like(sprite, float("nan"))
        for group, settings in ((plain, {}), (recolour if room else [], {"strength": 0.85, "keep_outline": True})):
            if group:
                if group is recolour:
                    for i in group:
                        mask[i:i + 1] = colour_mask(to_mask(found[i:i + 1], sprite[i:i + 1], room=0), sprite[i:i + 1], colour[i])
                result[group] = redraw(backend, sprite[group], mask[group], *(tuple(r[group] for r in p) for p in (prompts(news), empty)),
                                       [every[i] for i in group], **settings)
        shown = plain if room == 0 else range(len(every))
        out[f"mask, room {room}"] = [mask[i] if i in shown else None for i in range(len(every))]
        out[f"result, room {room}"] = [result[i] if i in shown else None for i in range(len(every))]
    return out


def items(backend, encoder, tests, seeds):
    """tests: [(name, prompt, item in another colour, item left out)]. The masks that the two questions give."""
    olds = [t[1] for t in tests]
    prompts, every = Prompts(encoder, [p for t in tests for p in t[1:]], seeds), list(seeds) * len(tests)
    sprite = sources(backend, prompts, olds, seeds)
    out = {"source": sprite}
    for label, which in (("another colour", 2), ("left out", 3)):
        found = difference(backend, sprite, prompts(olds), prompts([t[which] for t in tests]), prompts.nothing(tests), every)
        out[label] = list(to_mask(found, sprite, room=0))
    return out


def sheet(names, columns, seeds, scale=3):
    """A row for each test, and its columns once for every seed. Masks are drawn over the darkened source."""
    cell, left, head = 32 * scale + 6, 230, 34
    page = Image.new("RGB", (left + cell * len(columns) * len(seeds), head + cell * len(names)), (24, 28, 48))
    pen = ImageDraw.Draw(page)
    source = columns["source"]
    for c, (label, pictures) in enumerate(columns.items()):
        for k, seed in enumerate(seeds):
            x = left + (k * len(columns) + c) * cell
            pen.text((x, 4), f"{label}\nseed {seed}", fill=(170, 200, 255))
            for n in range(len(names)):
                i = n * len(seeds) + k
                picture = pictures[i]
                if picture is None:
                    continue
                if len(picture) == 1:   # a mask
                    base = G.to_image(source[i:i + 1])
                    under = Image.alpha_composite(Image.new("RGBA", (32, 32), (24, 28, 48, 255)), base).convert("RGB")
                    under = Image.blend(under, Image.new("RGB", (32, 32), (24, 28, 48)), 0.6)
                    under.paste((255, 120, 60), mask=Image.fromarray((picture[0] * 200).byte().cpu().numpy()))
                    picture = under.convert("RGBA")
                else:
                    picture = G.to_image(picture[None])
                picture = picture.resize((32 * scale,) * 2, Image.Resampling.NEAREST)
                page.paste(picture, (x, head + n * cell), picture)
    for n, name in enumerate(names):
        pen.text((6, head + n * cell + 12 * scale), name, fill="white")
    return page


def read(path):
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [tuple(p.strip() for p in line.split("|")) for line in lines if line and line[0] != "#"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old", help="the prompt that describes the sprite")
    p.add_argument("--new", help="the same prompt with the change")
    p.add_argument("--recolour", choices=(*HUES, *GREYS), help="only change pixels of this colour")
    p.add_argument("--source", type=Path, help="a 32x32 PNG with a transparent background to edit")
    p.add_argument("--swaps", type=Path, help="a file of edits")
    p.add_argument("--items", type=Path, help="a file of items to find, asked in two ways")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    if sum(map(bool, (a.swaps, a.items, a.old and a.new))) != 1:
        p.error("give --old and --new, --swaps or --items")
    source = None
    if a.source:
        if not a.old:
            p.error("--source needs --old and --new")
        picture = Image.open(a.source).convert("RGBA")
        if picture.size != (32, 32):
            p.error("--source must be 32x32")
        source = torch.frombuffer(bytearray(picture.tobytes()), dtype=torch.uint8).reshape(1, 32, 32, 4).permute(0, 3, 1, 2)
        source = tidy(source / 127.5 - 1)
    device, seeds = G.resolve_device(a.device), range(a.seed, a.seed + a.seeds)
    backend, encoder = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device), G.TextEncoder(a.text_encoder, device)
    if a.items:
        tests = read(a.items)
        columns = items(backend, encoder, tests, seeds)
    else:
        tests = read(a.swaps) if a.swaps else [("your edit", a.recolour or "swap", a.old, a.new)]
        columns = swaps(backend, encoder, tests, seeds, None if source is None else source.to(device))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet([t[0] for t in tests], columns, seeds).save(a.out)
    print("saved", a.out)
    return columns


if __name__ == "__main__":
    main()
