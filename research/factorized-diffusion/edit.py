"""Recolour or retexture a sprite, next to the methods we compared.

    python research/factorized-diffusion/edit.py recolour --old "owl, front view" --new "red owl, front view" --out owl.png
    python research/factorized-diffusion/edit.py retexture --source sprite.png --new "sword made of ice, side view" --out ice.png

With --old the source sprites are drawn first, and every method gets a row. With --source (a 32x32 PNG with a
transparent background) only the shipped method runs. Columns are seeds.
"""
import argparse
import sys
from pathlib import Path

import torch
from guides import GUIDES, Hold, Split, Switch, same_shape
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G  # noqa: E402


@torch.inference_mode()
def compare(backend, encoder, task, new, old=None, source=None, seeds=4, seed=0, steps=None):
    """{label: sprites}, the source first. An edit starts from noise that has nothing to do with the source, as it would
    with a sprite you bring; the other methods need the source's own noise."""
    steps = steps or backend.steps
    conditions, empty = encoder.encode_many([new, old or ""])
    new, old = (tuple(v[i:i + 1].expand(seeds, *v.shape[1:]) for v in conditions) for i in (0, 1))
    own = list(range(seed, seed + seeds))

    def draw(model, prompt, noise=own, guide=None):
        return G.sample(model, prompt, empty, steps, 4.0, 0, backend.sampler, seeds, palette=guide, seeds=noise)

    if source is None:
        source = tidy(draw(backend, old))
        rows = {"source": source, "new prompt, same seed": draw(backend, new),
                "switch prompts": draw(Switch(backend, old, new), new),
                "two prompts": draw(Split(backend, old, new, task), new)}
    else:
        source = source.expand(seeds, -1, -1, -1)
        rows = {"source": source}
    rows["hold the source"] = draw(backend, new, [s + 1000 for s in own], Hold(GUIDES[task], source))
    return rows


def tidy(x):
    """A finished sprite as the model learned them: clear pixels are 0 in colour and -1 in transparency."""
    inside = (x[:, 3:] > 0).to(x)
    return torch.cat([x[:, :3].clamp(-1, 1) * inside, inside * 2 - 1], 1)


def sheet(rows, scale=4):
    cell, left = 32 * scale + 8, 150
    page = Image.new("RGB", (left + cell * len(next(iter(rows.values()))), cell * len(rows)), (24, 28, 48))
    for j, (label, x) in enumerate(rows.items()):
        ImageDraw.Draw(page).text((6, j * cell + cell // 2 - 6), label, fill="white")
        for i, sprite in enumerate(G.to_images(x)):
            sprite = sprite.resize((32 * scale,) * 2, Image.Resampling.NEAREST)
            page.paste(sprite, (left + i * cell, j * cell + 4), sprite)
    return page


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=GUIDES)
    p.add_argument("--new", required=True, help="what the result should be; name the subject")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--old", help="the prompt to draw the source sprites from")
    which.add_argument("--source", type=Path, help="a finished 32x32 sprite")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    device, source = G.resolve_device(a.device), None
    if a.source:
        with Image.open(a.source) as image:
            if image.size != (32, 32):
                p.error(f"--source must be 32x32 pixels, not {image.width}x{image.height}")
            source = G.init_from_image(image).to(device)
        if not (source[:, 3] < 0).any():
            p.error("--source needs a transparent background")
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device)
    rows = compare(backend, G.TextEncoder(a.text_encoder, device), a.task, a.new, a.old, source, a.seeds, a.seed)
    source = rows["source"]
    print(f"{'':24s}outline overlap   shading match   (means of {a.seeds})")
    for label, x in list(rows.items())[1:]:
        overlap, shading = same_shape(source, x)
        print(f"{label:24s}{overlap.mean():15.2f}{shading.mean():16.2f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(rows).save(a.out)
    print("saved", a.out)
    return rows


if __name__ == "__main__":
    main()
