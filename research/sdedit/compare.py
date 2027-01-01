"""Edit a sprite with SDEdit from several start levels, next to holding part of it and FlowEdit.

    python research/sdedit/compare.py --old "owl, front view" --new "red owl, front view" --hold recolour --out owl.png
    python research/sdedit/compare.py --source sprite.png --old "knight holding a sword" --new "knight holding an axe" --out axe.png

--old says what the source shows. Without --source it is drawn first. SDEdit itself doesn't use --old; FlowEdit does.
Columns are seeds.
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from sdedit import sdedit

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "factorized-diffusion"), str(HERE.parent / "flowedit")]
import generate as G  # noqa: E402
from flowedit import changed, flowedit  # noqa: E402
from guides import GUIDES, Hold, same_shape  # noqa: E402


class Counted:
    """A backend that counts the model's runs."""

    def __init__(self, backend):
        self.backend, self.runs = backend, 0

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def call(self, *a):
        self.runs += 1
        return self.backend.call(*a)


def tidy(x):
    """A finished sprite as the model learned them: clear pixels are 0 in colour and -1 in transparency."""
    inside = (x[:, 3:] > 0).to(x)
    return torch.cat([x[:, :3].clamp(-1, 1) * inside, inside * 2 - 1], 1)


@torch.inference_mode()
def compare(backend, encoder, old, new, source=None, levels=(0.7, 0.8, 0.9), hold=None, seeds=4, seed=0):
    """[(label, sprites, model runs)], the source first. The edits never get the source's own noise."""
    conditions, empty = encoder.encode_many([old, new])
    if source is None:
        source = tidy(G.sample(backend, tuple(v[:1] for v in conditions), empty, backend.steps, 4.0, seed, backend.sampler))
    old, new = (tuple(v[i:i + 1].expand(seeds, *v.shape[1:]) for v in conditions) for i in (0, 1))
    empty, source = tuple(v.expand(seeds, *v.shape[1:]) for v in empty), source.expand(seeds, -1, -1, -1)
    noise, rows = [seed + 1000 + i for i in range(seeds)], [("source", source, 0)]

    def add(label, run):
        counted = Counted(backend)
        rows.append((label, run(counted), counted.runs))

    def draw(b, guide=None):
        return G.sample(b, new, empty, b.steps, 4.0, 0, b.sampler, seeds, palette=guide, seeds=noise)
    for level in levels:
        add(f"SDEdit from {level:g}", lambda b: sdedit(b, source, new, empty, noise, level))
    add("new prompt alone", draw)
    if hold:
        add("hold the source", lambda b: draw(b, Hold(GUIDES[hold], source)))
    add("FlowEdit from 0.8", lambda b: flowedit(b, source, old, new, empty, noise))
    return rows


def sheet(rows, scale=4):
    cell, left = 32 * scale + 8, 150
    page = Image.new("RGB", (left + cell * len(rows[0][1]), cell * len(rows)), (24, 28, 48))
    for j, (label, x, _) in enumerate(rows):
        ImageDraw.Draw(page).text((6, j * cell + cell // 2 - 6), label, fill="white")
        for i, sprite in enumerate(G.to_images(x)):
            sprite = sprite.resize((32 * scale,) * 2, Image.Resampling.NEAREST)
            page.paste(sprite, (left + i * cell, j * cell + 4), sprite)
    return page


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old", required=True, help="what the source sprite shows")
    p.add_argument("--new", required=True, help="what the result should be: the whole sprite, not only the change")
    p.add_argument("--source", type=Path, help="a finished 32x32 sprite with a transparent background")
    p.add_argument("--levels", type=float, nargs="+", default=[0.7, 0.8, 0.9], help="SDEdit start levels")
    p.add_argument("--hold", choices=GUIDES, help="also hold part of the source, as in research/factorized-diffusion")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    if not all(0 < level <= 1 for level in a.levels):
        p.error("--levels must be above 0 and at most 1")
    device, source = G.resolve_device(a.device), None
    if a.source:
        with Image.open(a.source) as image:
            if image.size != (32, 32):
                p.error(f"--source must be 32x32 pixels, not {image.width}x{image.height}")
            source = G.init_from_image(image).to(device)
        if not (source[:, 3] < 0).any():
            p.error("--source needs a transparent background")
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device)
    rows = compare(backend, G.TextEncoder(a.text_encoder, device), a.old, a.new, source, a.levels, a.hold, a.seeds, a.seed)
    source = rows[0][1]
    print(f"{'':20s}model runs   outline overlap   shading match   pixels changed   (means of {a.seeds})")
    for label, x, runs in rows[1:]:
        overlap, shading = same_shape(source, x)
        print(f"{label:20s}{runs:10d}{overlap.mean():18.2f}{shading.mean():16.2f}{changed(source, x).mean():17.0%}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(rows).save(a.out)
    print("saved", a.out)
    return rows


if __name__ == "__main__":
    main()
