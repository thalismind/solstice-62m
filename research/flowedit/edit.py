"""Edit a sprite by changing its prompt: FlowEdit next to RF-Inversion and a new draw.

    python research/flowedit/edit.py --old "knight holding a sword" --new "knight holding an axe" --out axe.png
    python research/flowedit/edit.py --source sprite.png --old "knight holding a sword" --new "knight holding an axe" --out axe.png
    python research/flowedit/edit.py --edits research/flowedit/edits.txt --out test.png      # the test in README.md

--old is always needed: FlowEdit works from the difference between the two prompts. Without --source, the source sprite
is drawn from --old. Columns are seeds.
"""
import argparse
import sys
from pathlib import Path

import torch
from flowedit import changed, flowedit, rf_inversion
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G  # noqa: E402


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
def draw_source(backend, encoder, prompt, seed=0):
    condition, empty = encoder.encode_many([prompt])
    return tidy(G.sample(backend, condition, empty, backend.steps, 4.0, seed, backend.sampler))


@torch.inference_mode()
def compare(backend, encoder, old, new, source, seeds, levels=(0.6, 0.8), source_seed=None):
    """[(label, sprites, model runs)], the source first. The new draw uses the source's own noise when there is one."""
    n = len(seeds)
    conditions, empty = encoder.encode_many([old, new])
    old, new = (tuple(v[i:i + 1].expand(n, *v.shape[1:]) for v in conditions) for i in (0, 1))
    empty, wide = tuple(v.expand(n, *v.shape[1:]) for v in empty), source.expand(n, -1, -1, -1)
    rows = [("source", source, 0)]

    def add(label, run):
        counted = Counted(backend)
        rows.append((label, run(counted), counted.runs))
    for level in levels:
        add(f"FlowEdit from {level:g}", lambda b: flowedit(b, wide, old, new, empty, seeds, n_max=level))
    add("RF-Inversion", lambda b: rf_inversion(b, wide, old, new, empty, seeds))
    if source_seed is not None:
        one = tuple(v[:1] for v in new), tuple(v[:1] for v in empty)
        add("new prompt, same noise", lambda b: G.sample(b, *one, b.steps, 4.0, source_seed, b.sampler))
    return rows


def sheet(blocks, columns, scale=3):
    """blocks: [(title, [(label, sprites)])]"""
    cell, left, head = 32 * scale + 6, 210, 36
    page = Image.new("RGB", (left + max(cell * columns, 500), sum(head + cell * len(rows) for _, rows in blocks)), (24, 28, 48))
    pen, y = ImageDraw.Draw(page), 0
    for title, rows in blocks:
        pen.multiline_text((6, y + 5), title, fill=(255, 214, 110))
        y += head
        for label, x in rows:
            pen.text((6, y + cell // 2 - 6), label, fill="white")
            for i, sprite in enumerate(G.to_images(x)):
                sprite = sprite.resize((32 * scale,) * 2, Image.Resampling.NEAREST)
                page.paste(sprite, (left + i * cell, y + 3), sprite)
            y += cell
    return page


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old", help="what the source sprite shows")
    p.add_argument("--new", help="what it should show: --old with one thing changed")
    p.add_argument("--source", type=Path, help="a finished 32x32 sprite with a transparent background")
    p.add_argument("--edits", type=Path, help="a file of edits instead: old prompt | new prompt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-max", type=float, nargs="+", default=[0.6, 0.8], help="FlowEdit start levels (default 0.6 0.8)")
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--source-seed", type=int, default=0, help="the seed of the drawn source")
    p.add_argument("--checkpoint", nargs="+", default=[G.solstice_hub.DEFAULT_CHECKPOINT])
    p.add_argument("--source-checkpoint", help="the model that draws the sources (default: the first --checkpoint)")
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    if bool(a.edits) == bool(a.old and a.new) or (a.edits and a.source):
        p.error("give either --old and --new (and --source if you like), or --edits")
    if not all(0 < level <= 1 for level in a.n_max):
        p.error("--n-max must be above 0 and at most 1")
    edits = [(a.old, a.new)]
    if a.edits:
        lines = [line for line in a.edits.read_text(encoding="utf-8").splitlines() if line.strip() and line[0] != "#"]
        edits = [tuple(part.strip() for part in line.split("|")) for line in lines]
    device, given = G.resolve_device(a.device), None
    if a.source:
        with Image.open(a.source) as image:
            if image.size != (32, 32):
                p.error(f"--source must be 32x32 pixels, not {image.width}x{image.height}")
            given = G.init_from_image(image).to(device)
        if not (given[:, 3] < 0).any():
            p.error("--source needs a transparent background")
    encoder, seeds = G.TextEncoder(a.text_encoder, device), list(range(a.seed, a.seed + a.seeds))

    def load(name):
        return G.TorchBackend(G.solstice_hub.checkpoint(name), device)
    first = load(a.source_checkpoint or a.checkpoint[0])
    sources = [given if a.source else draw_source(first, encoder, old, a.source_seed) for old, _ in edits]
    blocks = [(f"{old}\n-> {new}", [("source", s)]) for (old, new), s in zip(edits, sources)]
    print(f"{'':44s}model runs   pixels changed   (means of {len(edits)} edits, {a.seeds} seeds)")
    for name in a.checkpoint:
        backend, results = load(name), {}
        for (old, new), source, (_, rows) in zip(edits, sources, blocks):
            same = None if a.source or name != (a.source_checkpoint or a.checkpoint[0]) else a.source_seed
            for label, x, runs in compare(backend, encoder, old, new, source, seeds, a.n_max, same)[1:]:
                rows.append((f"{Path(name).stem}:\n{label}", x))
                results.setdefault(label, []).append((runs, changed(source.expand(len(x), -1, -1, -1), x).mean().item()))
        for label, found in results.items():
            print(f"{Path(name).stem + ': ' + label:44s}{found[0][0]:10d}{sum(c for _, c in found) / len(found):16.0%}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(blocks, a.seeds).save(a.out)
    print("saved", a.out)
    return blocks


if __name__ == "__main__":
    main()
