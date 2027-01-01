"""Edit a sprite with a new prompt: SDEdit, RF-Inversion and RF-Edit next to each other.

    python research/rf-edit/compare.py --source research/rf-edit/sources/knight.png --out axe.png \\
        --old "knight in blue steel plate armour with a visored helmet, holding a sword" \\
        --new "knight in blue steel plate armour with a visored helmet, holding an axe"
    python research/rf-edit/compare.py --test edits --checkpoint pytorch/d62-1224/teacher.safetensors --out edits.png

The first form edits one sprite: four seeds for each method. Without --source it draws the sprite from --old first.
--test redraws one of the tests on the results page, from tests.json and sources/.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from rf_edit import STACKS, edit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import generate as G  # noqa: E402


def sdedit(strength=0.7, **more):
    return dict(strength=strength, **more)


def inversion(eta_steps=3, eta=0.9, **more):
    return dict(eta=eta, eta_steps=eta_steps, **more)


def sharing(share_steps=5, **more):
    """RF-Edit's shared attention values. Alone unless eta_steps is given."""
    return dict({"eta": 0.9, "eta_steps": 0}, share_steps=share_steps, **more)


def methods(test, steps, turbo):
    """{column: settings} for a test. Regular has 30 steps; Turbo models have 20 or fewer."""
    if test == "hard":
        return {"SDEdit 0.8": sdedit(0.8), "RF-Inversion, no negative": inversion(negative=False),
                "RF-Inversion": inversion(), "RF-Inversion, 2 steps": inversion(2),
                "RF-Inversion, eta 0.7": inversion(eta=0.7), "RF-Inversion, guidance 6": inversion(guidance=6.0),
                "both, 2 steps": sharing(eta_steps=2)}
    if test == "gradients":
        return {"new prompt alone": sdedit(1.0), "SDEdit 0.5": sdedit(0.5), "SDEdit 0.7": sdedit(),
                "RF-Inversion": inversion(), "RF-Edit": sharing()}
    if test == "weak":
        return {"SDEdit 0.7": sdedit(), "eta 0": inversion(0), "eta 0.3": inversion(1, 0.3),
                "eta 0.5": inversion(1, 0.5), "eta 0.7": inversion(1, 0.7),
                "eta 0.5, gamma 0.3": inversion(1, 0.5, gamma=0.3)}
    if turbo:
        few, third, half = max(1, steps // 10), max(1, steps // 3), steps // 2
        out = {"SDEdit 0.7": sdedit(), f"RF-Inversion {few}/{steps}": inversion(few),
               f"RF-Inversion {third}/{steps}": inversion(third), f"RF-Edit {half}/{steps}": sharing(half)}
        return dict(out, **{f"RF-Edit {steps}/{steps}": sharing(steps)} if test == "edits" else {})
    out = {"SDEdit 0.7": sdedit(), "RF-Inversion": inversion(), "RF-Edit": sharing()}
    if test == "variants":
        return {"RF-Inversion, 6 steps": inversion(6), "RF-Edit, 8 steps": sharing(8),
                "RF-Edit, decoder": sharing(share_in="decoder"), "both": sharing(eta_steps=3)}
    return dict(out, both=sharing(eta_steps=3)) if test is None else out


def run(backend, encoder, edits, columns, seeds):
    """edits: [(label, sprite, old prompt, new prompt, negative prompt)]. {column: sprites}, every seed of the first
    edit, then the next. All edits go through the model together."""
    n, device = len(seeds), backend.device
    texts = [e[3] for e in edits] + [e[2] for e in edits] + [e[4] for e in edits if e[4]]
    rows, empty = encoder.encode_many(texts)

    def prompts(index):
        """A prompt for each edit, repeated for its seeds. None is the empty prompt."""
        parts = [empty if i is None else tuple(v[i:i + 1] for v in rows) for i in index]
        return tuple(torch.cat([p[k] for p in parts]).repeat_interleave(n, 0) for k in range(3))
    count = len(edits)
    new, old = prompts(range(count)), prompts(range(count, 2 * count))
    place = iter(range(2 * count, len(texts)))
    negative, none = prompts([next(place) if e[4] else None for e in edits]), prompts([None] * count)
    sprites = torch.cat([e[1] for e in edits]).to(device).repeat_interleave(n, 0)
    noise = torch.cat([torch.randn((1, 4, 32, 32), generator=torch.Generator(device).manual_seed(s), device=device)
                       for s in seeds]).repeat(count, 1, 1, 1)
    out = {}
    for name, settings in columns.items():
        settings = dict(settings)
        away = negative if settings.pop("negative", True) else none
        if "strength" in settings:
            guidance = settings.get("guidance", 4.0)
            out[name] = G.sample(backend, new, away, backend.steps, guidance, 0, backend.sampler, n * count,
                                 init=sprites, strength=settings["strength"], seeds=list(seeds) * count)
        else:
            report = {}
            out[name] = edit(backend, sprites, new, old, away, noise, report=report, **settings)
            print(f"{name}: {report['model runs']} model runs")
    return out


def sheet(edits, results, scale=3):
    """A row for each edit: the source, then a group of seeds for each method."""
    n = len(next(iter(results.values()))) // len(edits)
    cell, gap, left, top = 32 * scale + 4, 14, 130, 26
    font = ImageFont.load_default(14)
    width = left + cell + len(results) * (n * cell + gap)
    page = Image.new("RGB", (width, top + cell * len(edits)), (24, 28, 48))
    pen = ImageDraw.Draw(page)

    def paste(image, x, y):
        image = image.resize((32 * scale,) * 2, Image.Resampling.NEAREST)
        page.paste(image, (x, y), image)
    pen.text((left, 5), "source", fill="white", font=font)
    for j, (label, sprite, *_) in enumerate(edits):
        pen.text((6, top + j * cell + cell // 2 - 9), label, fill="white", font=font)
        paste(G.to_images(sprite)[0], left, top + j * cell)
    for k, (name, x) in enumerate(results.items()):
        at = left + cell + gap + k * (n * cell + gap)
        pen.text((at, 5), name, fill="white", font=font)
        for i, image in enumerate(G.to_images(x)):
            paste(image, at + i % n * cell, top + i // n * cell)
    return page


def read(path):
    with Image.open(path) as image:
        if image.size != (32, 32):
            raise SystemExit(f"{path} must be 32x32 pixels, not {image.width}x{image.height}")
        sprite = G.init_from_image(image)
    if not (sprite[:, 3] < 0).any():
        raise SystemExit(f"{path} needs a transparent background")
    return sprite


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old", help="the prompt that describes the sprite as it is")
    p.add_argument("--new", help="the whole sprite as it should become, not only the change")
    p.add_argument("--negative", default="", help="a negative prompt (Regular only)")
    p.add_argument("--source", type=Path, help="a 32x32 sprite with a transparent background")
    p.add_argument("--test", choices=("edits", "variants", "hard", "gradients", "weak"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--eta", type=float, default=0.9)
    p.add_argument("--eta-steps", type=int, help="draws only RF-Inversion, with this many pulled steps")
    p.add_argument("--share-steps", type=int, default=0, help="with --eta-steps: share attention values in this many steps")
    p.add_argument("--share-in", choices=STACKS, default="core")
    p.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT,
                   help="default Turbo 20-step; most of the results page used pytorch/d62-1224/teacher.safetensors")
    p.add_argument("--lora")
    p.add_argument("--lora-strength", type=float, default=1.0)
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    if not a.test and not (a.old and a.new):
        p.error("give --old and --new, or --test")
    device = G.resolve_device(a.device)
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device, a.lora, a.lora_strength)
    encoder, seeds = G.TextEncoder(a.text_encoder, device), range(a.seed, a.seed + a.seeds)
    if a.test:
        listed = json.loads((HERE / "tests.json").read_text())
        edits = [(label, read(HERE / f"sources/{name}.png"), listed["sources"][name][0], new, *(negative or [""]))
                 for label, name, new, *negative in listed.get(a.test, listed["edits"])]
    else:
        if a.source:
            sprite = read(a.source)
        else:
            condition, empty = encoder.encode_many([a.old])
            sprite = G.sample(backend, condition, empty, backend.steps, 4.0, a.seed + 1000, backend.sampler)
            sprite = G.init_from_image(G.to_images(sprite)[0])
        edits = [("", sprite, a.old, a.new, a.negative)]
    columns = methods(a.test, backend.steps, backend.guided)
    if a.eta_steps is not None:
        columns = {"result": dict(eta=a.eta, eta_steps=a.eta_steps, gamma=a.gamma, share_steps=a.share_steps,
                                  share_in=a.share_in)}
    results = run(backend, encoder, edits, columns, seeds)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(edits, results).save(a.out)
    print("saved", a.out)
    return results


if __name__ == "__main__":
    main()
