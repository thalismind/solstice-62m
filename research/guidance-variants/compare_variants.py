"""Draw the same sprites with different forms of guidance, and measure the difference.

    python research/guidance-variants/compare_variants.py --out variants.png
    python research/guidance-variants/compare_variants.py "grey teapot" --methods cfg-4 apg-7 zero-7 --out teapot.png
    python research/guidance-variants/compare_variants.py --methods cfg-4 falling-7-2 rising-2-7 middle-7 \\
        --checkpoint pytorch/d62-1224/student-10-step.safetensors --out turbo.png

Without prompts it draws the 8 of the test (prompts.txt). The first method is the baseline.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from variants import Guided

import generate as G
from palette import oklab

HERE = Path(__file__).resolve().parent
EVERYWHERE = (0, 1)
METHODS = {   # name: (title, settings)
    "cfg-4": ("guidance 4 (default)", dict()),
    "cfg-7": ("guidance 7", dict(weight=7)),
    "apg-7": ("APG 7", dict(kind="apg", weight=7)),
    "apg-7-full": ("APG 7, limit, moment.", dict(kind="apg", weight=7, limit=4, momentum=-0.5)),
    "apg-10": ("APG 10", dict(kind="apg", weight=10)),
    "zero-4": ("CFG-Zero* 4", dict(kind="zero")),
    "zero-7": ("CFG-Zero* 7", dict(kind="zero", weight=7)),
    "plus-0.6": ("CFG++ 0.6", dict(kind="plus", weight=0.6)),
    "pag-3": ("+ PAG 3", dict(pag=3)),
    "pag-3-everywhere": ("3 + PAG 3, 0 to 1", dict(weight=3, pag=3, window=EVERYWHERE)),
    "0-1": ("4, noise 0 to 1", dict(window=EVERYWHERE)),
    "0-0.5": ("4, noise 0 to 0.5", dict(window=(0, 0.5))),
    "0.1-0.75": ("4, noise 0.1 to 0.75", dict(window=(0.1, 0.75))),
    "0.25-0.9": ("4, noise 0.25 to 0.9", dict(window=(0.25, 0.9))),
    "falling": ("7 falling to 1", dict(weight=lambda t: 1 + 6 * t, window=EVERYWHERE)),
    "rising": ("1 rising to 7", dict(weight=lambda t: 7 - 6 * t, window=EVERYWHERE)),
    "middle": ("6 in the middle", dict(weight=lambda t: 1 + 5 * math.sin(math.pi * t) ** 2, window=EVERYWHERE)),
    "falling-7-2": ("7 falling to 2", dict(weight=lambda t: 2 + 5 * t)),
    "rising-2-7": ("2 rising to 7", dict(weight=lambda t: 7 - 5 * t)),
    "middle-7": ("4, 7 in the middle", dict(weight=lambda t: 4 + 3 * max(0, 1 - abs(t - 0.5) / 0.25))),
}


def draw(backend, encoder, prompts, seeds, methods, batch=64):
    """{method: uint8 sprites [prompts, seeds, 32, 32, 4]}, and the model runs for one sprite of each."""
    condition, empty = encoder.encode_many(prompts)
    jobs = [(p, s) for p in range(len(prompts)) for s in seeds]
    out, runs = {}, {}
    for name in methods:
        done = []
        for k in range(0, len(jobs), batch):
            part = jobs[k:k + batch]
            rows = tuple(c[[p for p, _ in part]] for c in condition)
            model = Guided(backend, tuple(c.expand(len(part), *c.shape[1:]) for c in empty), **METHODS[name][1])
            x = G.sample(model, rows, empty, backend.steps, 0, 0, backend.sampler, len(part), seeds=[s for _, s in part])
            done += [np.asarray(i) for i in G.to_images(x)]
        out[name], runs[name] = np.stack(done).reshape(len(prompts), len(seeds), 32, 32, 4), model.runs
    return out, runs


def colours(sprite):
    return len(np.unique(sprite[sprite[..., 3] > 0][:, :3] >> 4, axis=0))


def chroma(sprite):
    """Mean OKLab chroma of the opaque pixels: how strong the colours are."""
    rgb = torch.from_numpy(sprite[sprite[..., 3] > 0][:, :3].astype(np.float32) / 255)
    return float(oklab(rgb)[:, 1:].norm(dim=-1).mean()) if len(rgb) else 0.0


def variety(sprites):
    """Mean of 1 - IoU over the outlines of every pair of seeds of one prompt."""
    a = sprites[..., 3].reshape(len(sprites), -1) > 0
    return float(np.mean([1 - (a[i] & a[j]).sum() / max((a[i] | a[j]).sum(), 1)
                          for i in range(len(a)) for j in range(i)]))


def moved(sprites, base):
    """Share of the canvas that differs clearly from the same seed without the change: opaque in one only, or a colour
    more than 48 away (RGB, 0 to 255)."""
    a, b = sprites.astype(np.float32), base.astype(np.float32)
    on, was = a[..., 3] > 0, b[..., 3] > 0
    far = np.linalg.norm(a[..., :3] - b[..., :3], axis=-1) > 48
    return float(((on != was) | (on & was & far)).mean())


def interval(values, draws=10_000, seed=0):
    """Mean and 95% bootstrap interval over prompts."""
    values = np.asarray(values, float)
    means = values[np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))].mean(1)
    return values.mean(), *np.quantile(means, [0.025, 0.975])


def measure(out):
    """{method: {measure: [mean, low, high]}}. d_...: the difference from the first method, prompt by prompt."""
    base, table = next(iter(out.values())), {}
    for name, sprites in out.items():
        row = {"moved": interval([moved(s, b) for s, b in zip(sprites, base)])}
        for f in (colours, chroma):
            row[f.__name__] = interval([np.mean([f(s) for s in p]) for p in sprites])
            row["d_" + f.__name__] = interval([np.mean([f(s) for s in p]) - np.mean([f(s) for s in b])
                                               for p, b in zip(sprites, base)])
        if sprites.shape[1] > 1:
            row["variety"] = interval([variety(p) for p in sprites])
            row["d_variety"] = interval([variety(p) - variety(b) for p, b in zip(sprites, base)])
        table[name] = row
    return table


def show(table):
    print(f"{'method':18}pixels moved  colours (change, 95%)          chroma (change, 95%)              variety (change, 95%)")
    for name, r in table.items():
        cells = [f"{r[k][0]:{w}} ({r['d_' + k][0]:+{w}}, {r['d_' + k][1]:+{w}} to {r['d_' + k][2]:+{w}})"
                 for k, w in (("colours", ".1f"), ("chroma", ".4f"), ("variety", ".3f")) if k in r]
        print(f"{name:18}{r['moved'][0]:8.1%}      " + "  ".join(f"{c:30}" for c in cells))


def sheet(out, prompts, titles, scale=3):
    """A block for each prompt, in it a row for each method and a column for each seed."""
    seeds = next(iter(out.values())).shape[1]
    cell, left, head = 32 * scale + 4, 150, 22
    page = Image.new("RGB", (left + cell * seeds, (head + cell * len(out)) * len(prompts)), (68, 74, 96))
    pen = ImageDraw.Draw(page)
    for i, prompt in enumerate(prompts):
        top = i * (head + cell * len(out))
        pen.text((6, top + 5), prompt, fill=(255, 220, 120))
        for m, (name, sprites) in enumerate(out.items()):
            y = top + head + m * cell
            pen.text((6, y + cell // 2 - 6), titles[name], fill="white")
            for j, s in enumerate(sprites[i]):
                s = Image.fromarray(s).resize((32 * scale,) * 2, Image.Resampling.NEAREST)
                page.paste(s, (left + j * cell, y), s)
    return page


def seed_list(text):
    low, _, high = text.partition("-")
    return list(range(int(low), int(high or low) + 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompts", nargs="*")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS)[:17], help="the first is the baseline")
    p.add_argument("--seeds", type=seed_list, default=seed_list("0-7"), help="such as 0-7 (default)")
    p.add_argument("--checkpoint", default="pytorch/d62-1224/teacher.safetensors",
                   help="default Regular; with a Guidance or Turbo model only the weights can change")
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--out", type=Path, required=True, help="the sheet; the numbers go beside it as .json")
    a = p.parse_args(argv)
    prompts = a.prompts or (HERE / "prompts.txt").read_text().splitlines()
    device = G.resolve_device(a.device)
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device, cuda_graph=device.type == "cuda")
    out, runs = draw(backend, G.TextEncoder(a.text_encoder, device), prompts, a.seeds, a.methods)
    table = measure(out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(out, prompts, {k: v[0] for k, v in METHODS.items()}).save(a.out, optimize=True)
    a.out.with_suffix(".json").write_text(json.dumps({"runs": runs, "measures": table}, indent=1))
    show(table)
    print("model runs per sprite:", runs)
    return out


if __name__ == "__main__":
    main()
