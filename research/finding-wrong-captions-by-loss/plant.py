"""Give sprites wrong captions on purpose, and count how many the loss finds.

    python research/finding-wrong-captions-by-loss/plant.py --out runs/planted                       # the base model alone
    python research/finding-wrong-captions-by-loss/plant.py --out runs/planted-watercolour --lora-repo \
        ThalisAI/solstice-watercolour-lora --lora-file watercolour.safetensors --trigger watercolour

The Regular model draws the sprites of captions.txt first, so each one starts with the caption it was drawn from. With a
LoRA, the LoRA draws them, and they are scored with and without it. Then each caption is made wrong in one way:

    far     the caption of an unrelated sprite
    near    the caption of another sprite seen from the same side
    view    another view
    side    facing left for facing right, and the other way round
    colour  one colour word changed
"""
import argparse
import json
import re
from pathlib import Path

import loss as L
import numpy as np
from PIL import Image

import generate as G
import solstice_hub

COLOURS = ("red", "green", "blue", "yellow", "brown", "purple", "grey", "white", "black", "orange", "pink", "silver")
VIEWS = ("side view, facing right", "side view, facing left", "front view")
KINDS = ("far", "near", "view", "side", "colour")
SETTINGS = {   # name: (noise levels, draws, divide by the reference)
    "0.1 to 0.9, 4 draws": ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], 4, True),
    "0.6 to 0.9, 2 draws": ([0.6, 0.7, 0.8, 0.9], 2, True),
    "0.6 to 0.9, 2 draws, not divided": ([0.6, 0.7, 0.8, 0.9], 2, False),
    "0.6 to 0.9, 1 draw": ([0.6, 0.7, 0.8, 0.9], 1, True),
    "0.5 to 0.8, 2 draws": ([0.5, 0.6, 0.7, 0.8], 2, True),
    "0.7, 1 draw": ([0.7], 1, True),
}


def wrong(captions, kind, seed=0):
    """A wrong caption of that kind for every caption, None where there is none."""
    rng = np.random.default_rng(seed)
    split = [next((c[:-len(v) - 2], v) for v in VIEWS if c.endswith(v)) for c in captions]
    out = []
    for subject, view in split:
        other = [i for i, (s, v) in enumerate(split) if s != subject and (v == view) == (kind == "near")]
        colour = re.search(rf"\b({'|'.join(COLOURS)})\b", subject)
        if kind in ("far", "near"):
            out.append(captions[rng.choice(other)])
        elif kind == "view":
            out.append(f"{subject}, {'back view' if view == 'front view' else 'front view'}")
        elif kind == "side":
            out.append(None if view == "front view" else f"{subject}, {VIEWS[1 - VIEWS.index(view)]}")
        else:
            new = rng.choice([c for c in COLOURS if colour and c != colour[1]]) if colour else None
            out.append(colour and subject[:colour.start()] + str(new) + subject[colour.end():] + f", {view}")
    return out


def draw(backend, encoder, captions, front, seeds, folder):
    """Draw every caption with every seed and write a folder check.py can read."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for k in range(0, len(captions), 16):
        part = [c for c in captions[k:k + 16] for _ in range(seeds)]
        condition, empty = encoder.encode_many([front + c for c in part])
        x = G.sample(backend, condition, tuple(c.expand(len(part), *c.shape[1:]) for c in empty), backend.steps, 4.0, 0,
                     backend.sampler, len(part), seeds=[100 + i % seeds for i in range(len(part))])
        for i, sprite in enumerate(G.to_images(x)):
            name = f"{k * seeds + i:03d}.png"
            sprite.save(folder / name)
            lines.append(json.dumps(dict(file=name, caption=part[i])) + "\n")
    (folder / "captions.jsonl").write_text("".join(lines))


def compare_settings(model, x0, files, captions, front, encoder, reference):
    """{setting: {kind: auc}}: fewer and other noise levels and draws, and the loss without dividing."""
    every = [round(t / 10, 1) for t in range(1, 10)]

    def score(texts):
        return L.losses(model, x0, files, L.encode(encoder, [front + (t or "") for t in texts]), every, 4)
    base, right = L.losses(model, x0, files, reference, every, 4), score(captions)
    made = {kind: wrong(captions, kind) for kind in KINDS}
    bad = {kind: score(texts) for kind, texts in made.items()}
    table = {}
    for name, (levels, draws, divide) in SETTINGS.items():
        part = np.ix_(range(len(files)), [every.index(t) for t in levels], range(draws))
        under = base[part] if divide else np.ones_like(base[part])
        table[name] = {}
        for kind, texts in made.items():
            fits = np.where([t is not None for t in texts], L.fit(bad[kind][part], under), np.nan)
            table[name][kind] = L.auc(fits, L.fit(right[part], under))
        print(f"{name:32}{len(levels) * draws * (2 if divide else 1):4} runs  "
              + "  ".join(f"{k} {v:.2f}" for k, v in table[name].items()), flush=True)
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--captions", type=Path, default=L.HERE / "captions.txt")
    p.add_argument("--seeds", type=int, default=2, help="sprites per caption (default 2)")
    p.add_argument("--settings", action="store_true", help="also compare noise levels and draws")
    p.add_argument("--lora-repo")
    p.add_argument("--lora-file")
    p.add_argument("--trigger", default="")
    p.add_argument("--checkpoint", default="pytorch/d62-1224/teacher.safetensors")
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    device, front = G.resolve_device(a.device), a.trigger + ", " if a.trigger else ""
    encoder, checkpoint = G.TextEncoder(a.text_encoder, device), solstice_hub.checkpoint(a.checkpoint)
    models = {"base": G.TorchBackend(checkpoint, device)}
    if a.lora_repo:
        from huggingface_hub import hf_hub_download
        models["LoRA"] = G.TorchBackend(checkpoint, device, hf_hub_download(a.lora_repo, a.lora_file))
    folder = a.out / "sprites"
    if not (folder / "captions.jsonl").exists():
        draw(list(models.values())[-1], encoder, a.captions.read_text().splitlines(), front, a.seeds, folder)
    x0, captions, files = L.read_set(folder)
    reference = tuple(c.expand(len(files), *c.shape[1:]) for c in L.encode(encoder, [a.trigger]))
    own = L.encode(encoder, [front + c for c in captions])
    table, by = {}, {}
    for name, model in models.items():
        base = L.losses(model, x0, files, reference)
        right = L.fit(L.losses(model, x0, files, own), base)
        for kind in KINDS:
            texts = wrong(captions, kind)
            bad = L.fit(L.losses(model, x0, files, L.encode(encoder, [front + (t or "") for t in texts])), base)
            bad = np.where([t is not None for t in texts], bad, np.nan)
            table[f"{name}, {kind}"] = dict(auc=L.auc(bad, right), interval=L.interval(bad, right),
                                            worst_5=L.found_in_worst(bad, right, 0.05), worst_10=L.found_in_worst(bad, right))
            r = table[f"{name}, {kind}"]
            print(f"{name + ', ' + kind:14}{r['auc']:.2f} ({r['interval'][0]:.2f} to {r['interval'][1]:.2f})  in the worst 5%: "
                  f"{r['worst_5']:.0%}, 10%: {r['worst_10']:.0%}", flush=True)
        if a.settings:
            print(f"{name}, by setting")
            by[name] = compare_settings(model, x0, files, captions, front, encoder, reference)
    (a.out / "planted.json").write_text(json.dumps(table, indent=1))
    if by:
        (a.out / "settings.json").write_text(json.dumps(by, indent=1))
    page = Image.new("RGB", (16 * 68, (len(files) + 15) // 16 * 68), (68, 74, 96))
    for i, f in enumerate(files):
        s = Image.open(folder / f).convert("RGBA").resize((64, 64), Image.Resampling.NEAREST)
        page.paste(s, (i % 16 * 68 + 2, i // 16 * 68 + 2), s)
    page.save(a.out / "sprites.png", optimize=True)
    return table


if __name__ == "__main__":
    main()
