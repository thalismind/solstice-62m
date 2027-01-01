"""Draw the same sprites with several LoRAs, each with its trigger and, if you like, without.

    python research/functional-atlas/draw.py --loras film silhouette city woodblock-print --out pairs.png
"""
import argparse
from pathlib import Path

import atlas
from PIL import Image, ImageDraw

import generate as G
import solstice_hub

PROMPTS = ("red apple", "steel longsword", "small red car", "orange cat sitting, side view, facing left", "brown owl, front view",
           "woman in a green dress, full body, standing, front view, facing the viewer",
           "wizard with a long white beard and a blue robe, holding a staff, standing, front view",
           "chef in a white hat and apron, standing, front view, facing the viewer")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--loras", nargs="+", required=True, help="ids from loras.json")
    p.add_argument("--prompts", nargs="+", default=PROMPTS)
    p.add_argument("--seed", type=int, default=42, help="the seed of every sprite (default 42)")
    p.add_argument("--untriggered", action="store_true", help="also draw each LoRA without its trigger")
    p.add_argument("--checkpoint", default="pytorch/d62-1224/teacher.safetensors")
    p.add_argument("--text-encoder", default="t5gemma")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    device, checkpoint = G.resolve_device(a.device), solstice_hub.checkpoint(a.checkpoint)
    encoder = G.TextEncoder(a.text_encoder, device)
    chosen = {e["id"]: e for e in atlas.read_loras(a.loras)}
    rows = [("no LoRA", None, "")]
    for name in a.loras:
        file = atlas.fetch(chosen[name])
        rows += [(name, file, chosen[name]["trigger"] + ", ")] + ([(name + ", no trigger", file, "")] if a.untriggered else [])
    n, cell, left = len(a.prompts), 100, 150
    page = Image.new("RGB", (left + cell * n, cell * len(rows)), (68, 74, 96))
    for r, (title, file, trigger) in enumerate(rows):
        backend = G.TorchBackend(checkpoint, device, file)
        condition, empty = encoder.encode_many([trigger + s for s in a.prompts])
        x = G.sample(backend, condition, tuple(c.expand(n, *c.shape[1:]) for c in empty), backend.steps, 4.0, 0,
                     backend.sampler, n, seeds=[a.seed] * n)
        ImageDraw.Draw(page).text((6, r * cell + 44), title, fill="white")
        for k, sprite in enumerate(G.to_images(x)):
            sprite = sprite.resize((96, 96), Image.Resampling.NEAREST)
            page.paste(sprite, (left + k * cell, r * cell), sprite)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    page.save(a.out, optimize=True)


if __name__ == "__main__":
    main()
