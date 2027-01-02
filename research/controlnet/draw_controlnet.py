"""Draw a prompt after a map: the plain prompt, the fixed guide and the trained branch, with the same seeds.

    python research/controlnet/draw_controlnet.py --control control.safetensors --source sprite.png \
        --prompt "blue knight, front view" --out knight.png

    python research/controlnet/draw_controlnet.py --control inpaint.safetensors --source knight.png --box 0 0 32 12 \
        --prompt "knight wearing a golden crown, front view" --out crown.png
    python research/controlnet/draw_controlnet.py --control palette.safetensors --palette "#0b1d3a,#1f4e8c,#4f9bd9,#a9dcf5" \
        --prompt "dragon, side view" --out dragon.png
    python research/controlnet/draw_controlnet.py --control view.safetensors --source knight.png --source-prompt "blue knight, front view" \
        --prompt "blue knight, back view, facing away" --out back.png
    python research/controlnet/draw_controlnet.py --control rough.safetensors --source placeholder.png \
        --prompt "brown treasure chest with a gold lock, front view" --out chest.png

Inpaint redraws the box (left, top, right, bottom) and keeps the rest of the source; its free method is the same drawing
without the net. Palette needs no source, and its free method is generate.py's palette lock.
View draws the source's character from the side that the prompt asks for; its free method is research/reference-attention,
which also needs the source's own prompt.
For rough, the source is the placeholder itself: flat colours, no outline. Its free method is SDEdit, generate.py's --init-image.

The source is a 32x32 PNG with a transparent background. The branch gets the kind of map it was trained on, made from the
source (depth, segmentation and pose download their estimator); the fixed guide gets the source's filled shape. Rows: the
source, its map, the plain prompt, the fixed guide, the trained branch. Columns are seeds.
"""
import argparse
import sys
from pathlib import Path

import controlnet as C
import maps as M
import numpy as np
import torch
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / name) for name in ("factorized-diffusion", "reference-attention")]
import generate as G  # noqa: E402
from guides import Hold, retexture  # noqa: E402
from palette import PaletteHook, parse_palette  # noqa: E402
from reference import Reference  # noqa: E402


def keep_rest(source, area):
    """A guide for generate.sample(palette=...): outside the area (1: redraw), the model's estimate is the source, to the end."""
    return Hold(lambda x, s: torch.where(area > 0, x, s), source, t_end=0.0)


@torch.inference_mode()
def compare(backend, encoder, control, prompt, source, drawn_map, seeds=4, seed=0, steps=None, strength=1.0, area=None, lock=None, looking=None,
            redraw=None):
    """{label: sprites}. The guide is the Structure Guide's silhouette alone (dark=0): it copies none of the source's colours.
    area [1, 1, 32, 32]: for inpaint, what may change. lock: for palette, the free method's hook.
    looking: for view, the backend of the free method. redraw: for rough, how much SDEdit redraws in place of the fixed guide (0..1)."""
    condition, empty = encoder.encode_many([prompt])
    rows = {"source": source.expand(seeds, -1, -1, -1)}
    for label in ("plain prompt", "fixed guide", "ControlNet"):
        control.map, control.strength = (drawn_map if label == "ControlNet" else None), strength
        guide = Hold(lambda x, s: retexture(x, s, dark=0), rows["source"]) if label == "fixed guide" else None
        if area is not None and label != "plain prompt":
            guide = keep_rest(rows["source"], area)
        if lock is not None and label == "fixed guide":
            guide = lock
        if redraw is not None and label == "fixed guide":
            rows["SDEdit"] = G.sample(backend, condition, empty, steps or backend.steps, 4.0, seed, backend.sampler, seeds, init=source, strength=redraw)
            continue
        if looking is not None:
            guide = None
        rows[label] = G.sample(looking if looking is not None and label == "fixed guide" else backend, condition, empty, steps or backend.steps, 4.0, seed, backend.sampler, seeds, palette=guide)
    control.map = None
    return rows


def map_of(kind, image, source):
    """The source's map of this kind, [1, 3, 32, 32], or more channels (maps.CHANNELS)."""
    if kind in M.VIEWS:   # the source itself
        return torch.cat([source[:, :3] * M.shape(source), M.shape(source) * 2 - 1], 1)
    if kind == "edge":
        return M.edge(source)
    if kind == "scribble":
        return M.scribble(source)
    if kind == "rough":
        return M.drawing(source)
    import estimate as E
    run = {"depth": E.Depth, "segmentation": E.Segmentation, "pose": E.Pose}[kind](E.MODELS[kind], source.device)
    found = run(np.asarray(image.convert("RGBA")))
    if kind == "pose":
        return M.draw_pose(torch.from_numpy(found[0])[None]).to(source)
    found = torch.from_numpy(found)[None]
    if kind == "segmentation":
        return M.region_colours(found).to(source)
    return torch.cat([found[:, None].to(source) / 255, M.shape(source), torch.zeros_like(source[:, :1])], 1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--control", type=Path, required=True, help="a file written by train_controlnet.py")
    p.add_argument("--source", type=Path, help="needed for every kind but palette")
    p.add_argument("--source-prompt", default="", help="view: what the source shows, for the free method (default: the prompt)")
    p.add_argument("--box", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), help="inpaint: the pixels to redraw")
    p.add_argument("--palette", default="", help="palette: 4 to 16 colours, #rrggbb,#rrggbb,... or a name generate.py knows")
    p.add_argument("--prompt", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", default=G.solstice_hub.DEFAULT_CHECKPOINT)
    p.add_argument("--text-encoder", default="prism-60m")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    a = p.parse_args(argv)
    device = G.resolve_device(a.device)
    if not a.source and not a.palette:
        p.error("give --source, or --palette for a palette net")
    if a.source:
        with Image.open(a.source) as image:
            if image.size != (32, 32):
                p.error(f"--source must be 32x32 pixels, not {image.width}x{image.height}")
            source, image = G.init_from_image(image).to(device), image.copy()
        if not (source[:, 3] < 0).any():
            p.error("--source needs a transparent background")
    backend = G.TorchBackend(G.solstice_hub.checkpoint(a.checkpoint), device)
    control = C.load(backend.model, a.control)
    area = lock = None
    if (control.kind == "palette") != bool(a.palette) or (control.kind == "inpaint") != bool(a.box):
        p.error(f"this is a net for {control.kind}: --palette is for palette nets, and --box for inpaint nets")
    with torch.inference_mode():
        if control.kind == "palette":
            colours = parse_palette(a.palette).to(device)
            if not 4 <= len(colours) <= 16:
                p.error(f"--palette needs 4 to 16 colours, not {len(colours)}")
            drawn_map, lock = M.palette(colours[None]), PaletteHook(colours, t_start=0.5)
            source = torch.cat([M.swatches(colours[None]) * 2 - 1, torch.ones(1, 1, 32, 32, device=device)], 1)
        elif control.kind == "inpaint":
            left, top, right, bottom = a.box
            area = torch.zeros(1, 1, 32, 32, device=device)
            area[..., top:bottom, left:right] = 1
            if not area.any():
                p.error("--box holds no pixels")
            inside = M.shape(source)
            source = torch.cat([source[:, :3] * inside, inside * 2 - 1], 1)
            drawn_map = M.inpaint(source, area)
        else:
            drawn_map = map_of(control.kind, image, source)
        shown = drawn_map if control.kind != "palette" else M.swatches(colours[None])
        shown = M.picture(control.kind, shown) if control.kind in ("inpaint", "rough", *M.VIEWS) else shown
    encoder, looking = G.TextEncoder(a.text_encoder, device), None
    if control.kind in M.VIEWS:
        with torch.inference_mode():
            looking = Reference(backend, drawn_map, encoder.encode_many([a.source_prompt or a.prompt])[0])
    rows = compare(backend, encoder, control, a.prompt, source, drawn_map, a.seeds, a.seed, strength=a.strength, area=area, lock=lock, looking=looking,
                   redraw=0.7 if control.kind == "rough" else None)
    for label, x in list(rows.items())[1:] if control.kind != "palette" else ():
        print(f"{label:14s} shape overlap {C.overlap(x, M.shape(source)).mean():.2f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pictures = list(rows.values())
    C.sheet([pictures[0], shown.expand(a.seeds, -1, -1, -1), *pictures[1:]]).save(a.out)
    print("saved", a.out)
    return rows


if __name__ == "__main__":
    main()
