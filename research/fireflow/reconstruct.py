"""Reproduce the one-potion FireFlow comparison on CPU, using the public sampler."""
import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import generate as G  # noqa: E402

CHECKPOINT = "pytorch/d62-1224/student-20-step.safetensors"
PROMPT = "a red potion bottle"
SEED = 42
SOLVERS = {"fireflow": 8, "euler": 9, "heun": 5}


def measure(init, result):
    """Compare binary masks and unrounded output RGB on their intersection."""
    if not torch.isfinite(result).all():
        raise ValueError("non-finite reconstruction")
    source, drawn = init[:, 3] > 0, result[:, 3] > 0
    common = source & drawn
    if not common.any():
        raise ValueError("no common opaque pixels to score")
    error = (result[:, :3].clamp(-1, 1) - init[:, :3]).abs().movedim(1, -1)
    return {"common_pixels": int(common.sum()), "changed_mask_pixels": int((source ^ drawn).sum()),
            "rgb_mae": float(error[common].mean() * 127.5)}


def compare(backend, condition, empty, source):
    # Use only the 8-bit image, never the original noise or the model's floating-point draw.
    init = G.init_from_image(source)
    images, results = {"Source": source}, {}
    for solver, steps in SOLVERS.items():
        times = []

        def record_time(model, args, output):
            times.append(args[1].item())

        with backend.model.register_forward_hook(record_time):
            result = G.sample(backend, condition, empty, steps, 1.0, SEED, solver,
                              init=init, strength=1.0, source_condition=condition)
        # On these grids only the first call of the return leg is at t=1.
        if len(times) != 18 or times[0] != 0.0 or times[9] != 1.0 or times.count(1.0) != 1:
            raise RuntimeError(f"{solver}: expected nine forwards each way, got {times}")
        results[solver] = {"steps_per_leg": steps, "inversion_times": times[:9], "return_times": times[9:],
                           **measure(init, result)}
        images["FireFlow" if solver == "fireflow" else solver.title()] = G.to_image(result)
    return images, results


def sheet(images):
    width = 224
    page = Image.new("RGB", (len(images) * width, width + 32), (223, 230, 240))
    draw = ImageDraw.Draw(page)
    for i, (name, image) in enumerate(images.items()):
        sprite = image.resize((width, width), Image.Resampling.NEAREST)
        page.paste(sprite, (i * width, 0), sprite)
        draw.text((i * width + width // 2, width + 12), name, anchor="mm", fill=(24, 28, 48), font_size=18)
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="directory for source.png, sheet.png and results.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cpu")
    condition, empty = G.TextEncoder("prism-60m", device).encode(PROMPT)
    backend = G.make_backend(CHECKPOINT, device)
    source = G.to_image(G.sample(backend, condition, empty, 20, 4.0, SEED, "euler"))
    images, results = compare(backend, condition, empty, source)
    args.out.mkdir(parents=True, exist_ok=True)
    source.save(args.out / "source.png")
    sheet(images).save(args.out / "sheet.png")
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    for solver, row in results.items():
        print(f"{solver}: {len(row['inversion_times'])}+{len(row['return_times'])} calls, "
              f"{row['common_pixels']} common pixels, {row['changed_mask_pixels']} mask changes, "
              f"RGB MAE {row['rgb_mae']:.2f}")


if __name__ == "__main__":
    main()
