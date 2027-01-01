"""Compare Turbo 20's four loop windows to matched full-depth sprites."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from adaptive_loop_depth import G, HERE, STEPS, WINDOWS, measured_draw, solstice_hub


PROMPTS = list(csv.DictReader((HERE / "placement_prompts.csv").read_text().splitlines()))
EXAMPLES = [(0, "fishing-rod"), (1, "bicycle"), (0, "moss")]


def seeds(block):
    return [(32 * block + i + 1) << 16 for i in range(32)]


def metrics(x, image, ref, base):
    mask, target = image[..., 3] > 0, base[..., 3] > 0
    shared = mask & target
    diff = np.abs(image[shared, :3].astype(float) - base[shared, :3])
    return dict(
        alpha_xor_px=int((mask ^ target).sum()),
        common_rgb_mae=float(diff.mean()) if diff.size else None,
        endpoint_mse=float(np.square(x.astype(float) - ref).mean()),
        shared_px=int(shared.sum()),
        foreground_px=int(mask.sum()),
        reference_px=int(target.sum()),
    )


def compare(block, name, x, images, ref, base):
    for i, (prompt, seed) in enumerate(zip(PROMPTS, seeds(block), strict=True)):
        yield dict(
            block=block,
            seed=seed,
            design=prompt["design"],
            family=prompt["family"],
            quarter=name,
            **metrics(x[i], images[i], ref[i], base[i]),
        )


def save(out, rows, examples):
    with (out / "placement.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    sheet = Image.new("RGB", (32 * len(WINDOWS), 32 * len(EXAMPLES)), "#bdbdbd")
    for i, key in enumerate(EXAMPLES):
        for j, name in enumerate(WINDOWS):
            sprite = Image.fromarray(examples[key, name])
            sheet.paste(sprite, (32 * j, 32 * i), sprite)
    sheet.resize((sheet.width * 5, sheet.height * 5), Image.Resampling.NEAREST).save(out / "placement.png")


def report(path):
    rows = list(csv.DictReader(path.read_text().splitlines()))
    assert len(rows) == 256
    # Keep each prompt's two draws together, and use the same indices for every window.
    sample = np.random.default_rng(42).integers(32, size=(10000, 32))
    for q in list(WINDOWS)[1:]:
        pairs = {(int(r["block"]), int(r["seed"]), r["design"]): r for r in rows if r["quarter"] == q}
        ordered = [pairs[b, seeds(b)[i], p["design"]] for i, p in enumerate(PROMPTS) for b in range(2)]
        xor = np.array([int(r["alpha_xor_px"]) for r in ordered]).reshape(32, 2)
        counts = (xor == 0).sum(1)
        interval = np.percentile(counts[sample].sum(1), [2.5, 97.5])
        print(q, "alpha mean", xor.mean(), "unchanged", counts.sum(), "95% interval", interval)
        for field in ("common_rgb_mae", "endpoint_mse"):
            values = [float(r[field]) for r in ordered if r[field]]
            print(field, len(values), np.mean(values) if values else None)


@torch.inference_mode()
def run(out):
    out.mkdir(parents=True)
    device = torch.device("cuda")
    backend = G.TorchBackend(solstice_hub.checkpoint("pytorch/d62-1224/student-20-step.safetensors"), device)
    assert backend.guided and not backend.self_cond and backend.steps == STEPS
    conditions = G.TextEncoder("prism-60m", device, "fp32").encode_many([p["prompt"] for p in PROMPTS])
    rows, examples = [], {}
    grid = torch.linspace(1, 0, STEPS + 1).tolist()[:-1]
    for b in range(2):
        arms = list(WINDOWS)[1:]
        if b:
            arms.reverse()
        for name in ["full", *arms]:
            y, trace = measured_draw(backend, conditions, WINDOWS[name], seeds(b))
            expected = [(t, 2 if name == f"Q{1 + i // 5}" else 3, 2) for i, t in enumerate(grid)]
            if trace != expected or not y.isfinite().all():
                raise RuntimeError(f"Unexpected output or trace in block {b}, {name}")
            x, images = y.cpu().numpy(), np.stack(G.to_images(y))
            for i, p in enumerate(PROMPTS):
                key = (b, p["design"])
                if key in EXAMPLES:
                    examples[key, name] = images[i]
            if name == "full":
                ref, base = x, images
            else:
                rows.extend(compare(b, name, x, images, ref, base))
    save(out, rows, examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Redraw on CUDA into a new directory; omit to summarize saved rows")
    args = parser.parse_args()
    if args.out:
        run(args.out)
    report((args.out or HERE) / "placement.csv")
