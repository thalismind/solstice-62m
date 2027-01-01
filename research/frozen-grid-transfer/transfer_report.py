"""Reduce raw outputs to per-image differences and means, then draw the labelled sheets."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from transfer import DEV, LABELS, save, subset


def rgb(x):
    return np.rint((x[:3].clip(-1, 1) + 1) * 127.5).astype("uint8")


def metrics(x, ref):
    a, b = x[3] > 0, ref[3] > 0
    common = a & b
    error = np.abs(rgb(x).astype(float) - rgb(ref))[:, common]
    return dict(
        mse=float(np.square(x.astype(float) - ref).mean()),
        xor=int((a ^ b).sum()),
        mae=float(error.mean()) if common.any() else None,
    )


def differences(row):
    for k in ("uniform", "shifted"):
        row["delta_" + k] = {
            f: row["fitted"][f] - row[k][f] if None not in (row["fitted"][f], row[k][f]) else None for f in row[k]
        }


def means(rows):
    result = {}
    for key in (*LABELS, "delta_uniform", "delta_shifted"):
        result[key] = {}
        for field in ("mse", "xor", "mae"):
            values = [r[key][field] for r in rows if r[key][field] is not None]
            result[key][field] = float(np.mean(values)) if values else None
        if key in LABELS:
            result[key]["empty"] = sum(row[key]["mae"] is None for row in rows)
    return result


def sheet(groups, path):
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    page = Image.new("RGB", (190 + len(groups[0][1]) * 96, len(groups) * 98), "#222537")
    for i, (label, arr) in enumerate(groups):
        ImageDraw.Draw(page).text((5, 98 * i + 36), label, font=font, fill="white")
        for j, x in enumerate(arr):
            im = Image.fromarray(rgb(x).transpose(1, 2, 0))
            bg = Image.new("RGB", (32, 32), "#9899a5")
            bg.paste(im, mask=Image.fromarray(x[3] > 0))
            page.paste(bg.resize((96, 96), Image.Resampling.NEAREST), (190 + 96 * j, 98 * i))
    page.save(path)


def report(root, out):
    audit = json.loads((root / "audit.json").read_text())
    out.mkdir(parents=True)
    cases, summary = [], {}
    sheets = [[], []]
    for model, groups in audit["arms"].items():
        summary[model] = {}
        for p, files in enumerate(groups):
            split = ("fit", "replay")[p]
            s = subset(p)
            ref = np.load(root / f"reference-{p}.npy")[s]
            arrays = {k: np.load(root / v)[s] for k, v in files.items()}
            rows = []
            for i, design in enumerate(DEV["rows"][s]):
                row = {k: metrics(y[i], ref[i]) for k, y in arrays.items()}
                differences(row)
                rows.append(row)
                cases.append(dict(model=model, split=split, design=design["design"], seed=DEV["seeds"][p], **row))
            stats = summary[model][split] = means(rows)
            for k in LABELS:
                assert np.isclose(stats[k]["mse"], audit["scores"][model][p][k], atol=0, rtol=1e-12)
            if not sheets[p]:
                sheets[p].append(("Heun 30", ref))
            for k in ("fitted", "uniform", "shifted"):
                sheets[p].append((model.title() + " " + k, arrays[k]))
    save(out / "cases.json", cases)
    save(out / "summary.json", summary)
    for groups, name in zip(sheets, ("fit.png", "replay.png")):
        sheet(groups, out / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.raw, args.out)
