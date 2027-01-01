"""Audit raw captures and build anonymous sheets; independent of Torch."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ARMS = ("euler", "rectified", "heun")


def audit(trace, name, noise):
    steps = dict(euler=27, rectified=19, heun=14)[name]
    ts = trace["times"]
    assert ts[0] == 1 and ts[-1] == 0
    np.testing.assert_allclose(ts, np.linspace(1, 0, steps + 1), atol=1e-7, rtol=0)
    assert trace["start"] == hashlib.sha256(noise.tobytes()).hexdigest()
    expected = []
    for t, s in zip(ts, ts[1:]):
        if name == "rectified":
            expected.append(["c", t, 16])
            if t <= 0.75001:
                expected.extend([[b, (t + s) / 2, 16] for b in "cu"])
        else:
            for point in [t, s] if name == "heun" and s > 0 else [t]:
                expected.append(["c", point, 16])
                if point <= 0.75001:
                    expected.append(["u", point, 16])
    assert len(expected) == 47 and expected == trace["calls"]


def pixels(raw):
    assert raw.shape == (16, 4, 32, 32) and raw.dtype == np.float32 and np.isfinite(raw).all()
    x = raw.transpose(0, 2, 3, 1)
    rgb = np.rint((x[..., :3].clip(-1, 1) + 1) * 127.5)
    return (np.concatenate([rgb, np.full_like(x[..., 3:], 255)], axis=-1) * (x[..., 3:] > 0)).astype("uint8")


def metrics(im, base):
    a, b = im[..., 3] > 0, base[..., 3] > 0
    visible = a & b
    neighbours = np.lib.stride_tricks.sliding_window_view(np.pad(a, 1), (3, 3)).sum((-2, -1))
    return dict(
        opaque=int(a.sum()),
        border=int(a.sum() - a[1:-1, 1:-1].sum()),
        isolated=int((a & (neighbours == 1)).sum()),
        palette=len(np.unique(im[a, :3], axis=0)),
        alpha_xor=int((a ^ b).sum()),
        shared=int(visible.sum()),
        rgb_mae=float(np.abs(im[visible, :3].astype(float) - base[visible, :3]).mean()) if visible.any() else None,
    )


LABELS = ["Euler CFG\n27 steps", "Rectified-CFG++\n19 steps", "Heun CFG\n14 steps"]


def sheet(order, prompts, images, path, tag=None):
    left = 208 if tag else 88
    page = Image.new("RGB", (left + 8 * 181, 680), "#292936")
    draw = ImageDraw.Draw(page)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    label = ImageFont.truetype("DejaVuSans.ttf", 16)
    if tag:
        draw.text((14, 14), str(tag), "white", ImageFont.truetype("DejaVuSans-Bold.ttf", 24))
        title = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    for i, prompt in enumerate(prompts):
        lines = prompt.replace(" seen ", "\nseen ").replace(" with ", "\nwith ")
        assert all(draw.textlength(line, font=label) < 181 for line in lines.splitlines())
        draw.multiline_text((left + 181 * i, 8), lines, "white", label)
    for j, arm in enumerate(order):
        y = 73 + j * 200
        if tag:
            draw.multiline_text((12, y + 56), LABELS[j], "white", title)
        else:
            draw.text((14, y + 64), "ABC"[j], "white", title)
        for i, rgba in enumerate(images[arm]):
            tile = Image.fromarray(rgba).resize((160, 160), Image.Resampling.NEAREST)
            xy = left + 181 * i, y
            draw.rectangle((*xy, xy[0] + 159, y + 159), "#888888")
            page.paste(tile, xy, tile)
    page.save(path)


def main():
    rng = random.Random(1701)
    rows, key, starts = [], {}, set()
    plan = json.loads(Path(__file__).with_name("inputs.json").read_text())
    Path("blind").mkdir(exist_ok=True)
    Path("labelled").mkdir(exist_ok=True)
    for seed in plan["seeds"]:
        traces = json.loads(Path(f"results/{seed}.json").read_text())
        images = {}
        with np.load(f"results/{seed}.npz", allow_pickle=False) as z:
            noise = z["noise"]
            assert np.isfinite(noise).all() and (noise == noise[0]).all()
            starts.add(traces["euler"]["start"])
            for arm in ARMS:
                audit(traces[arm], arm, noise)
                images[arm] = pixels(z[arm])
                assert np.array_equal(images[arm], z[arm + "_rgba"])
                for i, im in enumerate(images[arm]):
                    rows.append(dict(seed=seed, prompt=plan["prompts"][i], arm=arm, **metrics(im, images["euler"][i])))
        for part, lo in [("binding", 0), ("structure", 8)]:
            name = f"{seed}-{part}"
            key[name] = rng.sample(ARMS, 3)
            prompts = plan["prompts"][lo : lo + 8]
            tiles = {a: v[lo : lo + 8] for a, v in images.items()}
            sheet(key[name], prompts, tiles, Path("blind") / (name + ".png"))
            sheet(ARMS, prompts, tiles, Path("labelled") / (name + ".png"), seed)
    assert len(starts) == 4 and len(rows) == 192
    Path("key.json").write_text(json.dumps(key, indent=2) + "\n")
    with open("metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("Verified 4 distinct seeds, 12 × 47 calls × 16 rows, 192 RGBA decodes and 8 sheet pairs")


def published_summary():
    """Only pair the original visual marks with the corresponding published measurements."""

    def read(filename):
        with Path(__file__).with_name(filename).open(newline="") as f:
            return list(csv.DictReader(f))

    marks = read("binding.csv")
    rows = read("metrics.csv")
    seeds = json.loads(Path(__file__).with_name("inputs.json").read_text())["seeds"]
    for arm in ARMS:
        clear = [sum(int(r[arm]) for r in marks if r["seed"] == str(seed)) for seed in seeds]
        group = [r for r in rows if r["arm"] == arm]
        assert len(group) == 64
        print(arm, "clear", clear, sum(clear))
        pixel_summary(group)


def pixel_summary(group):
    print(
        "blank",
        sum(int(r["opaque"]) == 0 for r in group),
        "edge",
        sum(int(r["border"]) > 0 for r in group),
        "isolated",
        sum(int(r["isolated"]) for r in group),
        "means",
        {k: mean(float(r[k]) for r in group) for k in ("alpha_xor", "rgb_mae", "palette")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="read published CSVs instead of auditing a capture")
    if parser.parse_args().summary:
        published_summary()
    else:
        main()
