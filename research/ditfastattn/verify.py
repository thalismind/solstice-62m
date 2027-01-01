"""Rebuild the per-sprite and drift tables, timings and comparison sheets from pilot output."""

import csv
import hashlib
import json
import random
import sys
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def verify(raw, profile, page):
    page.mkdir()

    def read(path):
        return json.loads(path.read_text())

    m = read(Path(__file__).with_name("inputs.json"))
    methods = ["dense", "ast", "asc", "wa"]
    key = {}
    rng = random.Random(240608552)
    metrics = []
    drift = []
    timings = {}
    (page / "blind").mkdir(exist_ok=True)
    for seed in m["seeds"]:
        images = {}
        for mode in methods:
            name = f"{seed}-{mode}"
            with np.load(raw / (name + ".npz")) as z:
                x, rgba, noise = z["x"], z["rgba"], z["initial"]
            assert np.isfinite(x).all()
            t = read(raw / (name + ".json"))
            timings[name] = t
            assert t["start"] == hashlib.sha256(noise.tobytes()).hexdigest() == m["starts"][str(seed)]
            alpha = x[:, 3:] > 0
            rgb = np.rint((x[:, :3].clip(-1, 1) + 1) * 127.5).astype("uint8")
            assert np.array_equal(np.concatenate((rgb * alpha, alpha * 255), axis=1).transpose(0, 2, 3, 1), rgba)
            if mode == "dense":
                ref, base = x, rgba
            images[mode] = rgba
            for i, prompt in enumerate(m["prompts"]):
                a = rgba[i, ..., 3] > 0
                b = base[i, ..., 3] > 0
                common = a & b
                metrics.append(
                    [
                        seed,
                        prompt,
                        mode,
                        np.square(x[i].astype(float) - ref[i]).mean(),
                        int((a ^ b).sum()),
                        np.abs(rgba[i, ..., :3].astype(float) - base[i, ..., :3])[common].mean()
                        if common.any()
                        else "",
                        int(not a.any()),
                    ]
                )
        for row in read(raw / f"{seed}-drift.json"):
            drift.append([seed] + row)
        for lo, group in [(0, "binding"), (8, "structure")]:
            tag = f"{seed}-{group}"
            key[tag] = rng.sample(methods, 4)
            for show in [False, True]:
                im = Image.new("RGB", (1482, 770), "#202630")
                d = ImageDraw.Draw(im)
                for row, mode in enumerate(methods if show else key[tag]):
                    y = 76 + 172 * row
                    d.text(
                        (8, y + 64),
                        ["Dense", "AST", "ASC", "WA-RS"][row] if show else "ABCD"[row],
                        font=ImageFont.truetype("DejaVuSans-Bold.ttf", 18),
                        fill="white",
                    )
                    for j in range(8):
                        x = 110 + 170 * j
                        if row == 0:
                            d.multiline_text(
                                (x, 8),
                                "\n".join(textwrap.wrap(m["prompts"][lo + j], 18)),
                                font=ImageFont.truetype("DejaVuSans.ttf", 15),
                                fill="white",
                            )
                        tile = Image.fromarray(images[mode][lo + j]).resize((160, 160), Image.Resampling.NEAREST)
                        d.rectangle((x, y, x + 159, y + 159), fill="#888888")
                        im.paste(tile, (x, y), tile)
                im.save((page if show else (page / "blind")) / (tag + ".png"))
    for name, fields, rows in [
        ("metrics", "seed prompt method mse xor rgb_mae blank", metrics),
        ("drift", "seed step branch module loop method rel_l2 cosine", drift),
    ]:
        with (page / (name + ".csv")).open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(fields.split())
            w.writerows(rows)
    (page / "timing.json").write_text(
        json.dumps(
            dict(
                profile=read(profile),
                confirm=read(raw / "confirm.json") if (raw / "confirm.json").exists() else None,
                runs=timings,
            ),
            indent=2,
        )
        + "\n"
    )
    (page / "key.json").write_text(json.dumps(key, indent=2))
    print("Verified", len(metrics), "draws, all RGBA and original starts matched;", len(drift), "comparison rows.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
