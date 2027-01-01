"""Audit the archived 40-step references and all 20 timed packs. Freeze before replay."""

import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
from feasibility import crossover, reward
from PIL import Image, ImageDraw, ImageFont


def verify(raw, page):
    page.mkdir()
    manifest = Path(__file__).with_name("inputs.json")
    m = json.loads(manifest.read_text())
    prompts = m["prompts"]
    records = json.loads((raw / "records.json").read_text())
    assert len(records) == 20 and sum(r["rows"] for r in records) == 2880
    assert sum(len(r["times"]) for r in records) == 300
    conditions = {}
    rows = []
    key = {}
    seen = set()
    rng = random.Random(261003202)
    (page / "blind").mkdir(exist_ok=True)

    def decoded(image, x):
        alpha = x[:, 3:] > 0
        rgb = np.rint((x[:, :3].clip(-1, 1) + 1) * 127.5).astype("uint8")
        assert np.isfinite(x).all() and np.array_equal(
            np.concatenate((rgb * alpha, alpha * 255), axis=1).transpose(0, 2, 3, 1), image
        )

    for si, seed in enumerate(m["seeds"]):
        with np.load(raw / f"full-{seed}.npz") as z:
            x0, base, noise = z["x"], z["rgba"], z["initial"]
        assert (noise == noise[0]).all()
        decoded(base, x0)
        images = {40: base, **{b: np.empty_like(base) for b in m["steps"]}}
        for r in records:
            if r["seed"] != seed:
                continue
            b, ids, t = r["steps"], r["ids"], r["times"]
            assert ids == list(range(16) if b == 15 else range(ids[0], 16, 2)) and len(t) == b
            assert min(t) > 0 and np.allclose(t, np.linspace(1, 0, b, endpoint=False), rtol=1e-6)
            assert r["rows"] == b * len(ids) and r["seconds"] > 0
            with np.load(raw / (r["name"] + ".npz")) as z:
                x, rgba, xn, v = z["x"], z["rgba"], z["initial"], z["velocity"]
            assert np.array_equal(xn, noise[ids]) and v.shape == (b, len(ids), 4, 32, 32)
            for dt, velocity in zip(np.diff(t + [0.0]), v, strict=True):
                xn = xn + np.float32(dt) * velocity
            assert np.array_equal(xn, x)
            decoded(rgba, x)
            images[b][ids] = rgba
            variation, score = reward(v)
            for j, i in enumerate(ids):
                assert conditions.setdefault(i, r["condition"][j]) == r["condition"][j]
                assert (seed, i, b) not in seen
                seen.add((seed, i, b))
                a = base[i, ..., 3] > 0
                q = rgba[j, ..., 3] > 0
                assert (a & q).any()
                rows.append(
                    dict(
                        seed=seed,
                        index=i,
                        prompt=prompts[i],
                        steps=b,
                        variation=variation[j],
                        reward=score[j],
                        mse=np.square(x[j].astype(float) - x0[i]).mean(),
                        alpha_xor=int((a ^ q).sum()),
                        rgb_mae=np.abs(rgba[j, ..., :3].astype(float) - base[i, ..., :3])[a & q].mean(),
                    )
                )
        if si == 1:
            assert len(rows) == 96
            choices = {}
            for metric, sign in [("reward", 1), ("mse", -1)]:
                fit = np.zeros((4, 16, 3))
                for r in rows:
                    fit[m["seeds"].index(r["seed"]), r["index"], m["steps"].index(r["steps"])] = sign * r[metric]
                choices[metric] = {k: v for k, v in crossover(fit).items() if k.endswith(("index", "indices"))}
            dst = page / "choices.json"
            dst.write_text(json.dumps(choices, indent=2) + "\n")
        for lo in (0, 8):
            tag = f"{seed}-{lo}"
            key[tag] = rng.sample([40, 10, 15, 20], 4)
            for show in [False, True]:
                im = Image.new("RGB", (1412, 740), "#202630")
                d = ImageDraw.Draw(im)
                for row, b in enumerate([40, 10, 15, 20] if show else key[tag]):
                    y = 47 + 172 * row
                    d.text(
                        (16, y + 64),
                        str(b) if show else "ABCD"[row],
                        font=ImageFont.truetype("DejaVuSans-Bold.ttf", 20),
                        fill="white",
                    )
                    for j in range(8):
                        x = 63 + 168 * j
                        if row == 0:
                            d.text(
                                (x, 10), prompts[lo + j], font=ImageFont.truetype("DejaVuSans.ttf", 17), fill="white"
                            )
                        tile = Image.fromarray(images[b][lo + j]).resize((160, 160), Image.Resampling.NEAREST)
                        d.rectangle((x, y, x + 159, y + 159), fill="#888888")
                        im.paste(tile, (x, y), tile)
                im.save((page if show else (page / "blind")) / (tag + ".png"))
    assert len(set(conditions.values())) == 16 and len(seen) == 192
    (page / "key.json").write_text(json.dumps(key, indent=2))
    with (page / "metrics.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (page / "timing.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "condition"} for r in records], indent=2) + "\n"
    )
    print(
        "192 matched draws plus 64 references, all decoded, identical starting tensors, 16 consistent distinct condition hashes and exact Euler reconstructions. No empty/disjoint masks."
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
