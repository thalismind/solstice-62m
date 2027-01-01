"""Recount the published pairs, or verify raw draws and make a fresh table and sheet."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def measure(root):
    packs = json.loads((HERE / "inputs.json").read_text())["packs"]
    assert len({(p, x["seed"]) for x in packs for p in x["prompts"]}) == 64
    rows = []
    tiles = {}
    packed = {}
    for b, pack in enumerate(packs):
        trace = json.loads((root / f"{b}.json").read_text())
        raw = np.load(root / f"{b}.npz", allow_pickle=False)
        assert set(trace) == set(raw.files) == {"cat4", "cat8", "grid4", "grid8", "heun"}
        assert len(trace["heun"]) == 103 and all(n == 8 for t, n in trace["heun"])
        packed["heun"] = packed.get("heun", 0) + 103
        for arm in raw.files:
            x = raw[arm]
            assert x.shape == (8, 4, 32, 32) and np.isfinite(x).all()
            if arm != "heun":
                tr = trace[arm]
                packed[arm] = packed.get(arm, 0) + sum(tr["packed"])
                assert tr["packed"][0] == max(c for c, u in tr["counts"])
                assert tr["packed"][1] == sum(
                    any(len(t) > k + 1 and t[k] <= 0.75001 for t in tr["times"]) for k in range(tr["packed"][0])
                )
            for i, v in enumerate(x.transpose(0, 2, 3, 1)):
                if arm != "heun" and trace[arm]["counts"][i][0] == 0:
                    continue
                path = root / f"{b}-{i}-{arm}.png"
                img = Image.open(path)
                decoded = np.rint((v.clip(-1, 1) + 1) * 127.5).astype("uint8")
                decoded[:, :, 3] = 255
                decoded[v[:, :, 3] <= 0] = 0
                assert img.mode == "RGBA" and not img.info and np.array_equal(decoded, img)
                tiles[b, i, arm] = decoded
        for i, prompt in enumerate(pack["prompts"]):
            for scale in [4, 8]:
                cat = "cat" + str(scale)
                grid = "grid" + str(scale)
                t = trace[cat]["times"][i]
                acc = trace[cat]["acceleration"][i]
                n = len(t) - 1
                m = sum(x <= 0.75001 for x in t[:-1])
                q = n - m
                assert 2 <= n <= 100 and t[0] == 1 and t[-1] == 0 and trace[cat]["counts"][i] == [n, m]
                assert acc[0] is None and len(acc) == n
                for j, (here, end) in enumerate(zip(t, t[1:])):
                    h = 0.01 if j == 0 else min(here, max(0.01, scale / acc[j])) if acc[j] else here
                    assert here > end and abs((here - end) - h) < 1e-12
                row = dict(
                    pack=b,
                    row=i,
                    prompt=prompt,
                    seed=pack["seed"],
                    scale=scale,
                    conditional=n,
                    unconditional=m,
                    total=n + m,
                    matched=int(m > 0),
                )
                if not m:
                    assert not trace[grid]["counts"][i][0]
                    rows.append(row)
                    continue
                assert trace[grid]["counts"][i] == [n, m]
                expected = np.r_[np.linspace(1, 0.75, q + 1)[:-1], np.linspace(0.75, 0, m + 1)]
                g = trace[grid]["times"][i]
                assert np.allclose(g, expected, atol=1e-12, rtol=0) and sum(x <= 0.75001 for x in g[:-1]) == m
                for k, arm in [("cat", cat), ("grid", grid), ("heun", "heun")]:
                    mask = tiles[b, i, arm][:, :, 3] > 0
                    row[k + "_mse"] = float(np.mean((raw[arm][i].astype(float) - raw["heun"][i]) ** 2))
                    row[k + "_empty"] = int(not mask.any())
                    row[k + "_border"] = int(mask[[0, -1]].any() or mask[:, [0, -1]].any())
                row["delta"] = row["cat_mse"] - row["grid_mse"]
                rows.append(row)
    assert len(rows) == 128 and len(tiles) == len(list(root.glob("*-*-*.png")))
    print("verified rows, PNG joins, packed calls", len(rows), len(tiles), packed, sum(packed.values()))
    return rows, tiles


def summarize(rows):
    for scale in (4, 8):
        group = [r for r in rows if int(r["scale"]) == scale]
        matched = [r for r in group if int(r["matched"])]
        print("lambda", scale, "matched", len(matched), "of", len(group))
        for name in ("conditional", "unconditional", "total"):
            calls = [int(r[name]) for r in group]
            print(
                name,
                "sum",
                sum(calls),
                "mean",
                np.mean(calls),
                "min Q1 median Q3 max",
                np.percentile(calls, [0, 25, 50, 75, 100]),
            )
        if not matched:
            continue
        for k in ("cat_mse", "grid_mse", "delta"):
            print(k, np.mean([float(r[k]) for r in matched]))
        for k in ("empty", "border"):
            print(k, sum(int(r[arm + "_" + k]) for r in matched for arm in ("cat", "grid", "heun")))
        by_prompt = {}
        for r in matched:
            by_prompt.setdefault(r["prompt"], []).append(float(r["delta"]))
        print("lower error", sum(float(r["delta"]) < 0 for r in matched))
        print(
            "mean difference by seed",
            [np.mean([float(r["delta"]) for r in matched if int(r["seed"]) == s]) for s in range(21, 25)],
        )
        if len(matched) == 64:
            # Resample subjects, not 64 independent draws. Keep both methods and all seeds paired.
            delta = np.array(list(by_prompt.values()))
            sample = np.random.default_rng(0).choice(16, (10000, 16))
            for metric in (delta, delta < 0):
                print("95% prompt interval", np.percentile(metric.mean(axis=1)[sample].mean(axis=1), [2.5, 97.5]))


def sheet(tiles):
    image = Image.new("RGB", (5 * 164, 3 * 164), "#222633")
    for y, (batch, row) in enumerate([(0, 1), (2, 4), (6, 6)]):
        for x, arm in enumerate(("heun", "cat4", "grid4", "cat8", "grid8")):
            tile = tiles.get((batch, row, arm))
            if tile is not None:
                visible = np.where(tile[:, :, 3:] > 0, tile[:, :, :3], 136)
                image.paste(
                    Image.fromarray(visible).resize((160, 160), Image.Resampling.NEAREST), (164 * x + 2, 164 * y + 2)
                )
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draws", type=Path, nargs="?")
    args = parser.parse_args()
    if args.draws:
        rows, tiles = measure(args.draws)
        with (args.draws / "pairs.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        sheet(tiles).save(args.draws / "examples.png")
    else:
        with (HERE / "pairs.csv").open() as f:
            rows = list(csv.DictReader(f))
    summarize(rows)
