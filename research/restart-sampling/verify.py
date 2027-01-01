"""Recount the published tables, or verify raw draws and make fresh tables and a sheet."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
plan = json.loads((HERE / "inputs.json").read_text())
arms = plan["arms"]
packs = plan["packs"]


def measure(root):
    tiles = {}
    rows = []
    hashes = {}
    groups = {}
    assert len(packs) == 8 and len(set((s["seed"], p) for s in packs for p in s["prompts"])) == 64
    for b, pack in enumerate(packs):
        data = np.load(root / f"{b}.npz", allow_pickle=False)
        report = json.loads((root / f"{b}.json").read_text())
        seed = pack["seed"]
        assert hashes.setdefault(seed, report["hashes"]) == report["hashes"]
        assert set(data.files) == set(arms)
        for arm in arms:
            times, branches, empty = zip(*report[arm])
            t = np.array(times)[np.array(branches)]
            assert len(times) == 33 and sum(branches) == 19 and len(t) == 19
            assert np.allclose(times, [x for x in t for _ in range(1 + int(x <= 0.75001))], rtol=0, atol=0)
            assert list(branches) == [v for x in t for v in ([True, False] if x <= 0.75001 else [True])]
            if arm == "heun":
                expected = [1] + list(np.repeat(np.arange(9, 0, -1) / 10, 2))
                reset = [1]
            elif arm == "euler":
                expected = np.arange(19, 0, -1) / 19
                reset = [1]
            else:
                low = {"late": 1, "mid": 5}[arm]
                expected = np.r_[np.arange(17, low, -1), low + 4, low + 2, np.arange(low, 0, -1)] / 17
                reset = [1, (low + 4) / 17]
            assert np.allclose(t, expected, rtol=0, atol=1e-7)
            assert np.allclose([x for x, c, e in report[arm] if c and e], reset, rtol=0, atol=1e-7)
            x = data[arm]
            assert x.shape == (8, 4, 32, 32) and np.isfinite(x).all()
            for i, y in enumerate(x.transpose(0, 2, 3, 1)):
                m = y[:, :, 3] > 0
                im = np.rint((y.clip(-1, 1) + 1) * 127.5).astype("uint8")
                im[:, :, 3] = 255
                im[~m] = 0
                img = Image.open(root / f"{b}-{i}-{arm}.png")
                assert img.mode == "RGBA" and not img.info and np.array_equal(im, img)
                tiles[b, i, arm] = im
                prompt = pack["prompts"][i]
                groups.setdefault((prompt, arm), []).append(im)
                neighbours = np.lib.stride_tricks.sliding_window_view(np.pad(m, 1), (3, 3)).sum(axis=(-2, -1))
                rows.append(
                    dict(
                        arm=arm,
                        prompt=prompt,
                        seed=seed,
                        area=int(m.sum()),
                        blank=int(not m.any()),
                        border=int(m[[0, -1]].any() or m[:, [0, -1]].any()),
                        isolated=int(np.count_nonzero(m & (neighbours == 1))),
                        colours=len(np.unique(im[m, :3], axis=0)),
                    )
                )
    assert len(set(itertools.chain.from_iterable(hashes.values()))) == 8
    assert len(tiles) == len(list(root.glob("*-*-*.png"))) == 256
    print(
        "verified 256 PNG joins, 32 traces x 19 conditional + 14 unconditional = 1056 packed calls; identical matched seed hashes"
    )
    pairs = []
    for (prompt, a), images in groups.items():
        assert len(images) == 4
        dist = []
        diff = []
        for x, y in itertools.combinations(images, 2):
            u = x[:, :, 3] > 0
            v = y[:, :, 3] > 0
            assert (u | v).any()
            dist.append(1 - (u & v).sum() / (u | v).sum())
            diff.append(np.abs(x.astype(float) - y).mean() / 255)
        pairs.append(dict(arm=a, prompt=prompt, mask=float(np.mean(dist)), rgba=float(np.mean(diff))))
    return rows, pairs, tiles


def summarize(rows, pairs):
    for arm in arms:
        print(arm, end=" ")
        for k in ["blank", "border", "isolated", "area", "colours", "mask", "rgba"]:
            v = [float(r[k]) for r in (pairs if k in ["mask", "rgba"] else rows) if r["arm"] == arm]
            print(k, sum(v) if k in ("blank", "border", "isolated") else round(np.mean(v), 6), end="; ")
        print("images with isolated pixels", sum(int(r["isolated"]) > 0 for r in rows if r["arm"] == arm))
    # Resample prompts with the six seed pairs and the two methods kept together.
    sample = np.random.default_rng(0).choice(16, (10000, 16))
    for a, c in itertools.product(["late", "mid"], ["euler", "heun"]):
        for metric in ("mask", "rgba"):
            values = {arm: {r["prompt"]: float(r[metric]) for r in pairs if r["arm"] == arm} for arm in [a, c]}
            delta = np.array([values[a][p] - values[c][p] for p in values[a]])
            print(a, c, metric, "difference", round(np.mean(delta), 6), "positive", sum(delta > 0))
            for name, d in [("difference", delta), ("share positive", delta > 0)]:
                print(name, "95% prompt interval", np.percentile(d[sample].mean(axis=1), [2.5, 97.5]))


def sheet(tiles):
    image = Image.new("RGB", (4 * 164, 5 * 164), "#222633")
    for y, (batch, row) in enumerate([(0, 1), (0, 5), (1, 5), (2, 5), (3, 5)]):
        for x, arm in enumerate(arms):
            tile = tiles[batch, row, arm]
            visible = np.where(tile[:, :, 3:] > 0, tile[:, :, :3], 136)
            image.paste(
                Image.fromarray(visible).resize((160, 160), Image.Resampling.NEAREST), (164 * x + 2, 164 * y + 2)
            )
    return image


def read_table(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draws", type=Path, nargs="?")
    args = parser.parse_args()
    if args.draws:
        rows, pairs, tiles = measure(args.draws)
        for table, name in [(rows, "sprites"), (pairs, "prompts")]:
            with (args.draws / (name + ".csv")).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)
        sheet(tiles).save(args.draws / "examples.png")
    else:
        rows, pairs = read_table("sprites.csv"), read_table("prompts.csv")
    summarize(rows, pairs)
