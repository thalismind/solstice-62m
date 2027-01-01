"""Verify cached pilot inputs and calls, score paired sprites and make masked sheets."""

import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ARMS = ("full", "alpha", "ta", "reuse", "short")
SEEDS = range(101, 105)
BASELINE = HERE.parent / "tacache"
PROMPTS = (BASELINE / "prompts.txt").read_text().splitlines()


def read(path):
    return json.loads(path.read_text())


def verify_search(base, table, records):
    assert dict(table, anchors=base["anchors"]) == base
    assert table["anchors"] == records[0]["anchors"]
    k, d = np.abs(base["kdt"]), np.array(base["d"])

    def visit(prefix):
        i = prefix[-1]
        hops = 10 - len(prefix)
        if not hops <= 38 - i <= 12 * hops:
            return
        if i == 38:
            yield prefix + (39,)
            return
        for j in range(i + 1, min(i + 12, 38) + 1):
            if j == i + 1 or (k[i:j].sum() <= 0.05 and d[i:j].sum() <= 0.5):
                yield from visit(prefix + (j,))

    feasible = set(visit((0, 1, 2)))
    assert len(records) == len(feasible) and feasible == {tuple(r["anchors"]) for r in records}
    assert records == sorted(records, key=lambda r: (r["mae"], r["anchors"] != base["anchors"], r["anchors"]))
    for r in records:
        assert len(r["folds"]) == 2 and r["mae"] == np.mean(r["folds"]) and np.isfinite(r["mae"])
    return next(i + 1 for i, r in enumerate(records) if r["anchors"] == base["anchors"])


def verify_calls(records, base, table):
    expected = {
        "full": list(range(40)),
        "alpha": table["anchors"],
        "short": list(range(11)),
        "ta": base["anchors"],
        "reuse": base["anchors"],
    }
    assert len(records) == 20
    assert {(r["arm"], r["seed"]) for r in records} == {(a, s) for a in ARMS for s in SEEDS}
    for r in records:
        assert r["indices"] == expected[r["arm"]]
        assert r["rows"] == len(r["indices"]) * 16 and r["seconds"] > 0


def neighbors(a):
    return np.lib.stride_tricks.sliding_window_view(np.pad(a, 1), (3, 3)).sum((-1, -2))


def thin_components(mask):
    # Connected, with no solid 2x2 anywhere. Count detached shapes, not spurs.
    unseen = set(zip(*np.nonzero(mask)))
    while unseen:
        point = unseen.pop()
        stack, group = [point], {point}
        while stack:
            y, x = stack.pop()
            for i in range(y - 1, y + 2):
                for j in range(x - 1, x + 2):
                    if (i, j) in unseen:
                        unseen.remove((i, j))
                        group.add((i, j))
                        stack.append((i, j))
        if not any({(y + 1, x), (y, x + 1), (y + 1, x + 1)} <= group for y, x in group):
            yield group


def measure(ref, image):
    m, a = ref[:, :, 3] > 0, image[:, :, 3] > 0
    n = neighbors(a)
    rim, edge = m & (neighbors(m) < 9), a & (n < 9)
    denom = rim.sum() + edge.sum()
    both = a & m
    thin = list(thin_components(m))
    return dict(
        f1=2 * (rim & edge).sum() / denom if denom else 1.0,
        xor=int((m != a).sum()),
        isolated=int((a & (n == 1)).sum()),
        blank=int(not a.any()),
        thin=len(thin),
        lost=sum(not any(a[pt] for pt in group) for group in thin),
        rgb=np.abs(ref[both, :3].astype(float) - image[both, :3]).mean() if both.any() else None,
    )


def summarize(rows):
    vals = {}
    fields = ["f1", "xor", "rgb", "mse", "isolated", "blank", "thin", "lost"]
    for a in ARMS:
        vals[a] = {k: np.array([float(r[k]) for r in rows if r["arm"] == a]).reshape(4, 16) for k in fields}
    rng = np.random.default_rng(401)
    seeds = rng.integers(4, size=(10000, 4, 1))
    prompts = rng.integers(16, size=(10000, 1, 16))
    out = {}
    for a in ARMS:
        out[a] = {}
        for k in fields:
            v = vals[a][k]
            d = vals["alpha"][k] - v
            out[a][k] = dict(
                mean=v.mean(),
                median=np.median(v),
                total=float(v.sum()),
                delta=d.mean(),
                by_seed=d.mean(axis=1).tolist(),
                ci=np.percentile(d[seeds, prompts].mean((1, 2)), [2.5, 97.5]).tolist(),
                lower_equal_higher=[int(x.sum()) for x in (d < 0, d == 0, d > 0)],
            )
    return out


def sheet(data, prompts, seed, start, order, labels):
    canvas = Image.new("RGB", (1440, 855), "#444444")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw.text((8, 5), f"Seed {seed}", fill="white", font=font)
    for j in range(8):
        x = 120 + 165 * j
        draw.text((x + 3, 5), prompts[start + j], fill="white", font=font)
        for i, a in enumerate(order):
            y = 30 + 165 * i
            if j == 0:
                draw.text((8, y + 65), labels[i], fill="white", font=font)
            im = Image.fromarray(data[a, seed][1][start + j]).resize((160, 160), Image.Resampling.NEAREST)
            draw.rectangle((x, y, x + 159, y + 159), fill="#838383")
            canvas.paste(im, (x, y), im)
    return canvas


def measure_draws(data, out):
    prompts = PROMPTS
    rng = random.Random(401)
    rows, key = [], {}
    for s in SEEDS:
        x0, ref = data["full", s]
        for a in ARMS:
            x, rgba = data[a, s]
            for i, prompt in enumerate(prompts):
                rows.append(
                    dict(arm=a, seed=s, prompt=prompt, mse=((x[i] - x0[i]) ** 2).mean(), **measure(ref[i], rgba[i]))
                )
        for j in (0, 8):
            order = ["full"] + rng.sample(ARMS[1:], 4)
            file = f"{s}-{j}.png"
            key[file] = order
            sheet(data, prompts, s, j, order, ["Reference", "A", "B", "C", "D"]).save(out / file)
    labels = ["Full 40", "Alpha 11", "TACache 11", "Reuse 11", "Euler 11"]
    sheet(data, prompts, 103, 8, ARMS, labels).save(out / "comparison.png")
    with (out / "sprites.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, obj in [("key", key), ("summary", summarize(rows))]:
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False))


def report(folder=HERE):
    base = read(BASELINE / "table.json") if folder == HERE else read(folder / "standard.json")
    table, records = read(folder / "table.json"), read(folder / "calls.json")
    search = read(folder / "search.json")
    rank = verify_search(base, table, search)
    print("Selected:", search[0], "Standard rank:", rank, "of", len(search), search[rank - 1])
    verify_calls(records, base, table)
    with (folder / "sprites.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(r["arm"], int(r["seed"]), r["prompt"]) for r in rows] == [
        (a, s, p) for s in SEEDS for a in ARMS for p in PROMPTS
    ]
    computed, saved = summarize(rows), read(folder / "summary.json")
    print("method  F1  flips  RGB  MSE  median ms")
    for a in ARMS:
        for k, stats in computed[a].items():
            for label, value in stats.items():
                np.testing.assert_allclose(value, saved[a][k][label], atol=1e-10, rtol=0)
        times = [r["seconds"] for r in records if r["arm"] == a]
        print(a, *(computed[a][k]["mean"] for k in ("f1", "xor", "rgb", "mse")), round(1000 * np.median(times)))
        if a in ("ta", "short"):
            for k in ("f1", "xor"):
                stats = computed[a][k]
                print("  alpha minus", a, k, stats["delta"], "95% interval", stats["ci"])
    return rank


if __name__ == "__main__":
    report()
