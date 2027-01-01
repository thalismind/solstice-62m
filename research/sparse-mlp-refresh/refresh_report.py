"""Audit a complete sparse refresh run and draw its comparison sheets."""

import argparse
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import json
import numpy as np

PAGE = Path(__file__).resolve().parent


def edge(a):
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(a, 1, mode="edge"), (3, 3))
    return a & ~windows.all((-1, -2))


def metrics(x, ref):
    a, b = x[3] > 0, ref[3] > 0
    u, v = edge(a), edge(b)
    den = u.sum() + v.sum()

    def rgb(y):
        return np.rint((np.clip(y[:3], -1, 1) + 1) * 127.5)[:, a & b]

    return dict(
        mse=float(np.square(x.astype(float) - ref).mean()),
        xor=int((a ^ b).sum()),
        f1=float(2 * (u & v).sum() / den) if den else 1.0,
        mae=float(np.abs(rgb(x) - rgb(ref)).mean(dtype=float)) if (a & b).any() else None,
    )


def check_schedule(data, profile):
    assert data["k"] == 168 and data["steps"] == list(range(2, 39, 2))
    assert data["times"] == np.linspace(1, 0, 41, dtype=np.float32).tolist() or np.allclose(
        data["times"], np.linspace(1, 0, 41)
    )
    assert data["times"][-1] == 0 and data["times"][0] == 1
    assert data["captures"] == [
        [role, [16 * (168 if role == "sparse" else 256)] * 12] for role in ("dense", "sparse") for _ in range(3)
    ]
    assert profile["proceed"] and data["packed"] == 523 and data["row_calls"] == 8158
    assert profile["graph16"] == {k: float(np.median(v["graph"])) for k, v in profile["ms"]["16"]["mlp"].items()}
    costs = profile["graph16"]
    assert 12 * (costs["dense"] - costs["sparse"]) > costs["select"]
    rows = data["rows"]
    assert len(rows) == 15
    for seed in range(210, 215):
        runs = {r["arm"]: r for r in rows if r["seed"] == seed}
        assert set(runs) == {"plain", "protect", "full"}
        n = 3 if seed == 210 else 40
        assert runs["full"]["roles"] == ["full"] * n
        assert not runs["full"]["skipped"] and runs["plain"]["roles"] == runs["protect"]["roles"]
        steps = [j for j in data["steps"] if j < n]
        r = runs["protect"]
        assert r["roles"] == ["sparse" if j in steps else "dense" if j + 1 in steps else "full" for j in range(n)]
        assert r["skipped"] == runs["plain"]["skipped"] == len(steps) * 16 * 88 * 12


def measure(root, data):
    prompts = json.loads((PAGE / "prompts.json").read_text())
    cases, noise = [], set()
    for seed in range(210, 215):
        runs = {r["arm"]: r for r in data["rows"] if r["seed"] == seed}
        n = 3 if seed == 210 else 40
        base = load(root / runs["full"]["file"])
        assert np.all(base["initial"] == base["initial"][0]) and np.isfinite(base["x"]).all()
        noise.add(base["initial"][0].tobytes())
        for arm in ("plain", "protect"):
            r = runs[arm]
            z = load(root / r["file"])
            assert np.array_equal(base["initial"], z["initial"]) and np.isfinite(z["x"]).all()
            steps = [j for j in data["steps"] if j < n]
            marks = z["marks"]
            ids = z["ids"]
            assert marks.shape == (len(steps), 16, 256) and ids.shape == (len(steps), 16, 168)
            for i, j in enumerate(steps):
                rank = (np.arange(256) * 97 + 37 * (j // 2)) % 256 + marks[i].astype(int) * int(arm == "protect") * 256
                expected = np.argsort(rank, axis=1)[:, -168:]
                assert np.array_equal(np.sort(expected, 1), np.sort(ids[i], 1))
            hits = np.take_along_axis(marks, ids, axis=2).sum((0, 2))
            total = marks.sum((0, 2))
            if arm == "protect":
                assert np.array_equal(hits, total)
            for k, p in enumerate(prompts):
                cases.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        prompt=p,
                        hits=int(hits[k]),
                        marked=int(total[k]),
                        **metrics(z["x"][k], base["x"][k]),
                    )
                )
    assert len(noise) == 5
    return cases


def summarize(cases, rows):
    records = {}
    for tag in ("probe", "final"):
        records[tag] = {}
        for arm in ("plain", "protect"):
            c = [v for v in cases if v["arm"] == arm and (v["seed"] == 210) == (tag == "probe")]
            s = {k: float(np.mean([v[k] for v in c if v[k] is not None])) for k in ("xor", "mse", "mae", "f1")}
            s.update(
                n=len(c),
                empty=sum(v["mae"] is None for v in c),
                same=sum(v["xor"] == 0 for v in c),
                hits=sum(v["hits"] for v in c),
                marked=sum(v["marked"] for v in c),
            )
            records[tag][arm] = s
    records["per_seed"] = {
        str(j): {
            a: float(np.mean([v["xor"] for v in cases if v["arm"] == a and v["seed"] == j]))
            for a in ("plain", "protect")
        }
        for j in range(211, 215)
    }
    records["median_s"] = {
        a: float(np.median([v["seconds"] for v in rows if v["seed"] != 210 and v["arm"] == a]))
        for a in ("full", "plain", "protect")
    }
    return records


def load(path):
    with np.load(path) as data:
        return dict(data)


def sheet(groups, name):
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    page = Image.new("RGB", (190 + len(groups[0][1]) * 96, len(groups) * 98), "#222537")
    for i, (label, arr) in enumerate(groups):
        ImageDraw.Draw(page).text((5, 98 * i + 36), label, font=font, fill="white")
        for j, x in enumerate(arr):
            im = Image.fromarray(np.rint((x[:3].clip(-1, 1) + 1) * 127.5).astype("uint8").transpose(1, 2, 0))
            bg = Image.new("RGB", (32, 32), "#9899a5")
            bg.paste(im, mask=Image.fromarray(x[3] > 0))
            page.paste(bg.resize((96, 96), Image.Resampling.NEAREST), (190 + 96 * j, 98 * i))
    page.save(name)


def report(root, out):
    data = json.loads((root / "manifest.json").read_text())
    profile = json.loads((root / "profile.json").read_text())
    check_schedule(data, profile)
    cases = measure(root, data)
    records = summarize(cases, data["rows"])
    out.mkdir(parents=True)
    for fname, obj in [("cases", cases), ("summary", records)]:
        (out / (fname + ".json")).write_text(json.dumps(obj, indent=2, allow_nan=False))
    for seed in range(211, 215):
        sheet(
            [(f"{seed} {arm}", load(root / f"{seed}-{arm}.npz")["x"]) for arm in ("full", "protect", "plain")],
            out / f"{seed}.png",
        )
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report(args.raw, args.out)
