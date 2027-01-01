"""Verify actual projection, local window and CFG work; aggregate dense drift separately."""

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def interval(k, n):
    z = 1.96
    a = k + z * z / 2
    b = z * math.sqrt(k * (1 - k / n) + z * z / 4)
    return tuple(round((a + s * b) / (n + z * z), 3) for s in (-1, 1))


def summarize(folder=ROOT):
    t = json.loads((folder / "timing.json").read_text())
    inputs = json.loads((ROOT / "inputs.json").read_text())
    print("oracle medians", {k: st.median(v) for k, v in t["profile"]["seconds"].items()})
    if folder == ROOT:
        assert t["confirm"]["ops"]["aten::_scaled_dot_product_flash_attention"] == 38
        assert t["confirm"]["ops"]["aten::_scaled_dot_product_efficient_attention"] == 38
    assert t["profile"]["proceed"] or t["confirm"]["proceed"]
    metrics, drift = rows(folder / "metrics.csv"), rows(folder / "drift.csv")
    # The visual labels apply only to the published sheets.
    marks = rows(folder / "binding.csv") if folder == ROOT else None
    if marks is not None:
        assert [int(row["seed"]) for row in marks] == [171, 172]
    assert len(metrics) == 128 and len(drift) == 2040
    for mode, full, local in [("dense", 532, 0), ("ast", 266, 0), ("asc", 304, 0), ("wa", 434, 196)]:
        elapsed = []
        for seed in (171, 172):
            r = t["runs"][f"{seed}-{mode}"]
            assert r["start"] == inputs["starts"][str(seed)]
            assert r["calls"] == [[i, b] for i in range(8) for b in ("c" if i < 2 else "cu")]
            assert r["counts"]["sites"] == 532 and r["counts"]["full"] == full and r["counts"].get("local", 0) == local
            elapsed.append(r["seconds"])
        subset = [r for r in metrics if r["method"] == mode]
        assert len(subset) == 32 and not any(int(r["blank"]) for r in subset)
        print(
            mode,
            elapsed,
            st.mean(elapsed),
            "MSE XOR RGB",
            [st.mean(float(r[key]) for r in subset) for key in ("mse", "xor", "rgb_mae")],
        )
        if marks is not None:
            assert all(len(r[mode]) == 8 and set(r[mode]) <= {"0", "1"} for r in marks)
            k = sum(r[mode].count("1") for r in marks)
            print("binding", k, "/16", interval(k, 16))
    for mode in ("ast", "asc", "window", "wa"):
        subset = [r for r in drift if r["method"] == mode]
        assert len(subset) == dict(ast=912, asc=456, window=336, wa=336)[mode]
        for group in ("all", "enc", "core", "dec", "pixel"):
            take = [r for r in subset if group == "all" or r["module"].split(".")[0] == group]
            if take:
                print(
                    mode,
                    group,
                    len(take),
                    "relative L2, cosine",
                    *(round(st.mean(float(r[k]) for r in take), 5) for k in ("rel_l2", "cosine")),
                )
        print(
            "relative L2 by step",
            {
                i: round(st.mean(float(r["rel_l2"]) for r in subset if int(r["step"]) == i), 4)
                for i in range(2 if mode == "asc" else 1, 8)
            },
        )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
