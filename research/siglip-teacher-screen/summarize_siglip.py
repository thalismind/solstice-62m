"""Rebuild the tables from the two score files without an encoder or image library."""

import argparse
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
PROBES = {
    "binding": "Swap colour blocks",
    "handle": "Remove door handle",
    "hat_band": "Remove wizard hat band",
    "arm": "Raise forearm",
    "outline": "Delete one contour pixel",
    "hole": "Delete one interior pixel",
    "mirror": "Mirror horizontally",
}


def read(path, keys):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len({tuple(r[k] for k in keys) for r in rows}):
        raise ValueError(f"Duplicate measurement in {path}")
    for row in rows:
        for key in row.keys() - set(keys):
            row[key] = float(row[key])
            if not isfinite(row[key]):
                raise ValueError(f"Non-finite {key} in {path}")
    return rows


def groups(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def wins(rows):
    count = sum(r["distance"] > max(r["background"], r["resize"]) for r in rows)
    return f"{count}/{len(rows)}"


def sensitivity(rows):
    affected = [r for r in rows if r["region"] == "affected"]
    by_edit = groups(affected, "edit")
    for edit, label in PROBES.items():
        sample = by_edit[edit,]
        values = [median(r[k] for r in sample) for k in ("distance", "background", "resize", "shift")]
        print("|", label, "|", " | ".join(f"{v:.3f}" for v in values), "|", wins(sample), "|")
    for keys in [("edit", "mode", "bg"), ("edit", "subject")]:
        print("\nEdit exceeds both controls by", *keys)
        for key, sample in sorted(groups(affected, *keys).items()):
            if key[0] in PROBES:
                print(*key, wins(sample))
    print("\nRegion medians")
    for key, sample in sorted(groups(rows, "edit", "region").items()):
        print(*key, f'{median(r["distance"] for r in sample):.5f}')


def matching(rows):
    for r in rows:
        if abs(r["positive"] - r["negative"] - r["margin"]) > 1e-10:
            raise ValueError("Inconsistent retrieval margin")
        r["task"] = "own" if r["subject"] == r["distractor"] else r["control"]
        r["same_fill"] = r["bg"] == r["negative_bg"]
    tasks = groups(rows, "task", "same_fill")
    for task, label in [
        ("original", "Original"),
        ("flat", "Flat silhouette"),
        ("permuted", "Fixed shuffle"),
        ("own", "Original vs its own shuffle"),
    ]:
        cells = []
        for same in (True, False):
            queries = groups(tasks[task, same], "subject", "mode", "bg")
            margins = [min(r["margin"] for r in q) for q in queries.values()]
            cells.append(f"{sum(m > 0 for m in margins)}/{len(margins)} ({median(margins):.3f})")
        print("|", label, "|", " | ".join(cells), "|")


def report(folder):
    distances = read(folder / "distances.csv", ("subject", "mode", "bg", "edit", "region"))
    pairs = read(
        folder / "retrieval.csv", ("subject", "control", "mode", "bg", "negative_bg", "negative_type", "distractor")
    )
    if len(distances) != 1820 or len(pairs) != 2240:
        raise ValueError("Expected the complete score files")
    print("Affected patches: edit | background | resize | shift | exceeds background and resize")
    sensitivity(distances)
    print("\nPositive margins (median minimum margin): query fill | opposite fill")
    matching(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT)
    report(parser.parse_args().folder)
