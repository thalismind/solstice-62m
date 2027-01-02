"""Compare gradient directions using only saved synthetic scalars."""

import csv
import hashlib
import io
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
EPS = 1e-10
PALETTES = ("repeated", "middle", "continuous", "flat")
EDITS = dict(pixel=1, stripe=32, seam=8, together=64, opposed=64, panel=64)
GROUPS = ("B", "global", "connected", "horizontal", "panels", "shifted", "edge_only")


def load():
    pin = "cddc23af19d7069efe9338e09c2820fa34fb6c643385373fb3456676770435af"
    data = (HERE / "gradients.csv").read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("wrong saved gradient CSV")
    cases = defaultdict(dict)
    digests = {}
    for row in csv.DictReader(io.StringIO(data.decode())):
        key = row["palette"], int(row["gap"]), row["edit"]
        arm = row.pop("truth"), row.pop("arm")
        assert arm not in cases[key]
        assert digests.setdefault(key, row["sha256"]) == row["sha256"]
        assert int(row["changed"]) == EDITS[key[2]]
        cases[key][arm] = row
    assert set(cases) == set(product(PALETTES, (0, 1), EDITS))
    assert len(set(digests.values())) == 48
    for key, rows in cases.items():
        palette, gap, edit = key
        assert len(rows) == 16
        unique = {}
        for truth, arm in rows:
            assert truth in ("same", "distinct")
            name = {
                "material": "panels" if truth == "distinct" else "global",
                "wrong": "global" if truth == "distinct" else "panels",
            }.get(arm, arm)
            assert arm != "panels" and name in GROUPS
            row = rows[truth, arm]
            assert row["grouping"] == name and unique.setdefault(name, row) == row
        assert set(unique) == set(GROUPS)
        equivalent = unique["panels" if gap else "global"]
        assert all(
            v == equivalent[k]
            for k, v in unique["connected"].items()
            if k != "grouping"
        )
        within = 16 if palette == "flat" else 32
        common = within + 8 * (1 - gap)
        for name, row in unique.items():
            contacts = {"B": 0, "panels": within, "edge_only": within}.get(name, common)
            assert int(row["contacts"]) == contacts
            assert bool(row["gain_right"]) == (edit in ("opposed", "together"))
            assert row["B"] == unique["B"]["B"]
        yield key, unique


def measure(row, baseline_cosine, common):
    """Units are relative to B. Interpolate B+kA before matching the total norm."""
    gain = float(row["gain"])
    left = float(row["gain_left"])
    right = float(row["gain_right"]) if row["gain_right"] else None
    assert math.isclose(
        gain, left if right is None else (left + right) / 2, abs_tol=EPS
    )
    norm = gain * baseline_cosine / float(row["cosine"])
    ratio = float(row["aux_norm_ratio"])
    if ratio > EPS:
        assert math.isclose(
            gain - 1, ratio * float(row["aux_cosine"]) / baseline_cosine, abs_tol=EPS
        )
    assert abs(1 - ratio) - EPS <= norm <= 1 + ratio + EPS
    spill = float(row["unchanged"])
    far = float(row["right_energy"]) if right is None else None
    assert 0 <= spill <= 1 and (far is None or 0 <= far <= spill + EPS)
    # B has zero support off the edit. The squared spill scales exactly as k².
    spill_energy = spill * norm**2
    assert spill_energy <= ratio**2 + EPS
    k = int(row["contacts"]) / common
    common_gain = 1 + k * (gain - 1)
    assert abs(common_gain - float(row["gain_common"])) < EPS
    # Expand ||B+kA||²; eliminate B·A using ||B+A||².
    common_norm = math.sqrt(1 + k * (norm**2 - 1) + k * (k - 1) * ratio**2)
    common_spill = k**2 * spill_energy / common_norm**2
    assert 0 <= common_spill <= 1 + EPS
    return dict(
        norm=norm,
        aux_norm=ratio,
        raw=gain,
        raw_L=left,
        raw_R=right,
        matched=gain / norm,
        matched_L=left / norm,
        matched_R=None if right is None else right / norm,
        spill=spill,
        spill_L=None if far is None else max(0, spill - far),
        spill_R=far,
        aux_spill=spill_energy / ratio**2 if ratio > EPS else None,
        contact_factor=k,
        common_norm=common_norm,
        common=common_gain,
        common_L=1 + k * (left - 1),
        common_R=None if right is None else 1 + k * (right - 1),
        common_matched=common_gain / common_norm,
        common_matched_L=(1 + k * (left - 1)) / common_norm,
        common_matched_R=None if right is None else (1 + k * (right - 1)) / common_norm,
        common_spill=common_spill,
    )


def compare(a, b, metric):
    """Paired counts. Strictly better on all edited sides is stronger than total gain."""
    sides = [s for s in ("_L", "_R") if a[metric + s] is not None]
    d = a[metric] - b[metric]
    differences = [a[metric + s] - b[metric + s] for s in sides]
    spill = "common_spill" if metric.startswith("common") else "spill"
    less = a[spill] < b[spill] - EPS
    more = a[spill] > b[spill] + EPS
    both = min(differences) > EPS
    return dict(
        win=d > EPS,
        tie=abs(d) <= EPS,
        loss=d < -EPS,
        left_win=differences[0] > EPS,
        right_edited=len(sides) == 2,
        right_win=len(sides) == 2 and differences[1] > EPS,
        all_sides_win=both,
        win_hides_loss=d > EPS and min(differences) < -EPS,
        less_spill=less,
        more_spill=more,
        win_more_spill=d > EPS and more,
        all_win_no_extra_spill=both and not more,
    )


def analyse():
    details = []
    counts = defaultdict(lambda: defaultdict(int))
    for (palette, gap, edit), rows in load():
        values = {
            name: measure(
                rows[name], float(rows["B"]["cosine"]), int(rows["global"]["contacts"])
            )
            for name in GROUPS
        }
        for name, a in values.items():
            details.append(
                dict(
                    palette=palette,
                    gap=gap,
                    edit=edit,
                    sha256=rows[name]["sha256"],
                    grouping=name,
                    **a,
                )
            )
            for ref in ("B", "connected", "global", "panels"):
                if ref == name:
                    continue
                for metric in ("raw", "common", "matched", "common_matched"):
                    paired = compare(a, values[ref], metric)
                    for geometry in ("all", "gap" if gap else "touch"):
                        c = counts[name, ref, metric, geometry]
                        c["n"] += 1
                        for field, flag in paired.items():
                            c[field] += flag
                        c["beats_B_and_connected"] += (
                            a[metric] > max(1, values["connected"][metric]) + EPS
                        )
    summary = [
        dict(grouping=name, reference=ref, metric=metric, geometry=geometry, **c)
        for (name, ref, metric, geometry), c in counts.items()
    ]
    return details, summary


def run(out):
    if not __debug__:
        raise RuntimeError("checks require assertions")
    results = Path(out)
    details, summary = analyse()
    results.mkdir()
    for name, records in [("sides", details), ("comparisons", summary)]:
        with (results / f"{name}.csv").open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        print(name, len(records), "rows")
    print("Verified 768 saved rows, 48 paired inputs, 7 groupings including B.")


if __name__ == "__main__":
    run(sys.argv[1])
