"""Synthetic output steps; no trainer, model, or previous gradient grid needed."""

import csv
from collections import Counter
from decimal import Decimal as D
from itertools import product
from pathlib import Path

import palette_margin_step as pm


def test_strict_starts_and_paired_fixes():
    rows = pm.counts()
    with Path(__file__).with_name("finite_steps.csv").open() as f:
        saved = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert saved == [dict(inverse_h=n, **row) for n, row in rows.items()]
    total = Counter()
    for row in rows.values():
        assert (row["start_T"], row["start_wrong"], row["start_tie"]) == (112, 116, 28)
        assert row["M_fix"] == row["both_fix"] + row["M_only"]
        assert row["matched_fix"] == row["both_fix"] + row["matched_only"] + row["matched_fix_M_tie"]
        total.update(row)
    assert (total["M_evict"], total["short_improving_evictions"]) == (314, 245)
    assert (total["both_fix"], total["M_only"], total["matched_only"], total["matched_fix_M_tie"]) == (96, 40, 332, 4)
    for arm, fixes in [("matched", 432), ("RGB", 445), ("P", 0)]:
        assert total[arm + "_evict"] == 0 and total[arm + "_fix"] == fixes


def test_matched_direction_and_length():
    for x, r, w in product(pm.XS, pm.RS, pm.WEIGHTS.values()):
        e = pm.error(x, r)
        f = pm.directions(e, w)
        scale = (pm.squared(f["M"]) / pm.squared(e)).sqrt()
        for u, v in zip(e, f["matched"]):
            assert abs(u * scale - v) < D("1e-20")


def test_interior_crossing_and_correction():
    e = pm.error(3.96875, 1)
    f = pm.directions(e, D(1))
    assert f["M"] == (e[0] - 128, e[1] + 128, e[2])
    m, control = (pm.step(e, f[k], 2048) for k in ("M", "matched"))
    assert pm.squared(f["M"]) * 100**2 < 2048**2 * pm.squared(e)
    assert pm.squared(control) < pm.squared(m) < pm.squared(e)
    assert control[0] < e[0] < 4 < m[0]
    assert [pm.nearest(p) for p in (e, m, control)] == ["T", "a", "T"]

    e = pm.error(0, 10)
    f = pm.directions(e, D(1))
    assert pm.nearest(e) == "b"
    assert pm.nearest(pm.step(e, f["M"], 256)) == "T"
    assert pm.nearest(pm.step(e, f["matched"], 256)) == "b"
