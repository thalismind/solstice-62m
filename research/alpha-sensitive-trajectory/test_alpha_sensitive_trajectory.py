"""CPU checks of the boundary score, schedule search and matched comparison."""

import csv
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alpha_sensitive_trajectory as run
from calibrate import Dense, band, schedules, score, recover
from review import ARMS, BASELINE, HERE, PROMPTS, measure, read, report


def test_exact_schedule_search():
    k = [0, 0, 0.04, -0.02, 0, 0, 0, 0, 0]
    d = [0, 0, 0, 0, 0.7, 0.2, 0.2, 0.2, 0]
    for n in range(5, 11):
        expected = []
        for mid in combinations(range(3, 8), n - 5):
            a = [0, 1, 2, *mid, 8, 9]
            if all(
                j - i == 1 or (sum(abs(x) for x in k[i:j]) <= 0.05 and sum(d[i:j]) <= 0.5) for i, j in zip(a, a[1:])
            ):
                expected.append(a)
        assert schedules(k, d, n) == expected
    assert not schedules([0] * 16, [0] * 16, 5)  # 2 -> 15 exceeds cap


def test_two_sided_boundary():
    a = torch.ones((1, 2, 5, 5))
    a[0, 1, 2, 2] = 0
    m = band(a)
    assert m.sum() == 9 and m[0, 1, 1:4, 1:4].all()


def test_only_boundary_alpha_scored():
    t = torch.linspace(1, 0, 7).tolist()[:-1]
    v = torch.ones((6, 1, 4, 2, 2))
    v[3, :, 0] = 100
    v[3, :, 3, 0, 0] = 3
    m = torch.zeros((6, 1, 2, 2), dtype=torch.bool)
    m[:, :, 1, 1] = True
    table = dict(kdt=[0] * 5, d=[0] * 5, anchors=[0, 1, 2, 4, 5])
    dense = Dense(t, v)
    assert score(dense, m, table) == 0
    m[:, :, 0, 0] = True
    assert abs(score(dense, m, table) - t[3] / 6) < 1e-7


def test_report_matches_controls():
    assert report() == 219
    assert len(set(run.CALIBRATION)) == 32 and len(set(PROMPTS)) == 16
    assert set(run.CALIBRATION).isdisjoint(PROMPTS)
    calls = read(HERE / "calls.json")
    assert [{k: v for k, v in r.items() if k != "rows"} for r in calls if r["arm"] != "alpha"] == read(
        BASELINE / "calls.json"
    )
    with (BASELINE / "sprites.csv").open() as f:
        controls = {(r["seed"], r["arm"], r["prompt"]): r for r in csv.DictReader(f)}
    with (HERE / "sprites.csv").open() as f:
        for r in csv.DictReader(f):
            if r["arm"] == "alpha":
                continue
            previous = controls.pop((r["seed"], r["arm"], r["prompt"]))
            for field, key in [
                ("rgb", "rgb_mae"),
                ("xor", "alpha_xor"),
                ("mse", "mse"),
                ("blank", "blank"),
                ("isolated", "isolated"),
            ]:
                assert float(r[field]) == float(previous[key])
    assert not controls


def test_contour_and_detached_loss():
    image = np.zeros((7, 7, 4), np.uint8)
    image[:3, :3, 3] = 255
    ref = image.copy()
    ref[6, 5:, 3] = 255
    m = measure(ref, image)
    assert (m["f1"], m["thin"], m["lost"], m["xor"]) == (16 / 18, 1, 1, 2)
    image[6, 6, 3] = 255
    m = measure(ref, image)
    assert (m["isolated"], m["lost"]) == (1, 0)


def test_packs_and_calls(monkeypatch):
    class Toy:
        guided, self_cond, device = True, False, "cpu"

        def call(self, x, t, *args):
            return torch.ones_like(x)

    class Encoder:
        def encode_many(self, prompts):
            return (torch.arange(len(prompts)),), ()

    monkeypatch.setattr(run, "stamp", lambda: 0)
    v, mask = recover(next(run.dense_packs(Toy(), Encoder())), run.TIMES)
    np.testing.assert_allclose(v, 1.0, atol=1e-4)
    assert mask.shape == (40, 16, 32, 32)
    for arm in ARMS:
        table = read((HERE if arm == "alpha" else BASELINE) / "table.json")
        noise, (raw, rgba), calls = run.draw(Toy(), (), (), 101, arm, table)
        assert len(calls["indices"]) == (40 if arm == "full" else 11)
        if arm == "alpha":
            assert calls["indices"] == [0, 1, 2, 9, 10, 11, 14, 20, 32, 38, 39]
        assert rgba.shape == (16, 32, 32, 4) and np.isfinite(raw).all()
        assert (noise == noise[0]).all()
