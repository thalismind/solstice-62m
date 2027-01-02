"""Verify the material-specific adjacency page using only its saved CPU measurements."""

import csv
import math
import unittest

from material_adjacency import EPS, HERE, analyse, load


class TestMaterialSpecificAdjacency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.details, cls.counts = analyse()
        cls.rows = {(r["palette"], r["gap"], r["edit"], r["grouping"]): r for r in cls.details}

    def test_saved_tables(self):
        self.assertEqual(len(self.rows), 48 * 7)
        self.assertEqual(len(self.counts), 288)
        for filename, actual in [("sides.csv", self.details), ("comparisons.csv", self.counts)]:
            with (HERE / filename).open(newline="") as f:
                saved = list(csv.DictReader(f))
            self.assertEqual(len(actual), len(saved))
            for row, expected in zip(actual, saved):
                self.assertEqual(row.keys(), expected.keys())
                for key, value in row.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(value, float(expected[key]), delta=1e-3)
                    else:
                        self.assertEqual("" if value is None else str(value), expected[key])

    def test_cross_boundary_spill(self):
        for name, counts in [
            ("B", (0, 0)),
            ("global", (13, 7)),
            ("connected", (13, 0)),
            ("edge_only", (7, 7)),
            ("panels", (0, 0)),
        ]:
            for gap, expected in enumerate(counts):
                rows = [r for r in self.details if r["gap"] == gap and r["grouping"] == name]
                right = [r["spill_R"] for r in rows if r["edit"] not in ("together", "opposed")]
                self.assertEqual(len(right), 16)
                self.assertEqual(sum(x > EPS for x in right), expected)
                if name in ("B", "panels"):
                    self.assertEqual(max(right), 0)
                for r in rows:
                    if r["edit"] in ("together", "opposed"):
                        self.assertIsNone(r["spill_R"])
                        self.assertIsNone(r["spill_L"])
                    else:
                        self.assertAlmostEqual(r["spill"], r["spill_L"] + r["spill_R"])

    def test_stripe_and_pixel_tradeoff(self):
        edge = self.rows["middle", 0, "stripe", "edge_only"]
        pooled = self.rows["middle", 0, "stripe", "global"]
        self.assertAlmostEqual(edge["spill_R"], 0.3940, delta=1e-3)
        common_right = edge["spill_R"] * (edge["contact_factor"] * edge["norm"] / edge["common_norm"]) ** 2
        self.assertAlmostEqual(common_right, pooled["spill_R"])
        for edit, sign in [("pixel", 1), ("stripe", -1)]:
            split = self.rows["middle", 0, edit, "panels"]
            pooled = self.rows["middle", 0, edit, "global"]
            self.assertLess(split["spill_R"], pooled["spill_R"])
            self.assertGreater(sign * (split["spill"] - pooled["spill"]), 0)

    def test_fixed_norm_ceiling(self):
        for (palette, gap, edit), arms in load():
            cosine = float(arms["B"]["cosine"])
            uniform = edit == "pixel" or (edit == "seam" and gap == 1)
            self.assertEqual(abs(1 - cosine) < EPS, uniform)
            for name in arms:
                r = self.rows[palette, gap, edit, name]
                for prefix in ["", "common_"]:
                    matched = r[prefix + "matched"]
                    bound = math.sqrt(1 - r[prefix + "spill"]) / cosine
                    self.assertLessEqual(matched, bound + EPS)
                    self.assertLessEqual(matched, 1 + EPS)

    def test_opposition_and_wrong_split(self):
        pooled = self.rows["repeated", 0, "opposed", "connected"]
        split = self.rows["repeated", 0, "opposed", "panels"]
        self.assertTrue(0 < pooled["raw_R"] < 1 < pooled["raw"])
        self.assertAlmostEqual(split["matched"], 0.679, delta=1e-3)
        for side in ("L", "R"):
            self.assertLess(split["matched_" + side], pooled["matched_" + side])
        wrong = next(
            r
            for r in self.counts
            if r["metric"] == "common_matched"
            and r["geometry"] == "all"
            and r["grouping"] == "panels"
            and r["reference"] == "global"
        )
        self.assertEqual((wrong["win"], wrong["tie"], wrong["loss"]), (16, 22, 10))


if __name__ == "__main__":
    unittest.main()
