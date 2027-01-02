"""Synthetic equations, nulls and replay checks. Run from this directory."""

import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import maxfusion_variance as diag


class EquationTests(unittest.TestCase):
    def test_population_spread_not_variance_or_batch_normalization(self):
        pair = np.array([[[[1, 2]], [[3, 6]]], [[[3, 1]], [[-3, -1]]]])
        f = diag.measure(pair)
        assert_array_equal(f["mu"][:, 0], [[2, 4], [0, 0]])
        assert_array_equal(f["variance"][:, 0], [[1, 4], [9, 1]])
        assert_allclose(f["q"][:, 0], [[1 / 3, 2 / 3], [3 / 4, 1 / 4]])
        assert_allclose(f["cosine"], -1 / np.sqrt(5))  # uncentered
        swapped = diag.measure(pair[::-1])
        assert_array_equal(swapped["q"], f["q"][::-1])
        assert_array_equal(swapped["cosine"], f["cosine"])

    def test_zero_norm_vs_constant_nonzero_and_duplicate(self):
        pair = np.full((2, 384, 1, 2), 0.1)
        pair[:, :, 0, 0] = 0
        f = diag.measure(pair)
        self.assertTrue(np.isnan(f["q"]).all())
        self.assertTrue(np.isnan(f["cosine"][0, 0]))
        self.assertAlmostEqual(f["cosine"][0, 1], 1)
        pair[:, 0, 0, 1] = -1
        f = diag.measure(pair)
        assert_array_equal(f["q"][:, 0], [[0, 1], [0, 1]])
        f["effect"] = np.ones_like(f["q"])
        row = diag.record("duplicate", 8, 0, f, {})
        self.assertEqual((row["high_cosine"], row["undefined_cosine"], row["scored"]), (1, 1, 0))

    def test_only_distant_support_changes(self):
        pair = np.array([[[[2, 8]], [[-2, -8]]], [[[1, 9]], [[-1, -9]]]])
        before = diag.measure(pair)
        pair[0, :, 0, 1] = [98, -98]
        after = diag.measure(pair)
        assert_array_equal(before["sigma"][:, 0, 0], after["sigma"][:, 0, 0])
        self.assertGreater(diag.margin(before["q"])[0, 0], 0)
        self.assertLess(diag.margin(after["q"])[0, 0], 0)

    def test_invalid_traces_rejected(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                diag.measure(np.full((2, 4, 2, 2), bad))
        for shape in ((2, 0, 4, 4), (3, 4, 4, 4), (2, 4, 4)):
            with self.assertRaises(ValueError):
                diag.measure(np.zeros(shape))

    def test_small_gain_no_epsilon_or_artificial_winner(self):
        pair = np.arange(16.0).reshape(2, 4, 1, 2)
        original = diag.measure(pair)
        pair[0] *= 1e-30
        small = diag.measure(pair)
        for key in ("q", "cosine"):
            assert_allclose(small[key], original[key])
        assert_allclose(small["variance"][0], original["variance"][0] * 1e-60)


class FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.maps = diag.run()

    def test_all_links_calls_and_coverage(self):
        keys = {(r["case"], r["link"], r["channels"], r["call"], r["t"]) for r in self.rows}
        self.assertEqual(len(self.rows), 360)
        self.assertEqual(
            keys,
            {
                (case, f"link_{n}", c, k, (20 - k) / 20)
                for case in diag.CASES
                for n, c in [(32, 128), (16, 384), (8, 384)]
                for k in range(20)
            },
        )
        for r in self.rows:
            self.assertEqual(r["cells"], r["undefined_cosine"] + r["high_cosine"] + r["low_cosine"])
            self.assertEqual(r["low_cosine"], r["undefined_q_low"] + r["unresolved_effect"] + r["scored"])
            self.assertEqual(r["scored"], r["q_a"] + r["q_b"] + r["q_ties"])
            for branch in "ab":
                if not r[f"{branch}_zero_S"]:
                    self.assertAlmostEqual(r[f"{branch}_q_sum"], 1)

    def test_timing_mixed_support_and_effects(self):
        for r in self.rows:
            if r["case"] not in ("moving", "nuisance"):
                continue
            moving = r["case"] == "moving"
            mixed = r["link"] == "link_8" and r["call"] % 2 == 1
            self.assertEqual(r["unresolved_effect"], 16 if mixed else 0)
            self.assertEqual(r["scored"], r["cells"] - r["unresolved_effect"])
            self.assertEqual(r["q_balanced"], 1 if moving else 0)
            self.assertEqual(r["q_regret"], 0 if moving else 2)
            self.assertEqual(r["shifted_accuracy"], 0 if moving else 1)
            self.assertEqual(r["average_accuracy"], 0.5)
            if moving:
                self.assertEqual(r["a_enrichment"], 0.1875 if mixed else 0.25)
        self.assertEqual(self.maps["moving_8_support"][1, 0, 0, 0], 0.5)

    def test_gain_preserves_q_but_changes_known_effect(self):
        for n in diag.LINKS:
            for key in ("q", "cosine"):
                assert_array_equal(self.maps[f"moving_{n}_{key}"], self.maps[f"rescaled_{n}_{key}"])
            base, scaled = self.maps[f"moving_{n}_effect"], self.maps[f"rescaled_{n}_effect"]
            assert_array_equal(base[:, 0] / 8, scaled[:, 0])
            assert_array_equal(base[:, 1], scaled[:, 1])
            self.assertTrue(np.all(scaled[:, 0] < scaled[:, 1]))
        for r in self.rows:
            if r["case"] == "rescaled":
                self.assertEqual((r["q_accuracy"], r["raw_accuracy"], r["q_balanced"]), (0.5, 1, None))

    def test_nuisance_preserves_effect_but_reverses_spread_ranking(self):
        for n in diag.LINKS:
            assert_array_equal(self.maps[f"moving_{n}_effect"], self.maps[f"nuisance_{n}_effect"])
        for r in self.rows:
            if r["case"] == "nuisance":
                for name in ("q", "raw", "rms"):
                    self.assertEqual(r[f"{name}_accuracy"], 0)

    def test_reversal_ties_abstentions(self):
        for r in self.rows:
            if r["case"] == "reversal":
                self.assertEqual((r["a_S"], r["b_S"], r["scored"], r["raw_q_flips"]), (100, 10, 2, 1))
                self.assertEqual((r["q_accuracy"], r["raw_accuracy"]), (0.5, 1))
            elif r["case"] == "flat":
                self.assertEqual(r["q_ties"], r["cells"])
                self.assertTrue(r["a_flat"] and r["b_flat"])
                self.assertEqual((r["q_accuracy"], r["q_regret"]), (0.5, 1))
            elif r["case"] == "degenerate":
                self.assertTrue(r["a_zero_S"] and r["undefined_cosine"] and r["undefined_q_low"])
                self.assertEqual((r["scored"], r["a_q_sum"], r["q_accuracy"]), (0, None, None))
        assert_allclose(self.maps["reversal_32_q"][0, :, 0, 0], [0.02, 0.1])

    def test_results_table(self):
        table = (diag.HERE / "README.md").read_text(encoding="utf-8")
        self.assertIn("\n".join(diag.summary(self.rows)), table)

    def test_saved_outputs_replay(self):
        with np.load(diag.HERE / "fields.npz", allow_pickle=False) as saved:
            self.assertEqual(set(saved.files), set(self.maps))
            for name, value in self.maps.items():
                assert_allclose(saved[name], value, rtol=1e-3, equal_nan=True)
        with (diag.HERE / "diagnostic.csv").open(newline="") as source:
            for actual, expected in zip(csv.DictReader(source), self.rows, strict=True):
                self.assertEqual(actual.keys(), expected.keys())
                for key, value in expected.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(float(actual[key]), value, delta=1e-3)
                    else:
                        self.assertEqual(actual[key], "" if value is None else str(value))


if __name__ == "__main__":
    unittest.main()
