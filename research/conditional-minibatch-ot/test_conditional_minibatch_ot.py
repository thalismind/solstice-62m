"""CPU checks; no training code or weights."""

import json
import unittest
from fractions import Fraction as F
from itertools import product
from math import fsum
from pathlib import Path
from statistics import NormalDist

import conditional_minibatch_ot as ot


class ConditionalMinibatchOT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ot.results()
        cls.layouts = cls.data["layouts"]

    def test_saved_results(self):
        path = Path(__file__).with_name("results.json")
        self.assertEqual(self.data, json.loads(path.read_bytes()))

    def test_rank_masses(self):
        # In n draws, P(min=+1) = (1/3)^n; a given atom appears n/3 times in expectation.
        for n in (1, 2, 4, 8):
            ranks = ot.sorted_counts(n)
            self.assertEqual(ranks[0][2], 3 ** (8 - n))
            self.assertEqual(ranks[0][0], (3**n - 2**n) * 3 ** (8 - n))
            self.assertEqual(ranks, [h[::-1] for h in ranks[::-1]])
            self.assertEqual([sum(col) for col in zip(*ranks)], [n * 2187] * 3)
            for hist in ranks:
                self.assertEqual(sum(hist), 6561)

    def test_feasible_sets_and_local_pools(self):
        for name, arms in self.layouts.items():
            batches = self.data["batches"][name].split("/")
            self.assertEqual(sorted("".join(batches)), list("01234567"))
            costs = [F(arms[k]["cost"]) for k in ("global", "coarse", "exact", "independent")]
            self.assertEqual(costs, sorted(costs))
            self.assertEqual(costs[-1], F(65, 3))
            for key, arm in arms.items():
                self.assertEqual(arm["pooled_tv"], "0")
                for batch in batches:
                    for group in ot.groups(list(map(int, batch)), ot.KEYS[key]).values():
                        self.assertEqual(ot.distribution(arm["row_counts"], group), [F(1, 3)] * 3)
            self.assertEqual(arms["exact"]["max_exact_in_batch_tv"], "0")

    def test_zero_means_but_wrong_distributions(self):
        mixed = self.layouts["mixed"]
        self.assertEqual(mixed["global"]["exact_tv"], "2048/6561")
        self.assertEqual(mixed["coarse"]["exact_tv"], "4/27")
        for i in range(4):
            expected = (11, 5, 11) if i < 2 else (7, 13, 7)
            self.assertEqual(ot.distribution(mixed["coarse"]["row_counts"], [i, i + 4]), [F(k, 27) for k in expected])
        self.assertEqual(mixed["exact"]["cost"], "179/9")
        self.assertNotEqual(mixed["exact"]["row_counts"][0], mixed["exact"]["row_counts"][4])
        self.assertEqual(self.layouts["exact_pairs"]["global"], mixed["exact"])

    def test_cancellation_and_singletons(self):
        unique = self.layouts["one_per_exact"]
        self.assertEqual(unique["exact"], unique["independent"])
        coarse = unique["coarse"]
        self.assertEqual(coarse["exact_tv"], "0")
        self.assertEqual(coarse["max_exact_in_batch_tv"], "2/9")
        for i, expected in [(0, (5, 3, 1)), (4, (1, 3, 5))]:
            self.assertEqual(ot.distribution(coarse["row_counts"], [i]), [F(k, 9) for k in expected])
        for arm in self.layouts["singletons"].values():
            self.assertEqual(arm, unique["independent"])

    def test_replacement_is_not_a_permutation(self):
        for n in (2, 3, 4):
            missing = sum(n - len(set(ids)) for ids in product(range(n), repeat=n))
            self.assertEqual(F(missing, n * n**n), F(n - 1, n) ** n)

    def test_gaussian_pair(self):
        # Integrate each order density in z, separately from the CDF calculation.
        normal = NormalDist()
        half = F(1, 2)
        low, high = ot.gaussian_pair_cdfs(half)
        self.assertEqual((low, high), (F(3, 4), F(1, 4)))
        for i in range(17):
            u = F(i, 16)
            self.assertEqual(sum(ot.gaussian_pair_cdfs(u)) / 2, u)
        step = 1 / 1024
        points = ((j + 0.5) * step for j in range(-8192, 8192))
        grid = [(normal.cdf(z), normal.pdf(z)) for z in points]
        cases = [(low, -2, lambda u: 1 - u), (high, 1, lambda u: u)]
        for rank, (cdf, offset, other) in enumerate(cases):
            below = fsum(2 * other(u) * f for u, f in grid if u < 0.5) * step
            tv = fsum(abs(2 * other(u) - 1) * f for u, f in grid) * step / 2
            self.assertAlmostEqual(below, float(cdf), places=6)
            self.assertAlmostEqual(tv, 0.25, places=6)
            # Push an independent start through the increasing transport at T(0).
            mass = fsum(f for u, f in grid if offset + ot.gaussian_pair_cdfs(u)[rank] <= offset + cdf)
            self.assertAlmostEqual(mass * step, 0.5, places=6)
