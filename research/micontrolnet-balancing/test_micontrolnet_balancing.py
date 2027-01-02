"""CPU checks for the printed rule, explicit variants and silent-map examples."""

import unittest
from fractions import Fraction as F
from pathlib import Path
from statistics import mean as average

import micontrolnet_balancing as mi

A = (1, 0)
ZERO = (0, 0)


class FeatureBalance(unittest.TestCase):
    def test_eq8_to_eq12_orientation(self):
        b = (0, 2)
        for weight, u, length2, injection in (
            (mi.printed, F(4, 5), F(13, 5), (1, 8)),
            (mi.minimum_norm, F(1, 5), F(4, 5), (1, F(1, 2))),
        ):
            c = mi.combine(A, b, weight)
            self.assertEqual(weight(A, b), u)
            self.assertEqual(c, (1 - u, 2 * u))
            self.assertEqual(mi.combine(b, A, weight), c)
            self.assertEqual(mi.dot(c, c), length2)
            self.assertEqual(mi.inject(A, b, weight), injection)

    def test_alignment_is_separate(self):
        b = (-2, 1)
        c = mi.combine(A, b)
        m = mi.combine(A, b, mi.minimum_norm)
        self.assertEqual(mi.dot(c, A), F(-11, 10))
        self.assertEqual((mi.dot(m, A), mi.dot(m, b)), (F(1, 10),) * 2)
        self.assertEqual(mi.combine(A, (-1, 0)), ZERO)
        self.assertEqual(mi.combine(A, (-2, 0)), (-1, 0))
        self.assertEqual(mi.combine(A, (-2, 0), mi.minimum_norm), ZERO)
        tiny = (F(-1, 100), F(1, 100))
        self.assertEqual(mi.dot(mi.inject(A, tiny, mi.minimum_norm), tiny), F(-3, 500))

    def test_ties_and_saturation_convention(self):
        for a in (ZERO, A):
            for op in (mi.combine, mi.inject):
                with self.assertRaises(ZeroDivisionError):
                    op(a, a)
        for h in (F(1, 10), F(1, 10**9)):
            self.assertEqual(mi.inject(A, (1 - h, 0)), A)
            self.assertEqual(mi.inject(A, (1 + h, 0)), (21 + 20 * h, 0))
        self.assertEqual(mi.gain(F(20, 21)), 20)
        self.assertEqual(mi.inject(ZERO, A), (20, 0))

    def test_zero_link_slope(self):
        self.assertEqual(mi.combine(A, ZERO), A)
        self.assertEqual(mi.combine(A, ZERO, mi.minimum_norm), ZERO)
        self.assertEqual(mi.inject(A, ZERO), A)
        for h in (F(1, 10), F(1, 1000)):
            plus, minus = (h, 0), (-h, 0)
            self.assertEqual(mi.inject(A, plus), A)
            self.assertEqual(mi.inject(A, minus), (1 - h * h, 0))
            self.assertEqual(mi.inject(A, (0, h)), (1, h**3))
            for op, slope in ((mi.inject, h / 2), (mi.add, 1)):
                self.assertEqual((op(A, plus)[0] - op(A, minus)[0]) / (2 * h), slope)

    def test_f3_recompute_before_or_after_doubling(self):
        c = mi.combine((1, 1), (-1, 1))
        self.assertEqual(c, (0, 1))
        ordinary = mi.inject(A, c)
        self.assertEqual(ordinary, (1, 1))
        self.assertEqual(mi.inject(A, mi.add(c, c)), (1, 8))
        self.assertEqual(mi.add(ordinary, mi.add(ordinary, A, -1)), (1, 2))

    def test_per_pair_vs_concatenated(self):
        a, b, c, d = A, (0, 2), (2, 0), (0, 1)
        self.assertEqual((mi.printed(a, b), mi.printed(c, d)), (F(4, 5), F(1, 5)))
        self.assertEqual(mi.printed(a + c, b + d), F(1, 2))


class SilentMaps(unittest.TestCase):
    def test_route_blank_not_bypass(self):
        other = mi.route(A)
        self.assertEqual(other, (3, 2))
        self.assertEqual(mi.add(other, mi.route(None)), other)
        self.assertEqual(mi.add(other, mi.route((1, 1), strength=0)), other)
        self.assertEqual(mi.add(other, mi.route(ZERO)), (4, 3))
        self.assertEqual(mi.route((0, 1))[0], 2)

    def test_identical_values_different_validity(self):
        line, fill, keep = (1, 1), (1, 1), (1, 0)
        hidden = tuple(x * k for x, k in zip(line, keep, strict=True))
        self.assertEqual((hidden, fill), (A, fill))
        self.assertNotEqual((hidden, keep), (A, (1, 1)))
        self.assertEqual((hidden[1], fill[1]), (0, 1))
        self.assertEqual((hidden[1], fill[1] * keep[1]), (0, 0))
        self.assertEqual(mi.route(hidden), mi.route(A))
        self.assertNotEqual(mi.route(line)[0], mi.route(hidden)[0])


class PixelLoss(unittest.TestCase):
    def test_weights_ring_and_reduction(self):
        far = (F(3, 20),) * 3 + (1,)
        inner = (F(3, 2),) * 3 + (2,)
        outer = (F(13, 20),) * 3 + (2,)
        self.assertEqual(mi.weights((0, 0), set()), far)
        self.assertEqual(mi.weights((0, 0), set(mi.CANVAS)), inner)
        row = mi.errors(lambda p: (F(1, 2),) * 4)
        borders = {7: inner, 9: outer}
        for i, j in mi.CANVAS:
            # Independent bounds for the 6, 8 and 10 pixel squares.
            radius = max(abs(2 * i - 31), abs(2 * j - 31))
            expected = (1,) * 4 if radius <= 5 else borders.get(radius, far)
            self.assertEqual(mi.weights((i, j)), expected)
            self.assertEqual(row[i, j], sum(expected))
        mass = sum(sum(mi.weights(p)) for p in mi.CANVAS)
        self.assertEqual(mass, 1808)
        self.assertEqual(sum(row.values()) / mass, 1)
        self.assertEqual(mi.mean(row), F(113, 256))
        self.assertEqual(mi.mean(row, mi.CANVAS * 2), mi.mean(row))
        self.assertIsNone(mi.mean(row, ()))

    def test_x0_floor(self):
        for t, v in zip(map(F, ("0", ".01", ".05", ".5", "1")), (0, F(1, 5), 1, 1, 1), strict=True):
            self.assertEqual(mi.velocity(0, 1, t, 0), v)
            self.assertEqual(mi.velocity(0, 1, t, min(0, t - F(1, 20))), 1)
        self.assertEqual((mi.velocity(0, 1, F(1, 100), 0) - 1) ** 2, F(16, 25))

    def test_hidden_loss_and_bias_derivative(self):
        row = mi.cue_errors(mi.VISIBLE)
        self.assertEqual(mi.mean(mi.cue_errors(mi.FILL)), 0)
        self.assertEqual(mi.mean(mi.cue_errors(set())), F(78, 4096))
        self.assertEqual(mi.mean(row, mi.VISIBLE), 0)
        self.assertEqual(mi.mean(row, mi.HIDDEN), F(1, 4))
        self.assertEqual(mi.mean(row), F(36, 4096))
        frozen = mi.errors(lambda p: (0, 0, 0, F(1, 2)))

        def mixed(active):
            return (sum(active.values()) + sum(frozen.values())) / 8192

        self.assertEqual(mixed(row), F(36 + 1088, 8192))
        h = F(1, 100)
        plus, minus = (mi.cue_errors(mi.VISIBLE, F(1, 2) + step) for step in (h, -h))
        for reduce, numerator in ((mi.mean, 144), (lambda r: mi.mean(r, mi.VISIBLE), 0), (mixed, 72)):
            self.assertEqual((reduce(plus) - reduce(minus)) / (2 * h), F(numerator, 4096))

    def test_different_region_sizes(self):
        first, second = ((14, 14),), ((14, 14), (14, 15), (14, 16))
        a = mi.errors(lambda p: (int(p in first),) * 4)
        b = mi.errors(lambda p: (F(p in second, 2),) * 4)
        self.assertEqual((mi.mean(a, first) + mi.mean(b, second)) / 2, F(5, 2))
        self.assertEqual((sum(a.values()) + sum(b.values())) / 16, F(7, 4))
        self.assertEqual((mi.mean(a) + mi.mean(b)) / 2, F(7, 2048))


class ScoreBoundary(unittest.TestCase):
    def test_eq18_not_coordinate_mean(self):
        j = ((0, 1), (0, 2))
        repeated = tuple(row + ZERO for row in j) + tuple(ZERO + row for row in j)
        self.assertEqual(sorted(mi.sign_probes(j)), [-1, -1, 3, 3])
        self.assertEqual(average(mi.sign_probes(j)), 1)
        self.assertEqual(average(mi.sign_probes(repeated)), 2)

    def test_fixed_time_field_conversion(self):
        for t, expected in ((F(1, 100), 9801), (F(1, 2), 1), (F(9, 10), F(1, 81))):
            # -(I + (1-t) J) / t for the nonsymmetric matrix above, not a true score Jacobian.
            js = ((-1 / t, (t - 1) / t), (0, (2 * t - 3) / t))
            self.assertEqual(average(mi.sign_probes(js)), expected)


class Page(unittest.TestCase):
    def test_table_matches_page(self):
        self.assertIn(mi.results(), Path(__file__).with_name("README.md").read_text(encoding="utf-8"))
