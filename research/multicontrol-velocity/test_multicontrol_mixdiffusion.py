"""MixDiffusion v1: scalar identities, counterexamples and logical call budgets, CPU only."""

import unittest
from fractions import Fraction as F


def mix(base, singles, weights):
    return base + sum(a * (v - base) for a, v in zip(weights, singles, strict=True))


def gaussian(base, singles, p0, precisions):
    # Eq. 19 uses precisions, not user strengths.
    correction = (len(singles) - 1) * p0
    d = sum(precisions) - correction
    if min(p0, *precisions) <= 0 or d <= 0:
        raise ValueError("improper Gaussian")
    numerator = sum(p * v for p, v in zip(precisions, singles, strict=True)) - correction * base
    return F(numerator, d)


def costs(steps, heun, distilled, n=2):
    grid = [F(i, steps) for i in range(steps, 0, -1)]
    calls = grid + (grid[1:] if heun else [])  # multiplicities, not execution order
    rows = sum(1 + (not distilled and t <= F(75001, 100000)) for t in calls)
    return len(calls), rows, rows * (n + 1), rows * n


class MixDiffusion(unittest.TestCase):
    def test_eq_7_8_9_20_and_23(self):
        b = F(-2, 3)
        for n in [1, 2, 4]:
            v = [F(i * i, 7) for i in range(1, n + 1)]
            joint = sum(v) - (n - 1) * b
            self.assertEqual(gaussian(b, v, 3, [3] * n), joint)
            self.assertEqual(mix(b, v, [F(1, n)] * n), sum(v) / n)
            for t in [F(0), F(1, 20), F(1, 2), F(1)]:
                w = t**2
                self.assertEqual(mix(b, v, [w] * n), w * joint + (1 - w) * b)
        self.assertEqual(mix(b, [], []), b)
        self.assertEqual(mix(b, [1, 2], [1, 0]), 1)
        self.assertEqual(mix(b, [1, 1], [1, 1]), 2 - b)

    def test_eq_16_to_19_and_invalid_precision(self):
        # Latent prior mean 0, precision 1; independent measurements 1, 2 of precision 1, 3.
        v = [F(1, 2), F(3, 2)]
        self.assertEqual(gaussian(0, v, 1, [2, 4]), F(1 + 3 * 2, 1 + 1 + 3))
        self.assertEqual(mix(0, v, [1, 1]), 2)  # forced equal variance would be wrong
        x = gaussian(3, v, 2, [3, 4])
        self.assertEqual(3 * (x - v[0]) + 4 * (x - v[1]) - 2 * (x - 3), 0)
        for p0 in (2, 3):
            with self.assertRaises(ValueError):
                gaussian(3, v, p0, [1, 1])

    def test_rf_endpoints_floor_affine_and_euler(self):
        x, heads = F(2, 5), [F(1, 8), F(-1, 3), F(1, 4)]
        weights = [F(5, 4), F(1, 2)]  # negative net base coefficient

        def combine(values):
            return mix(values[0], values[1:], weights)

        for t in map(F, ["0", "1/100", "1/20", "2/3", "1"]):
            d = max(t, F(1, 20))
            vs = [(x - h) / d for h in heads]
            v = combine(vs)
            clean, eps = x - t * v, x + (1 - t) * v
            self.assertEqual(v, (x - combine(heads)) / d)
            self.assertEqual(clean, combine([x - t * u for u in vs]))
            self.assertEqual(eps, combine([x + (1 - t) * u for u in vs]))
            self.assertEqual((1 - t) * clean + t * eps, x)
            self.assertEqual(eps - clean, v)
            self.assertEqual(clean == combine(heads), t >= F(1, 20))
            self.assertEqual(x + (t / 2 - t) * v, (1 - t / 2) * clean + t / 2 * eps)
            if t == 1:
                self.assertEqual(eps, x)
            if t == 0:
                self.assertEqual(clean, x)
            if 0 < t < 1:
                score = -eps / t
                self.assertEqual(-(x + t * score) / (1 - t), v)
        self.assertNotEqual(sum(x + F(1, 2) * u for u in vs[1:]), x + F(1, 2) * sum(vs[1:]))

    def test_cfg_shared_weights_and_nonlinear_counterexamples(self):
        c, u = [2, 5, 10], [-1, 1, 3]

        def fuse(a):
            return mix(a[0], a[1:], [F(1, 2), 1])

        def cfg(pos, null):
            return null + 4 * (pos - null)

        both = cfg(fuse(c), fuse(u))
        self.assertEqual(both, fuse([cfg(p, q) for p, q in zip(c, u, strict=True)]))
        self.assertNotEqual(both, cfg(fuse(c), u[0]))
        self.assertNotEqual(both, mix(cfg(c[0], u[0]), [cfg(c[i], u[i]) for i in (1, 2)], [1, 1]))
        # A nonlinear decoder and a postprocessing clip each break superposition.
        self.assertNotEqual((1 + 2 + 3) ** 2, mix(1**2, [(1 + 2) ** 2, (1 + 3) ** 2], [1, 1]))
        self.assertNotEqual(min(1, mix(0, [1, 1], [1, 1])), mix(0, [min(1, 1)] * 2, [1, 1]))

    def test_appendix_24_normalization_and_dependence(self):
        # At fixed state: fair binary latent, controls conditionally independent and 75% correct.
        p = F(3, 4)
        evidence = (p * p + (1 - p) ** 2) / 2
        self.assertEqual(evidence, F(5, 16))
        ratio = [2 * q * q for q in (1 - p, p)]  # both controls say 1
        self.assertEqual(sum(ratio), F(5, 4))  # not normalized
        self.assertEqual(ratio[1] / sum(ratio), F(9, 10))
        self.assertEqual(mix(F(1, 2), [p, p], [1, 1]), 1)  # mean fusion needs more
        self.assertNotEqual(p, F(9, 10))  # copied measurement instead: posterior stays p

    def test_two_control_budgets(self):
        # (velocity evaluations, plain-sum backbone, Mix backbone, branches for either)
        self.assertEqual(costs(20, False, True), (20, 20, 60, 40))
        self.assertEqual(costs(20, False, False), (20, 35, 105, 70))
        self.assertEqual(costs(30, True, False), (59, 103, 309, 206))


if __name__ == "__main__":
    unittest.main(verbosity=2)
