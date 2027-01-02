"""CPU checks of our two-channel example, including all fields of the published grid."""

import csv
import unittest
from itertools import product
from pathlib import Path

from unicontrol_routing import INSTRUCTIONS, grid, project, read

VALUES = (None, -1, 0, 1)
D = (-1, 0, 1)


class TestSyntheticRouting(unittest.TestCase):
    def test_saved_rows_and_closed_forms(self):
        with Path(__file__).with_name("grid.csv").open(newline="") as f:
            saved = list(csv.reader(f))
        self.assertEqual(saved, [["" if v is None else str(v) for v in row] for row in grid()])
        for row, (a, b, d) in zip(saved[1:], product(VALUES, VALUES, D), strict=True):
            with self.subTest(a=a, b=b, d=d):
                single_a = 0 if a is None else 6 + 8 * a
                single_b = 0 if b is None else 6 + 8 * b
                total = single_a + single_b
                if a is None or b is None:
                    raw = total
                else:
                    raw = 6 + 9 * (a + b) + d * (a - b)
                blank = 0 if a is None and b is None else 6
                self.assertEqual(
                    tuple(map(int, row[8:])),
                    (raw, blank, raw - blank, single_a, single_b, total, 8 * ((a or 0) + (b or 0))),
                )
                self.assertEqual(read(a, b, d, kernel=((0, 0),)).raw, 0)

    def test_instruction_direction(self):
        for a, b, d in product((-1, 0, 1), (-1, 0, 1), D):
            self.assertEqual(read(a, b, d, instruction=(1, 1, 0)), read(a, b, 0))
        for sign in (-1, 1):
            conflicts = [read(sign, -sign, d) for d in D]
            self.assertEqual({r.features for r in conflicts}, {(sign, -sign)})
            self.assertEqual([r.raw - 6 for r in conflicts], [-2 * sign, 0, 2 * sign])

    def test_blank_and_stale_instruction(self):
        for pair, blank, match in [((1, None), (1, 0), -1), ((None, 1), (0, 1), 1)]:
            for d in D:
                single = read(*pair, d)
                stale = read(*pair, d, instruction=INSTRUCTIONS["AB"])
                self.assertEqual(single.features, stale.features)
                self.assertEqual(stale.raw, read(*blank, d).raw)
                self.assertEqual(stale.gains == single.gains, d == match)
                if d == 0:
                    self.assertEqual((single.raw, stale.raw), (14, 15))
        self.assertEqual(read(1, None, 0, instruction=INSTRUCTIONS["B"]).raw, 16)

    def test_zero_strength_skips_input_and_reselects_instruction(self):
        invalid = object()  # Any multiplication would fail.
        for x, d in product(VALUES, D):
            self.assertEqual(read(x, invalid, d, strengths=(1, 0)), read(x, None, d))
            self.assertEqual(read(invalid, x, d, strengths=(0, 1)), read(None, x, d))
            self.assertEqual(read(invalid, invalid, d, strengths=(0, 0)), read(None, None, d))

    def test_scale_input_not_output(self):
        kernel = ((1, 2), (3, 4))
        self.assertEqual(project(kernel, (2, 4), (1, 2)), (18, 38))
        x, y = project(kernel, (1, 1), (1, 2))
        self.assertEqual((2 * x, 4 * y), (10, 44))
