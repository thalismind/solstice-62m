"""Replay in a new process: don't change the test runner's random seed or thread count."""

import math
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent


class CocktailSpatialGuidance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        log = subprocess.check_output(
            [sys.executable, "cocktail_spatial_guidance.py"],
            cwd=HERE,
            env=dict(
                os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
            ),
            text=True,
            timeout=90,
        )
        cls.rows = log.splitlines()[1:]  # first line reports local versions

    def test_printed_equations(self):
        values = re.findall(r"-?\d+\.\d+", self.rows[0])
        expected = [0.5, 0.5 - math.log(2), 0.5, 0.5 - math.log(2) / math.exp(2), 0.8, 0.2, 1.3, -1, 1]
        self.assertEqual(len(values), len(expected))
        for value, target in zip(values, expected):
            self.assertAlmostEqual(float(value), target, places=12)

    def test_registration(self):
        for i, (side, index, fraction) in enumerate(((32, 243, 1.0), (16, 57, 0.25), (8, 12, 0.0625)), 1):
            self.assertEqual(self.rows[i], f"PASS registration: {side} index {index} coverage {fraction}")

    def test_decoder_and_controls(self):
        saved = (HERE / "results.txt").read_text().splitlines()[5:]
        self.assertEqual(self.rows[-1], "PASS all checks")
        # Labels, switches and visit counts must match exactly. Allow CPU rounding
        # only in measured peaks; the script also checks nulls exactly per row.
        pattern = r"(pre_gate|dD|dv|row_mass_error|native_error|peak)=([\d.e+-]+)"
        for actual, reference in zip(self.rows[4:], saved, strict=True):
            self.assertEqual(re.sub(pattern, r"\1", actual), re.sub(pattern, r"\1", reference))
            for (field, value), (_, target) in zip(
                re.findall(pattern, actual), re.findall(pattern, reference), strict=True
            ):
                tolerance = 1e-5 if field == "native_error" else 1e-3
                if field in ("pre_gate", "dD", "dv") and float(target) == 0:
                    tolerance = 0
                self.assertAlmostEqual(float(value), float(target), delta=tolerance, msg=actual)
