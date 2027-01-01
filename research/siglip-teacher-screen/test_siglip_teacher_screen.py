"""Offline checks on public sprites, synthetic features and the saved scores."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import siglip_teacher_screen as s
from summarize_siglip import report


class ScreenTests(unittest.TestCase):
    def test_binary_composite(self):
        x = np.full((32, 32, 4), 255, np.uint8)
        x[:16, :, 3] = 127
        x[16:, :, 3] = 128
        for mode, bg in s.VIEWS:
            pixels = s.pixels(x, mode, bg)
            self.assertEqual(pixels.shape, (3, 224, 224))
            np.testing.assert_allclose(pixels[:, 0, :], bg / 127.5 - 1)
            np.testing.assert_equal(pixels[:, -1, :], 1.0)

    def test_native_fixtures(self):
        cases = s.cases_from_sources()  # checks every PNG, seed and edited pixel array against inputs.json
        self.assertEqual(len(cases), 10)
        for name, group in cases.items():
            x = group["original"]
            opaque = x[..., 3] > 127

            def hist(a):
                return sorted(map(tuple, a.reshape(-1, 4)))

            for k, y in group.items():
                if k != "original":
                    self.assertTrue((x != y).any(), (name, k))
                if k in ("binding", "permuted", "flat", "hat_band", "handle"):
                    np.testing.assert_equal(x[..., 3], y[..., 3])
                if k in ("binding", "permuted", "mirror", "shift", "arm"):
                    self.assertEqual(hist(y), hist(x), (name, k))
                if k in ("outline", "hole"):
                    ((i, j),) = np.argwhere((x != y).any(-1))
                    self.assertEqual(y[i, j, 3], 0)
                    self.assertEqual(opaque[i - 1 : i + 2, j - 1 : j + 2].all(), k == "hole")
            np.testing.assert_equal(s.coverage(opaque)[:, ::-1], s.coverage(opaque[:, ::-1]))
            self.assertAlmostEqual(s.coverage(opaque).mean(), opaque.mean())

    def test_token_layout(self):
        with self.assertRaises(ValueError):
            s.grid(np.ones((197, 768)))
        self.assertEqual(s.grid(np.ones((196, 768))).shape, (14, 14, 768))
        with self.assertRaises(ValueError):
            s.grid(np.zeros((196, 768)))

    def test_synthetic_patch_scores(self):
        x = np.zeros((32, 32, 4), np.uint8)
        x[6:26, 7:21] = (255, 20, 50, 255)
        cases = {n: s.variants(n, x) for n in ("a", "b")}
        f = {}
        for name, group in cases.items():
            for k in group:
                for mode, bg in s.VIEWS:
                    v = np.zeros((14, 14, 3))
                    v[..., int(name == "b")] = 1
                    v[:, 0] = [0, 0, 1]
                    if k == "hole":
                        v[:] = [0, 0, 1]
                    if k == "mirror":
                        v = v[:, ::-1]
                    f[name, k, mode, bg] = v
        rows = list(s.distances(cases, f))
        self.assertTrue(all(r["mirror_aligned"] == r["background"] == r["resize"] == 0 for r in rows))
        self.assertEqual({r["region"] for r in rows}, {"all", "interior", "boundary", "transparent", "affected"})
        self.assertTrue(any(r["edit"] == "hole" and r["region"] == "affected" and r["distance"] == 1 for r in rows))
        self.assertTrue(any(r["edit"] == "mirror" and r["distance"] > 0 for r in rows))
        pairs = list(s.retrieval(cases, f))
        self.assertEqual(len(pairs), 64)
        for r in pairs:
            self.assertEqual(r["margin"], float(r["subject"] != r["distractor"]))


def test_saved_tables(capsys):
    report(s.ROOT)
    output = capsys.readouterr().out
    tables = [line for line in output.splitlines() if line.startswith("| ")]
    assert len(tables) == 11
    page = (s.ROOT / "README.md").read_text().splitlines()
    for row in tables:
        assert row in page
    assert "outline chair 0/4" in output
    assert "hole nearest 224 2/10" in output
    assert "hole bicubic 32 8/10" in output
