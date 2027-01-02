"""CPU regression checks for visibility, coverage and independent registration."""

import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from numpy.testing import assert_array_equal

from anycontrol_visibility import GRID, check_registration, compose, extract, pack
from compare_anycontrol_visibility import CASES, PAIRS, POLICIES, fixture, pair, reference, table


class TestAnyControlVisibility(unittest.TestCase):
    def test_saved_counts(self):
        saved = Path(__file__).with_name("results.txt").read_text().splitlines()
        self.assertEqual(len(saved), 31)
        self.assertEqual(list(table()), saved)

    def test_fixed_target_and_composite_cues(self):
        for case in CASES:
            s = fixture(case)
            owner, edge, target = reference(s)
            assert_array_equal(s.owner, owner)
            assert_array_equal(s.target, target)
            for mode in POLICIES:
                row = pack(s, mode, **pair(s, "composite", "composite"))
                assert_array_equal(row[:3], edge)
                assert_array_equal(row[5:9], target)
                assert_array_equal(row[[3, 4, 9, 10]], 1)  # clear pixels are known, too
        self.assertEqual([fixture(c).owner[12, 14] for c in ("partial", "hole", "reverse")], [2, 1, 1])

    def test_withheld_centres_are_not_corrections(self):
        s = fixture("partial")
        _, expected, _ = reference(s)
        for (e, r), visible, wrong, right_lost in [(PAIRS[0], 176, 10, 8), (PAIRS[1], 120, 0, 17)]:
            before = pack(s, "center", **pair(s, e, r))
            after = pack(s, "stencil", **pair(s, e, r))
            offered = before[3] == 1
            kept = after[3] == 1
            lost = offered & ~kept
            errors = offered & (before[:3] != expected).any(axis=0)
            self.assertEqual(offered.sum(), visible)
            self.assertFalse((kept & ~offered).any())
            self.assertEqual((lost & errors).sum(), wrong)
            self.assertEqual((lost & ~errors).sum(), right_lost)
            assert_array_equal(after[:3, kept], before[:3, kept])
            assert_array_equal(after[:3, kept], expected[:, kept])
            assert_array_equal(after[4:], before[4:])

    def test_hidden_edit(self):
        s = fixture("partial")
        a = s.sources["A"].copy()
        a[1, 10, 12] = 1  # red to yellow under B, next to visible red at (11,10)
        edited = compose("edit", "native", a, s.sources["B"], front="B")
        assert_array_equal(edited.target, s.target)
        self.assertEqual(reference(s)[1][0, 10, 11], 1)
        for scene, bit in [(s, 0), (edited, 1)]:
            row = pack(scene, "center", **pair(scene, "A", "B"))
            self.assertEqual((row[0, 10, 11], row[3, 10, 11]), (bit, 1))
        for e, r in PAIRS:
            row = pack(s, "stencil", **pair(s, e, r))
            assert_array_equal(row, pack(edited, "stencil", **pair(edited, e, r)))

    def test_slot_independence(self):
        for case in CASES:
            s = fixture(case)
            original = s.target.copy()
            for (e, r), mode in product(PAIRS, POLICIES):
                cues = pair(s, e, r)
                full = pack(s, mode, **cues)
                self.assertEqual((full.dtype, full.shape), (np.float32, (11, *GRID)))
                for edge_on, rough_on in product((False, True), repeat=2):
                    row = pack(
                        s, mode, edge=cues["edge"] if edge_on else None, rough=cues["rough"] if rough_on else None
                    )
                    for start, end, on in [(0, 3, edge_on), (5, 9, rough_on)]:
                        assert_array_equal(row[start : end + 1], full[start : end + 1] if on else 0)
                        assert_array_equal(row[end + 1], int(on))
                        assert_array_equal(row[start:end, row[end] == 0], 0)
                    assert_array_equal(s.target, original)

    def test_supplied_zero_unknown_and_missing(self):
        s = fixture("partial")
        for kind, start, end in [("edge", 0, 3), ("rough", 5, 9)]:
            cue = extract(s, "composite", kind)
            blank = replace(cue, values=np.zeros_like(cue.values))
            unknown = replace(cue, values=np.full_like(cue.values, np.nan), known=np.zeros(GRID, bool))
            for entry, valid, present in [(blank, 1, 1), (unknown, 0, 1), (None, 0, 0)]:
                row = pack(s, "stencil", **{kind: entry})
                assert_array_equal(row[start:end], 0)
                assert_array_equal(row[end], valid)
                assert_array_equal(row[end + 1], present)
            cue.values[:, 9, 8] = np.nan
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                pack(s, "stencil", **{kind: cue})
            cue.known[9, 8] = False
            row = pack(s, "stencil", **{kind: cue})
            assert_array_equal(row[start : end + 1, 9, 8], 0)
            self.assertEqual(row[end, 10, 8], 1)

    def test_common_mirror_and_declared_mismatches(self):
        s = fixture("partial")
        mirror = compose("partial", "mirror", s.sources["A"][..., ::-1], s.sources["B"][..., ::-1], front="B")
        assert_array_equal(mirror.owner, s.owner[:, ::-1])
        assert_array_equal(mirror.target, s.target[..., ::-1])
        for (e, r), policy in product(PAIRS, POLICIES):
            native = pack(s, policy, **pair(s, e, r))
            assert_array_equal(pack(mirror, policy, **pair(mirror, e, r)), native[..., ::-1])
        for e, r in PAIRS:
            for kind, cue in pair(s, e, r).items():
                check_registration(s, cue, kind)
                for key in [mirror.key, ("other", "native", "B"), ("partial", "native", "A")]:
                    with self.assertRaisesRegex(ValueError, "mismatch"):
                        pack(s, "stencil", **{kind: replace(cue, key=key)})

    def test_one_pixel_shift_with_matching_tags(self):
        s = fixture("partial")
        for kind, cue in pair(s, "A", "B").items():
            values = np.zeros_like(cue.values)
            values[..., 1:] = cue.values[..., :-1]
            moved = np.zeros_like(cue.known)
            moved[:, 1:] = cue.known[:, :-1]
            for mask in [cue.known, moved]:
                bad = replace(cue, values=values, known=mask)
                row = pack(s, "stencil", **{kind: bad})  # both pass structural checks
                if kind == "edge":
                    self.assertEqual((row[3, 10, 5], row[0, 10, 5], reference(s)[1][0, 10, 5]), (1, 1, 0))
                with self.assertRaisesRegex(ValueError, "registered source"):
                    check_registration(s, bad, kind)

    def test_bad_geometry_and_cues(self):
        s = fixture("partial")
        a, b = s.sources["A"], s.sources["B"]
        with self.assertRaises(ValueError):
            compose("partial", "native", a, b, front=None)
        soft = b.copy()
        soft[3, 10, 12] = 0.5
        with self.assertRaises(ValueError):
            compose("partial", "native", a, soft, front="B")
        for kind, cue in pair(s, "A", "B").items():
            for bad in [
                replace(cue, source="other"),
                replace(cue, known=cue.known.astype(float)),
                replace(cue, known=cue.known[:1]),
                replace(cue, values=cue.values[:-1]),
                replace(cue, values=cue.values[..., :-1]),
            ]:
                with self.assertRaises(ValueError):
                    pack(s, "center", **{kind: bad})
