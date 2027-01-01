"""CPU parity with guided Euler and checks of the saved equal-call allocations."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curvature_gated_student_cascade as cascade


class Toy:
    device = torch.device('cpu')
    guided, self_cond = True, False

    def __init__(self, steps):
        self.steps = steps
        self.calls = []

    def call(self, x, t, condition, guidance, sc=None):
        assert guidance == 4.0 and sc is None
        self.calls.append((t, x.clone()))
        return .5 * x + t


def test_same_noise_and_final_transition():
    initial = torch.randn((1, 4, 32, 32), generator=torch.Generator().manual_seed(42))
    cond = (torch.zeros(1),)
    for steps in cascade.STEPS:
        expected = cascade.G.sample(Toy(steps), cond, cond, steps, 4., 42)
        student = Toy(steps)
        x, score = cascade.draw(student, cond, initial)
        assert torch.equal(x, expected) and len(student.calls) == steps
        assert torch.equal(student.calls[0][1], initial)
        if steps in (2, 4):
            a, b = [.5 * x + t for t, x in student.calls[-2:]]
            assert score == pytest.approx(np.linalg.norm((b - a).numpy()) * steps)
        else:
            assert score is None


def test_mask_and_common_rgb():
    x = np.array([[[0, 30, 255, 255], [99, 99, 99, 0]]], dtype=np.uint8)
    y = np.array([[[255, 0, 0, 255], [0, 0, 0, 255]]], dtype=np.uint8)
    assert cascade.disagreement(x, y) == [1., 180.]
    x[..., 3] = 0
    assert cascade.disagreement(x, y) == [2., 0.]


def test_saved_allocations():
    data = cascade.replay(cascade.HERE)
    assert len(cascade.cases()) == 40
    assert data[8]['all'] == pytest.approx([18.55, 9.1607459463], rel=1e-3)
    for p, gated, random in [(4, [13.45, 9.114326348], [16.76, 9.536180890]),
                             (2, [17.4, 11.581055432], [26.7225, 13.199048367])]:
        assert p * 40 + 20 * len(set(data[p]['restarted'])) == 320
        assert data[p]['gated'] == pytest.approx(gated, rel=1e-3)
        assert data[p]['expected_random'] == pytest.approx(random, rel=1e-3)
    assert 'dev-05-42' in data[4]['restarted']
    assert 'dev-10-42' not in data[4]['restarted']
