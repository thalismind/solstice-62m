import pytest
import torch
import generate as G
from rectified_cfg import rectified_cfg


class Field:
    guided = False
    self_cond = True

    def __init__(self):
        self.calls = []

    def call(self, x, t, condition, guidance, sc):
        self.calls.append((x.item(), t, condition, None if sc is None else sc.item()))
        return x + (t if condition == "c" else 0)


def test_saini_midpoint_commit_and_floor_region():
    field = Field()
    # First leg: x=.125 and sc=-1. At t=.75, anchor=.875; midpoint x=.125−.25*.875.
    rectified_cfg(field, torch.tensor(0.5), [1.0, 0.75, 0.25, 0.03125, 0.0], "c", "u")
    assert field.calls[:4] == [
        (0.5, 1.0, "c", None),
        (0.125, 0.75, "c", -1.0),
        (-0.09375, 0.5, "c", -1.0),
        (-0.09375, 0.5, "u", -1.0),
    ]
    # v=.875+.75*(.5)=1.25. Commit once, not once per evaluation.
    assert field.calls[4] == (-0.5, 0.25, "c", -0.8125)
    assert [v[1] for v in field.calls[-3:]] == [0.03125, 0.015625, 0.015625]


def test_correction_off_is_conditional_euler():
    x = torch.tensor(0.375)
    times = torch.linspace(1, 0, 20).tolist()
    a, b = Field(), Field()
    y = rectified_cfg(a, x, times, "c", "u", peak=0)
    z = G._integrate(b, x, times, "euler", "c", "u", 1.0)
    assert torch.equal(y, z) and a.calls == b.calls and len(a.calls) == 19


def test_equal_budget_and_regular_only():
    field = Field()
    times = torch.linspace(1, 0, 20).tolist()
    rectified_cfg(field, torch.tensor(0.375), times, "c", "u")
    assert len(field.calls) == 47 and sum(c[2] == "u" for c in field.calls) == 14
    for name, n in [("euler", 27), ("heun", 14)]:
        control = Field()
        G._integrate(control, torch.tensor(0.375), torch.linspace(1, 0, n + 1).tolist(), name, "c", "u", 4.0)
        assert len(control.calls) == 47 and sum(c[2] == "u" for c in control.calls) == 20
    field.guided = True
    with pytest.raises(ValueError):
        rectified_cfg(field, torch.tensor(0.375), times, "c", "u")
