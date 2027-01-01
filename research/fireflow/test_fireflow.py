"""The FireFlow comparison on CPU without weights or downloads."""
import pytest
import torch
from PIL import Image

from .reconstruct import compare, measure


class ConstantVelocity(torch.nn.Module):
    def forward(self, x, t):
        return torch.full_like(x, 0.25)


class Backend:
    device = torch.device("cpu")
    guided = True
    self_cond = False

    def __init__(self):
        self.model = ConstantVelocity()

    def call(self, x, t, condition, guidance, sc=None):
        assert guidance == 1.0 and condition[0].item() == 1
        return self.model(x, torch.tensor([t]))


def test_fireflow_round_trip_and_matched_calls():
    source = Image.new("RGBA", (32, 32))
    source.putpixel((3, 4), (200, 10, 20, 255))
    images, rows = compare(Backend(), (torch.ones(1),), (torch.zeros(1),), source)
    assert list(images) == ["Source", "FireFlow", "Euler", "Heun"]
    assert {name: row["steps_per_leg"] for name, row in rows.items()} == {"fireflow": 8, "euler": 9, "heun": 5}
    for row in rows.values():
        assert len(row["inversion_times"]) == len(row["return_times"]) == 9
        assert row["changed_mask_pixels"] == 0 and row["common_pixels"] == 1
        assert row["rgb_mae"] == pytest.approx(0, abs=1e-4)
    midpoints = [i / 16 for i in range(1, 16, 2)]
    assert rows["fireflow"]["inversion_times"] == [0, *midpoints]
    assert rows["fireflow"]["return_times"] == [1, *reversed(midpoints)]


def test_fireflow_error_uses_clamped_unrounded_common_rgb_only():
    init = torch.zeros(1, 4, 1, 3)
    init[0, 3, 0] = torch.tensor([1, 1, -1])
    result = torch.ones_like(init)
    result[0, 3, 0, 1] = -1
    result[0, :3, 0, 0] = torch.tensor([2, -0.25, 0])
    assert measure(init, result) == {"common_pixels": 1, "changed_mask_pixels": 2,
                                     "rgb_mae": pytest.approx(127.5 * 1.25 / 3)}


def test_fireflow_empty_overlap_and_nonfinite_are_not_scores():
    init = torch.ones(1, 4, 1, 1)
    with pytest.raises(ValueError, match="no common"):
        measure(init, -init)
    with pytest.raises(ValueError, match="non-finite"):
        measure(init, init * torch.nan)
