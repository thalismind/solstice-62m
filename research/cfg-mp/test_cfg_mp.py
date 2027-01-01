import pytest
import torch
from cfg_mp import project


def test_order_time_and_sign():
    calls = []

    def u(x, t):
        calls.append(("u", x.item(), t))
        return 2 * x

    def c(x, t):
        calls.append(("c", x.item(), t))
        return 3 * x

    y, _ = project(torch.ones(1, 1), 0.5, -0.25, u, c, steps=1)
    assert calls == [("u", 1.0, 0.5), ("c", 1.25, 0.5)]
    assert y.item() == 0.78125
    with pytest.raises(ValueError):
        project(y, 0.0, -0.25, u, c)


def test_aa_per_row_equal_residual_and_history_reset():
    x = torch.ones(3, 1)

    def u(z, t):
        return z * 0

    def c(z, t):
        return torch.tensor([[4.0], [2.0], [0.0]]) * z + torch.tensor([[0.0], [0.0], [1.0]])

    plain, _ = project(x, 0.5, -0.25, u, c, steps=2)
    assert plain.tolist() == [[0.25], [0.5625], [0.75]]
    for _ in range(2):
        aa, diag = project(x, 0.5, -0.25, u, c, steps=2, accelerate=True)
        assert diag[0][1] is None and diag[1][1].tolist() == [-1.0, -3.0, 0.0]
        assert aa.tolist() == [[0.0], [0.0], [0.75]]


def test_project_off_matches_euler_and_count_all_branches():
    import generate as G
    from cfg_mp import solve

    class Field:
        guided = False
        self_cond = True

        def call(self, x, t, condition, guidance, sc):
            calls.append((t, condition, sc))
            return x + (0 if sc is None else 0.1 * sc) + (t if condition == "c" else 0)

    field = Field()
    x = torch.ones(2, 1)
    ts = torch.linspace(1, 0, 13).tolist()
    calls = []
    baseline = G._integrate(field, x, ts, "euler", "c", "u", 4.0)
    y, _ = solve(field, x, ts, "c", "u", 4.0, accelerate=False, steps=0)
    assert torch.equal(y, baseline)
    calls = []
    G._integrate(field, x, torch.linspace(1, 0, 44).tolist(), "euler", "c", "u", 4.0)
    assert len(calls) == 75 and sum(row[1] == "u" for row in calls) == 32
    for aa in (False, True):
        calls = []
        y, h = solve(field, x, ts, "c", "u", 4.0, accelerate=aa)
        assert len(h) == 9 and len(calls) == 75 and sum(row[1] == "u" for row in calls) == 36
        assert all(row[0] > 0 for row in calls)
        assert [row[1] for row in calls[3:9]] == list("ucucuc")
        assert all(row[2] is calls[3][2] for row in calls[3:11])
        assert torch.isfinite(y).all()
