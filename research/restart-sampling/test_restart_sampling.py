import pytest
import torch
from restart import draw, forward_jump, routes


def test_forward_marginal():
    for low, high in [(1 / 17, 5 / 17), (5 / 17, 9 / 17)]:
        signal = forward_jump(1 - low, low, high, 0.0)
        old = forward_jump(low, low, high, 0.0)
        fresh = forward_jump(0.0, low, high, 1.0)
        assert signal == pytest.approx(1 - high)
        assert old * old + fresh * fresh == pytest.approx(high**2)
    with pytest.raises(ValueError):
        forward_jump(0.0, 0.3, 0.1, 0.0)


@pytest.mark.parametrize("arm", ["late", "mid", "euler", "heun"])
def test_restart_trace(arm):
    calls = []

    class Field:
        guided = False
        self_cond = True

        def call(self, x, t, c, g, sc):
            calls.append((t, c, sc is None))
            return torch.zeros_like(x)

    x = torch.ones(1, 4, 32, 32)
    z = -x
    y = draw(Field(), ("c", "u"), x, z, arm)
    assert [sum(c == k for t, c, e in calls) for k in ("c", "u")] == [19, 14]
    assert all(t > 0 for t, c, e in calls)
    _, legs = routes(arm)
    assert [t for t, c, e in calls if c == "c" and e] == [s[0] for s in legs]
    expected = x if len(legs) == 1 else forward_jump(x, legs[0][-1], legs[1][0], z)
    assert torch.equal(y, expected)


def test_matched_noise_and_guidance():
    from draw_restart import Regular, draw_pack, noise

    class Toy(Regular):
        def __init__(self):
            self.device = torch.device("cpu")
            self.guided = self.cuda_graph = False
            self.engine = None
            self.self_cond = True

        def _forward(self, x, tt, pool, tokens, mask, w, sc):
            return torch.zeros_like(x)

    model = Toy()
    conditions = ((torch.arange(8.0),) * 3, (torch.zeros(1),) * 3)
    outputs, trace = draw_pack(model, conditions, 101, ["euler", "heun", "late", "mid"])
    initial = noise(101, model.device)
    jump = noise(1000104, model.device)
    assert torch.equal(outputs["euler"], initial) and torch.equal(outputs["heun"], initial)
    for arm, low in [("late", 1), ("mid", 5)]:
        assert torch.allclose(outputs[arm], forward_jump(initial, low / 17, (low + 4) / 17, jump), atol=1e-6)
        assert [t for t, c, _ in trace[arm] if not c] == [t for t, c, _ in trace[arm] if c and t <= 0.75001]
