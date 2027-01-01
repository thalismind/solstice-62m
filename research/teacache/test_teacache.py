import numpy as np
import pytest
import torch
import model
from teacache import Cache, relative, anchors, fixed, calibrate


def test_gate_and_fixed_budget():
    assert anchors([0.1, 0.1, 0.1, 0.1, 0.01], 0.2) == [0, 2, 4, 5]
    for n in range(2, 41):
        seq = fixed(n)
        assert len(set(seq)) == n and seq[0] == 0 and seq[-1] == 39
    assert relative(torch.tensor([2.0, 1.0]), torch.tensor([1.0, 1.0])).item() == 0.5
    x = np.linspace(0.01, 0.4, 78)
    coef, delta = calibrate(np.column_stack((x, x, x**2)).reshape(2, 39, 3))
    assert np.allclose(np.polyval(coef, x), x**2) and delta > 0


def test_skip_uses_current_input_and_last_residual():
    class M:
        pred = "x0"
        ada_rank = 0

    cache = Cache(M(), "fixed", indices=[0, 2])
    fn = lambda x: x * 3
    assert cache.apply(torch.tensor(2.0), None, fn) == 6
    assert cache.apply(torch.tensor(5.0), None, lambda x: pytest.fail("stack evaluated")) == 9
    assert cache.apply(torch.tensor(4.0), None, fn) == 12
    assert cache.calls == [0, 2]


def test_dense_matches_generator_and_gate_zero():
    torch.manual_seed(7)
    m = model.SolsticeGenerator(
        text_dim=8,
        pool_dim=8,
        outer_dim=32,
        core_dim=32,
        stem=32,
        outer_blocks=1,
        core_blocks=1,
        outer_heads=2,
        core_heads=2,
        outer_hidden=64,
        core_hidden=64,
        core_loops=3,
        dec_loops=2,
        guidance=True,
        self_cond=True,
        pred="x0",
        pix_blocks=1,
        pix_heads=2,
        pix_hidden=64,
    ).eval()
    with torch.inference_mode():
        for mode in ["dense", "tea"]:
            cache = Cache(m, mode, [1.0, 0.0], 0.0)
            for t in [1.0, 0.025]:
                args = (
                    torch.randn(1, 4, 32, 32),
                    torch.tensor([t]),
                    torch.randn(1, 8),
                    torch.randn(1, 4, 8),
                    torch.ones(1, 4, dtype=torch.bool),
                    torch.tensor([4.0]),
                )
                assert torch.equal(m(*args), cache.forward(*args))
            assert cache.calls == [0, 1]


def test_teacache_uses_previous_input_on_hits_and_forces_last_refresh():
    class Block:
        def modulation(self, cond):
            return torch.zeros(1, 6)

        def norm_in(self, z):
            return z

    class M:
        pred = "x0"
        ada_rank = 0
        outer_encoder = [Block()]

    cache = Cache(M(), "tea", [1.0, 0.0], 1.0)
    # Changes 1/2 then 1/3 stay below 1. Comparing to the last refresh would trigger early.
    for i, value in enumerate([2.0, 3.0, 4.0] + [5.0] * 37):
        z = torch.tensor([[[value]]])
        out = cache.apply(z, None, lambda x: x * 2)
        assert out.item() == value + (2 if i < 3 else 5)
    assert cache.calls == [0, 3, 39]


def test_teacache_replays_recorded_work():
    import json
    from pathlib import Path
    from teacache import predicted

    traces = json.loads(Path(__file__).with_name("traces.json").read_text())
    coef, delta = calibrate([traces[f"dense-{seed}"]["changes"] for seed in (311, 312)])
    assert delta == pytest.approx(traces["fit"]["delta"])
    assert np.allclose(coef, traces["fit"]["coef"])
    for seed, count in zip(range(101, 105), [11, 11, 11, 12]):
        tea, control = traces[f"tea-{seed}"], traces[f"fixed-{seed}"]
        assert tea["indices"] == anchors([predicted(coef, x) for x in tea["change"]], delta)
        assert len(tea["indices"]) == count
        assert control["indices"] == fixed(count)
        assert (
            tea["blocks"] == control["blocks"] == dict(encoder=4 * count, core=24 * count, decoder=8 * count, pixel=80)
        )
