"""Check the windows and full-depth control on a small CPU model, without downloads."""
import csv
import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adaptive_loop_depth as depth  # noqa: E402
import generate as G  # noqa: E402
from model import SolsticeGenerator  # noqa: E402


@pytest.fixture
def toy(tmp_path):
    config = G.load_config("tests/toy_distill_config.json")
    c = config["constructor"]
    c.update(core_loops=3, core_blocks=2, outer_blocks=2, guidance=True)
    path = tmp_path / "toy.json"
    path.write_text(json.dumps(config))
    model = SolsticeGenerator(**c)
    # Nonzero gates and head so a change in the repeated blocks can reach the output.
    with torch.no_grad():
        for p in model.parameters():
            if not p.any():
                p.normal_(0, .05)
    file = tmp_path / "toy.safetensors"
    save_file(model.state_dict(), file, metadata={"config": str(path), "guidance_distilled": "true",
                                                 "sampling_steps": "20"})
    condition = (torch.zeros(1, c["text_tokens"], c["text_dim"]), torch.ones(1, c["text_tokens"], dtype=torch.bool),
                 torch.zeros(1, c["pool_dim"]))
    return G.TorchBackend(file, torch.device("cpu")), (condition, condition)


def test_quarters_and_default(toy):
    backend, conditions = toy
    outputs, traces = depth.check(backend, conditions)
    assert list(traces) == ["full", "Q1", "Q2", "Q3", "Q4"]
    with (HERE / "passes.csv").open() as f:
        recorded = list(csv.DictReader(f))
    assert len(recorded) == 100
    for name, trace in traces.items():
        assert len(trace) == 20
        assert sum(core for _, core, _ in trace) == (60 if name == "full" else 55)
        assert all(dec == 2 for _, _, dec in trace)
        rows = [r for r in recorded if r["setting"] == name]
        assert [int(r["call"]) for r in rows] == list(range(1, 21))
        assert [(float(r["t"]), int(r["core_passes"]), int(r["decoder_passes"])) for r in rows] == trace
    assert backend.model.core_loops == 3
    assert torch.equal(outputs["full"], depth.draw(backend, conditions))


def test_failed_draw_restores_model(toy):
    backend, conditions = toy
    model = backend.model

    def fail(*_):
        assert model.core_loops == 2
        raise RuntimeError("interrupted")

    with model.bottleneck[0].register_forward_hook(fail), pytest.raises(RuntimeError, match="interrupted"):
        depth.measured_draw(backend, conditions, depth.WINDOWS["Q1"])
    assert model.core_loops == 3
    assert not model._forward_pre_hooks
    assert all(not b._forward_hooks for b in [*model.bottleneck, *model.outer_decoder])


def test_placement_batch(toy):
    import temporal_loop_placement as placement

    backend, conditions = toy
    seeds = placement.seeds(1)[:2]
    assert seeds == [33 << 16, 34 << 16]
    y, trace = depth.measured_draw(backend, conditions, depth.WINDOWS['Q4'], seeds)
    assert y.shape == (2, 4, 32, 32)
    assert [c for _, c, _ in trace] == [3] * 15 + [2] * 5
    assert not torch.equal(y[0], y[1])
    assert backend.model.core_loops == 3


def test_placement_metrics_and_pairs():
    import numpy as np
    import temporal_loop_placement as placement

    image = np.array([[[0, 0, 0, 255], [0, 0, 0, 0]]], dtype=np.uint8)
    base = np.array([[[255, 0, 0, 255], [255, 255, 255, 255]]], dtype=np.uint8)
    x = np.array([2., 0.])
    r = placement.metrics(x, image, np.zeros(2), base)
    assert (r['alpha_xor_px'], r['common_rgb_mae'], r['endpoint_mse']) == (1, 85., 2.)
    assert placement.metrics(x, image, x, np.zeros_like(base))['common_rgb_mae'] is None
    placement.report(HERE / 'placement.csv')  # checks prompt/seed keys despite the reversed second block
    with (HERE / 'placement.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert [sum(r['alpha_xor_px'] == '0' for r in rows if r['quarter'] == q)
            for q in ('Q1', 'Q2', 'Q3', 'Q4')] == [3, 10, 43, 63]
