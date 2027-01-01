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


def test_warm_depth_route(toy):
    import adaptive_loop_warm as warm

    backend, (condition, empty) = toy
    route = warm.DepthRoute(backend)
    data = torch.randn(64, 4, 32, 32), (tuple(t.expand(32, *t.shape[1:]) for t in condition), empty)
    original = backend.graphs
    for arm, steps in warm.ARMS.items():
        trace = []

        def record(model, args):
            assert backend.graphs is route.graphs[model.core_loops]
            trace.append(model.core_loops)

        with backend.model.register_forward_pre_hook(record):
            route.solver(data, 48, 1, arm)()
        assert trace == ([3] * 15 + [2] * 5 if arm == 'Q4' else [3] * steps)
        assert backend.graphs is original and backend.model.core_loops == 3
    assert route.graphs[2] is not original
    with pytest.raises(ValueError, match='crosses'):
        route.solver(data, 17, 16, 'F20')


def test_warm_matching():
    import adaptive_loop_warm as warm

    def trials(start, **times):
        return [dict(block=i, mode=m, batch=b, arm=a, repeat=j, seconds=times[a])
                for i in (start, start + 1) for m, b, a in warm.plan(i) for j in range(warm.REPEATS[b])]

    for block in (0, 2):
        assert warm.plan(block) == warm.plan(block + 1)[::-1]
    discovery = warm.phase(trials(0, F20=106, Q4=100, F19=102, F18=98))
    assert all(r['matched'] and r['control'] == 'F19' for r in discovery.values())
    confirmation = warm.phase(trials(2, F20=106, Q4=99, F19=101, F18=98), discovery)
    assert all(not r['matched'] and r['control'] == 'F19' for r in confirmation.values())
    for change in (dict(F20=100), dict(F18=101), dict(F19=103, F18=96), dict(F18=102)):
        times = dict(F20=106, Q4=100, F19=102, F18=98) | change
        assert not warm.phase(trials(0, **times))['graph', 1]['matched']


def test_warm_records(capsys):
    import adaptive_loop_warm as warm

    warm.report(HERE)
    output = capsys.readouterr().out
    assert output.count(' matched') == 8
    assert output.count('Q4 64 unchanged') == 2
    assert output.count('F19 lower: 48') == 2
    with (HERE / 'warm_pairs.csv').open() as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 384
    for i, row in enumerate(pairs):
        p = warm.PROMPTS[i % 32]
        assert (row['design'], row['family']) == (p['design'], p['family'])
        assert int(row['block']) == (i // 32) % 2
        assert int(row['shared_px']) > 0
        assert int(row['alpha_xor_px']) == int(row['reference_px']) + int(row['foreground_px']) - 2 * int(row['shared_px'])
    with (HERE / 'placement.csv').open() as f:
        prior = [r for r in csv.DictReader(f) if r['quarter'] == 'Q4' and int(r['alpha_xor_px'])]
    assert [(r['design'], r['seed'], r['reference_px'], r['foreground_px']) for r in prior] == [
        ('bicycle', '3014656', '407', '408')]
    assert [(r['batch'], r['reference_px'], r['foreground_px'], r['alpha_xor_px']) for r in pairs
            if r['arm'] == 'Q4' and r['seed'] == '3014656'] == [('1', '411', '411', '0'), ('16', '411', '411', '0')]
