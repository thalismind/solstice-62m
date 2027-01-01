"""CPU stubs only: DSS search, constraints, gradients and frozen replay."""
import json
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fit_solver as S
import generate as G
from test_fit_solver import Encoder, Regular


@pytest.mark.parametrize("steps,guidance,budget", [(2, 4., 3), (4, 4., 7), (9, 4., 15), (11, 4., 19), (11, 1., 11)])
def test_dss_grid_euler_initialization_cfg_self_conditioning_and_time_grad(steps, guidance, budget):
    uniform = torch.linspace(1, 0, steps + 1).tolist()
    grid = S.DSSGrid(uniform, guidance, "cpu")
    times = grid()
    assert times.tolist() == uniform
    rows = G.DSSRows(torch.zeros(G.DSSRows.width(i, steps)) for i in range(steps - 1))
    c, u = Encoder().encode("blue hat")
    base, short = Regular(), Regular()
    expected = G.sample(base, c, u, steps, guidance, 5)
    actual = G._sample(short, c, u, steps, guidance, 5, timesteps=times, solver_rows=rows)
    torch.testing.assert_close(actual, expected)
    assert len(short.calls) == len(base.calls) == budget
    for (x, t, sc, grad), (y, s, prev, _) in zip(short.calls, base.calls):
        assert grad and t.item() == s > 0
        torch.testing.assert_close(x, y)
        torch.testing.assert_close(sc, prev)
    actual.square().mean().backward()
    for param in grid.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    with torch.no_grad():
        for param in grid.parameters():
            param.add_(torch.linspace(-1., 1., len(param)))
    shifted = G.validate_timesteps(grid().tolist(), steps, "euler", False, guidance)
    assert shifted != uniform and G.evaluation_count(shifted, "euler", False, guidance) == budget


def test_dss_tiny_terminal_gap_survives_normalization_and_backward():
    grid = S.DSSGrid([1., .5, 0.], 1., "cpu")
    with torch.no_grad():
        grid.logits[0].copy_(torch.tensor([0., -40.]))
    t = grid()[1]
    # 1 - softmax([0, -40])[0] rounds to zero even in float64.
    assert t.item() == pytest.approx(torch.exp(torch.tensor(-40.)).item(), rel=1e-6, abs=0.)
    t.backward()
    assert grid.logits[0].grad[0] < 0 < grid.logits[0].grad[1]


def test_dss_full_time_derivative_through_model_and_both_increments():
    backend = G.TorchBackend.__new__(G.TorchBackend)
    backend.engine = None
    backend.device = torch.device("cpu")
    backend.guided = backend.cuda_graph = backend.self_cond = False
    backend._forward = lambda x, tt, *rest: tt.square()[:, None, None, None].expand_as(x)
    c, u = Encoder().encode("")
    grid = S.DSSGrid([1., .5, 0.], 1., "cpu")
    out = G._sample(backend, c, u, 2, 1., 1, timesteps=grid(), solver_rows=G.DSSRows([torch.empty(0)]))
    out.mean().backward()
    # x_end = noise + t - 1 - t^3. At t=.5, dx/dt=.25 and dt/dlogits=(-.25,.25).
    torch.testing.assert_close(grid.logits[0].grad, torch.tensor([-.0625, .0625], dtype=torch.float64))


def test_torch_backend_keeps_model_time_derivative_independent_of_step_size():
    backend = G.TorchBackend.__new__(G.TorchBackend)
    backend.engine = None
    backend.device = torch.device("cpu")
    backend.guided = backend.cuda_graph = False
    backend._forward = lambda x, tt, *rest: tt.square()
    t = torch.tensor(.25, requires_grad=True)
    out = backend.call(torch.zeros(3), t, (None, None, None), 4.)
    out.sum().backward()
    assert t.grad.item() == 1.5


def test_dss_residual_increment_last_history_cut_and_terminal_euler():
    assert [G.DSSRows.width(i, 6) for i in range(5)] == [0, 1, 2, 3, 1]
    assert G.DSSRows.width(5, 7) == 5
    backend = Regular()
    backend.self_cond = False
    c, u = Encoder().encode("")
    rows = G.DSSRows([torch.empty(0), torch.tensor([-.5], requires_grad=True),
                      torch.tensor([.25], requires_grad=True)])
    times = [1., .75, .5, .25, 0.]
    actual = G._sample(backend, c, u, 4, 1., 2, timesteps=times, solver_rows=rows)
    x = backend.calls[0][0]
    v0 = .25 * x + 1.
    x = x - .25 * v0
    v1 = .25 * x + .75 ** 2
    x = x - .25 * (1.5 * v1 - .5 * v0)
    v2 = .25 * x + .5 ** 2
    x = x - .25 * (.75 * v2 + .25 * v1)
    torch.testing.assert_close(actual, x - .25 * (.25 * x + .25 ** 2))
    actual.mean().backward()
    assert all(torch.isfinite(row.grad).all() and row.grad.abs().sum() > 0 for row in rows[1:])
    assert [call[1] for call in backend.calls] == times[:-1]


@pytest.mark.parametrize("bad", [[1., .9, .25, 0.], [1., .5, .5, 0.], [1., .6, .1, .01],
                                 [1., float("nan"), .1, 0.]])
def test_dss_bad_search_grid_rejected_before_forward(bad):
    backend = Regular()
    c, u = Encoder().encode("hat")
    with pytest.raises(ValueError, match="timesteps"):
        G._sample(backend, c, u, 3, 4., 1, timesteps=torch.tensor(bad, requires_grad=True),
                  solver_rows=G.DSSRows([torch.empty(0), torch.zeros(1)]))
    assert not backend.calls


@pytest.mark.parametrize("steps,budget", [(9, 15), (11, 19)])
def test_dss_cfg_boundary_trace_survives_json_replay(steps, budget, tmp_path):
    backend = Regular()
    c, u = Encoder().encode("hat")
    ckpt, path = tmp_path / "m.safetensors", tmp_path / "times.json"
    ckpt.write_bytes(b"teacher")
    times = torch.linspace(1, 0, steps + 1)
    # Float32 rounds the Python cutoff UP. Exactly three points must stay above it.
    times[2] = G.CFG_CUTOFF
    times[3] = torch.nextafter(times[2], times[-1])
    assert times[2].item() > G.CFG_CUTOFF > times[3].item()
    rows = G.DSSRows(torch.zeros(G.DSSRows.width(i, steps)) for i in range(steps - 1))
    expected = G._sample(backend, c, u, steps, 4., 1, timesteps=times.requires_grad_(), solver_rows=rows)
    trace = times[:3].tolist() + [t for t in times[3:-1].tolist() for _ in range(2)]
    assert len(trace) == budget and [t.item() for _, t, _, _ in backend.calls] == trace
    backend.calls.clear()
    path.write_text(json.dumps(dict(format=G.DSS_FORMAT, mode="times", steps=steps, sampler="euler",
                                    guidance=4., noise_device="cpu", checkpoint_sha256=G.file_sha256(ckpt),
                                    text_encoder=G.DEFAULT_TEXT_ENCODER, evaluations_per_sprite=budget,
                                    encoder_revision=G.TEXT_ENCODERS[G.DEFAULT_TEXT_ENCODER][1],
                                    timesteps=times.tolist(), rows=[r.tolist() for r in rows])))
    knots, replay = G.load_schedule(None, path, ckpt, steps, "euler", 4., backend, {}, None, None, None, None)
    actual = G.sample(backend, c, u, steps, 4., 1, timesteps=knots, solver_rows=replay)
    assert [t for _, t, _, _ in backend.calls] == trace
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("mode", ["times", "coefficients", "joint"])
def test_dss_cli_isolated_arms_controls_and_round_trip(mode, tmp_path, monkeypatch):
    backend = Regular()
    monkeypatch.setattr(G, "make_backend", lambda *a, **kw: backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    ckpt, dev, validation, path = (tmp_path / name for name in ("m.safetensors", "dev", "validation", "dss.json"))
    ckpt.write_bytes(b"teacher")
    dev.write_text("hat\npear\nfox\n")
    validation.write_text("red potion\n")
    argv = ["fit_solver.py", str(ckpt), "--steps", "3", "--device", "cpu", "--pack", "2", "--epochs", "1",
            "--dss", mode, "--output", str(path), "--prompts-file", str(dev), "--seeds", "2"]
    valid = ["--validation-prompts", str(validation), "--validation-seeds", "21"]
    for extra in ([], valid + ["--timesteps", "grid.json"],
                  ["--validation-prompts", str(dev), "--validation-seeds", "21"],
                  ["--validation-prompts", str(validation), "--validation-seeds", "2"]):
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            S.main()
    assert not backend.calls
    fitted = []
    fit = S.fit_dss
    cache = S.F.reference_batches

    def check_split(backend, encoder, prompts, seeds, *args, **kwargs):
        if not fitted:
            assert prompts == ["hat", "pear", "fox"] and seeds == [2] and kwargs["for_grad"]
        else:
            assert prompts == ["red potion"] and seeds == [21] and not kwargs["for_grad"]
        return cache(backend, encoder, prompts, seeds, *args, **kwargs)

    def capture(*args):
        result = fit(*args)
        fitted.append(result)
        return result

    monkeypatch.setattr(S.F, "reference_batches", check_split)
    monkeypatch.setattr(S, "fit_dss", capture)
    monkeypatch.setattr(sys, "argv", argv + valid)
    S.main()
    data = json.loads(path.read_text())
    assert data["format"] == "solstice-dss-v1" and data["mode"] == mode
    assert data["updates"] == 2 and data["evaluations_per_sprite"] == 5 and data["matched_heun_steps"] == 2
    assert data["objective"] == "endpoint_mse" and data["initialization"] == "uniform_euler"
    assert data["grid_sha256"] is None
    assert data["validation_sha256"] == G.file_sha256(validation) and data["validation_seeds"] == [21]
    assert (data["timesteps"] == torch.linspace(1, 0, 4).tolist()) == (mode == "coefficients")
    assert (data["rows"] == [[], [0.]]) == (mode == "times")
    for scores in (data["dev_mse"], data["validation_mse"]):
        assert set(scores) == {"fixed_euler", "uniform_euler", "uniform_heun", "dss_" + mode}
        if mode == "times":
            assert scores["fixed_euler"] == scores["dss_times"]
        if mode == "coefficients":
            assert scores["fixed_euler"] == scores["uniform_euler"]
    assert all(not p.requires_grad and p.grad is None for p in backend.model.parameters())
    # All ablations: three reference packs, two updates, four independent scores per pack.
    assert len(backend.calls) == 3 * data["reference_evaluations_per_sprite"] + (2 + 4 * 3) * 5
    assert sum(grad for _, _, _, grad in backend.calls) == 2 * 5
    assert all(torch.is_tensor(t) == (mode != "coefficients") for _, t, _, grad in backend.calls if grad)
    settings = {}

    def load():
        return G.load_schedule(None, path, ckpt, 3, "euler", 4., backend, settings, None, None, None, None)

    times, rows = load()
    assert settings["solver_name"] == "DSS" and settings["solver_sha256"] == G.file_sha256(path)
    assert isinstance(rows, G.DSSRows) and times == fitted[0][0]
    c, u = Encoder().encode("red potion")
    expected = G._sample(backend, c, u, 3, 4., 21, timesteps=torch.tensor(times, requires_grad=True),
                         solver_rows=fitted[0][1])
    backend.calls.clear()
    actual = G.sample(backend, c, u, 3, 4., 21, timesteps=times, solver_rows=rows)
    assert expected.requires_grad and not actual.requires_grad and len(backend.calls) == 5
    torch.testing.assert_close(expected, actual)
    png = tmp_path / "dss.png"
    backend.calls.clear()
    monkeypatch.setattr(sys, "argv", ["generate.py", str(ckpt), "--steps", "3", "--sampler", "euler",
                                      "--solver", str(path), "--device", "cpu", "--prompt", "fox", "--output", str(png)])
    G.main()
    with Image.open(png) as image:
        meta = G.parse_a1111_parameters(image.info["parameters"])
        assert meta["DSS SHA256"] == G.file_sha256(path) and "BNS SHA256" not in meta
    packed = G.generate_many(["fox", "fox"], ckpt, steps=3, sampler="euler", solver=path, pack=1, device="cpu")
    assert packed[0][-1].tobytes() == packed[1][-1].tobytes() and len(backend.calls) == 15
    for flag in ("cuda_graph", "compiled"):
        setattr(backend, flag, True)
        with pytest.raises(ValueError, match="eager"):
            load()
        setattr(backend, flag, False)
    for bad in (dict(format="solstice-bns-fixed-v1"), dict(mode="other"), dict(evaluations_per_sprite=4),
                dict(noise_device="cuda"), dict(timesteps=[1., .6, .25, 0.]),
                dict(rows=[[], [True]]), dict(rows=[[], [float("inf")]]), dict(rows=[[], [0., 1.]]),
                dict(mode="coefficients", timesteps=[1., .625, .25, 0.]), dict(mode="times", rows=[[], [.5]]),
                dict(timesteps=[1., .875, .25, 0.]), dict(checkpoint_sha256="wrong")):
        path.write_text(json.dumps(dict(data, **bad)))
        with pytest.raises(ValueError):
            load()
    assert len(backend.calls) == 15
