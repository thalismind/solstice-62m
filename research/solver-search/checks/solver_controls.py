"""Cross-solver Regular CFG-4 contracts. Synthetic CPU inputs only, no benchmark driver."""
import json
import logging
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fit_solver as S
import fit_timesteps as F
import generate as G


class Backend:
    device = torch.device("cpu")
    guided = False
    self_cond = True

    def __init__(self):
        self.calls = []

    def call(self, x, t, condition, guidance, sc):
        marker = condition[0][0].item()
        assert guidance == 4. and condition[0].shape == (len(x),)
        assert torch.all(condition[0] == marker)
        self.calls.append((t, x.clone(), marker, sc))
        return torch.full_like(x, marker)


def cond(value):
    return (torch.tensor([value]),)


@pytest.mark.parametrize("budget,conditional,unconditional,heun,fireflow", [(19, 11, 8, 6, 10), (15, 9, 6, 5, 8)])
def test_matched_branch_traces_and_shared_noise(budget, conditional, unconditional, heun, fireflow):
    assert S.matched_heun(budget, conditional, 4.) == heun
    noise = None
    for arm in ("euler", "heun", "fireflow", "unip", "unipc", "bns", "dss", "reference"):
        steps = {"heun": heun, "fireflow": fireflow, "reference": 30}.get(arm, conditional)
        sampler = {"reference": "heun", "bns": "euler", "dss": "euler"}.get(arm, arm)
        grid = torch.linspace(1, 0, steps + 1, dtype=torch.float32).tolist()
        if sampler == "heun":
            points = [1.] + [t for t in grid[1:-1] for _ in range(2)]
        elif sampler == "fireflow":
            points = [1.] + [(a + b) / 2 for a, b in zip(grid, grid[1:])]
        else:
            points = grid[:-1]
        kwargs = {}
        if arm == "bns":
            kwargs.update(timesteps=grid, solver_rows=S.euler_rows(grid, "cpu"))
        if arm == "dss":
            rows = G.DSSRows(torch.zeros(i) for i in range(steps - 1))
            rows[3][0] = -.5  # Mix across the CFG boundary. SC must still see the unmixed velocity.
            kwargs.update(timesteps=grid, solver_rows=rows)
        backend = Backend()
        # Same seed per row, unlike sample's default seed + i. Backend returns the branch marker as v.
        result = G.sample(backend, cond(.25), cond(0.), steps, 4., 11, sampler,
                          batch=8, seeds=[11] * 8, **kwargs)
        assert not result.requires_grad and torch.isfinite(result).all()
        calls = backend.calls
        if noise is None:
            noise = calls[0][1][:1]
        assert torch.equal(calls[0][1], noise.expand_as(result))
        counts = (59, 44) if arm == "reference" else (conditional, unconditional)
        assert (len(points), len(calls) - len(points)) == counts
        assert len(calls) == (103 if arm == "reference" else budget)
        assert G.evaluation_count(grid, sampler, False, 4.) == len(calls)
        expected_sc = None
        branches = iter(calls)
        for t in points:
            time, x, marker, sc = next(branches)
            assert time == t > 0 and marker == .25
            if expected_sc is None:
                assert sc is None
            else:
                assert torch.equal(sc, expected_sc)
            v = .25
            if t <= .75 + 1e-5:
                other_time, other_x, other_marker, other_sc = next(branches)
                assert other_time == t and other_marker == 0. and torch.equal(x, other_x)
                assert torch.equal(sc, other_sc)
                v = 1.
            expected_sc = (x - t * v).clamp(-1, 1)
        assert next(branches, None) is None
        n_cond = sum(marker == .25 for _, _, marker, _ in calls)
        logging.info("%s %d steps: %d conditional + %d unconditional", arm, steps, n_cond, len(calls) - n_cond)


@pytest.mark.parametrize("steps,budget,excluded", [(11, 19, 1.25), (9, 15, .8)])
def test_equal_budget_shifts_and_same_grid_serialized_replay(tmp_path, steps, budget, excluded):
    # Prefer the first feasible nonuniform grid. Observe actual search candidates, not just final stats.
    seen = []

    def score(times):
        assert times[0] == 1. and times[-1] == 0.
        assert torch.all(torch.tensor(times, dtype=torch.float32).diff() < 0)
        assert G.evaluation_count(times, "euler", False, 4.) == budget
        seen.append(times)
        return float(len(seen) == 1)

    shifts = [.8, .95, 1.05, 1.25]
    grids, stats = F.fit_grid(score, steps, "euler", False, 4., shifts, 2)
    uniform = grids["uniform"]
    for shift in shifts:
        shifted = torch.tensor([shift * t / (1 - t + shift * t) for t in uniform], dtype=torch.float32).tolist()
        assert (shifted in seen) == (shift != excluded)
    assert stats["evaluations_per_sprite"] == budget
    assert grids["fitted"] == grids["shifted"] != uniform
    times = grids["fitted"]
    backend = Backend()
    ckpt = tmp_path / "teacher.safetensors"
    ckpt.write_bytes(b"fixture")
    record = dict(checkpoint_sha256=G.file_sha256(ckpt), steps=steps, guidance=4., sampler="euler",
                  evaluations_per_sprite=budget, timesteps=times)
    grid, solver = tmp_path / "times.json", tmp_path / "solver.json"
    grid.write_text(json.dumps(dict(record, format="solstice-timesteps-v1")))
    rows = [r.detach() for r in S.euler_rows(times, backend.device)]
    rows[-1][0] = .875  # distinguish replay from silently dropping the rows
    solver.write_text(json.dumps(dict(record, format="solstice-bns-fixed-v1", rows=[r.tolist() for r in rows],
                                      text_encoder="prism-60m", encoder_revision=G.TEXT_ENCODERS["prism-60m"][1],
                                      grid_sha256=G.file_sha256(grid))))
    settings = {}
    args = (ckpt, steps, "euler", 4., backend, settings, "prism-60m", None, None, "torch")
    dss = tmp_path / "dss.json"
    dss.write_text(json.dumps(dict(record, format=G.DSS_FORMAT, mode="times", noise_device="cpu",
                                   rows=[[0.] * i for i in range(steps - 1)], text_encoder="prism-60m",
                                   encoder_revision=G.TEXT_ENCODERS["prism-60m"][1])))
    knots, residual = G.load_schedule(None, dss, *args)
    assert isinstance(residual, G.DSSRows) and knots == times
    assert settings == dict(timesteps=times, solver_sha256=G.file_sha256(dss), solver_name="DSS")
    loaded, replay = G.load_schedule(None, solver, *args)
    assert not isinstance(replay, G.DSSRows)
    assert settings == dict(timesteps=times, solver_sha256=G.file_sha256(solver))
    fixed, empty = G.load_schedule(grid, None, *args)
    assert fixed == loaded == times and empty is None and settings == dict(timesteps=times)
    outputs = []
    for knots, coefficients in ((times, rows), (loaded, replay), (fixed, empty), (times, residual)):
        backend.calls.clear()
        outputs.append(G.sample(backend, cond(.25), cond(0.), steps, 4., 11, "euler",
                                timesteps=knots, solver_rows=coefficients))
        assert len(backend.calls) == budget
        assert [t for t, _, marker, _ in backend.calls if marker == .25] == times[:-1]
    assert torch.equal(outputs[0], outputs[1]) and not torch.equal(outputs[1], outputs[2])
    assert torch.equal(outputs[2], outputs[3])  # DSS times-only is Euler, not the absolute BNS solve.
    for sampler in ("unip", "unipc"):
        with pytest.raises(ValueError, match="sampler"):
            G.load_timesteps(grid, ckpt, steps, sampler, 4., False)


@pytest.mark.parametrize("sampler", ["unip", "unipc", "heun", "fireflow"])
def test_no_solver_dispatch_collision(sampler, monkeypatch, capsys):
    backend = Backend()
    grid = [1., .5, 0.]
    for rows in (S.euler_rows(grid, backend.device), G.DSSRows([torch.empty(0)])):
        with pytest.raises(ValueError, match="Euler"):
            G.sample(backend, cond(.25), cond(0.), 2, 4., 1, sampler, timesteps=grid, solver_rows=rows)
        with pytest.raises(ValueError, match="Euler"):
            G._integrate(backend, torch.zeros(1), grid, sampler, cond(.25), cond(0.), 4., solver_rows=rows)
    assert not backend.calls
    argv = ["generate.py", "x.safetensors", "--prompt", "key", "--solver", "missing.json"]
    monkeypatch.setattr(sys, "argv", argv + ["--sampler", sampler])
    with pytest.raises(SystemExit):
        G.main()
    assert "--solver requires --sampler euler" in capsys.readouterr().err


@pytest.mark.parametrize("options,missing", [(["--steps", "11"], "--sampler euler"),
                                              (["--sampler", "euler"], "--steps"),
                                              (["--sampler", "euler", "--steps", "0"], "--steps")])
def test_solver_cli_rejects_implicit_defaults(options, missing, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["generate.py", "x.safetensors", "--prompt", "key",
                                      "--solver", "missing.json", *options])
    with pytest.raises(SystemExit):
        G.main()
    assert f"--solver requires {missing}" in capsys.readouterr().err


def test_cli_rejects_two_grids(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["generate.py", "x.safetensors", "--prompt", "key", "--sampler", "euler",
                                      "--solver", "solver.json", "--timesteps", "times.json"])
    with pytest.raises(SystemExit):
        G.main()
    error = capsys.readouterr().err
    assert "--solver" in error and "--timesteps" in error
