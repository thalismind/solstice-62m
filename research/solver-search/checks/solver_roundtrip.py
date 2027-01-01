"""Both Regular budgets through the public fitters and replay, with CPU test doubles only."""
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
from test_fit_solver import Encoder


class Field(torch.nn.Module):
    """Observe calls after TorchBackend has expanded model time, including both CFG branches."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.25))
        self.calls = []
        self.time_grads = []

    def forward(self, x, t, pool, tokens, mask, w, sc, core_loops=None):
        assert x.shape == (8, 4, 32, 32) and t.shape == (8,) and t.dtype == torch.float32
        assert core_loops is None and w is None and t[0] > 0
        conditional = bool(tokens[0, 0, 0])  # Encoder maps only the empty string to 0 in this fixture.
        self.calls.append((t[0].item(), conditional, torch.is_grad_enabled()))
        if t.requires_grad:
            t.register_hook(self.time_grads.append)
        bias = pool[:, 0, None, None, None]
        return self.weight * x + t[:, None, None, None].square() + bias + (0 if sc is None else .125 * sc)


def check_trace(calls, steps, budget, *, grad=False):
    points = [t for t, cond, _ in calls if cond]
    assert len(points) == steps and len(calls) == budget
    assert points[0] == 1. and all(a > b for a, b in zip(points, points[1:] + [0.]))
    assert calls == [(t, cond, grad) for t in points for cond in ([True, False] if t <= .75 + 1e-5 else [True])]
    return points + [0.]


@pytest.mark.parametrize("steps,budget", [(11, 19), (9, 15)])
def test_fitted_controls_at_matched_budgets(steps, budget, monkeypatch, tmp_path):
    backend = G.TorchBackend.__new__(G.TorchBackend)
    backend.device = torch.device("cpu")
    backend.engine = None
    backend.cuda_graph = backend.compiled = backend.guided = False
    backend.steps, backend.sampler, backend.self_cond = 30, "heun", True
    backend.model = field = Field().eval().requires_grad_(False)
    monkeypatch.setattr(G, "make_backend", lambda *a, **kw: backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    ckpt, dev, val, grid = (tmp_path / name for name in ("stub.safetensors", "dev", "val", "grid.json"))
    ckpt.write_bytes(b"stub")
    dev.write_text("".join(f"dev {i}\n" for i in range(32)))
    val.write_text("".join(f"validation {i}\n" for i in range(8)))
    common = [str(ckpt), "--device", "cpu", "--steps", str(steps), "--guidance", "4", "--pack", "8",
              "--text-encoder", "prism-60m", "--prompts-file", str(dev), "--seeds", "501", "502", "503", "504"]
    monkeypatch.setattr(sys, "argv", ["fit_timesteps.py", *common, "--reference", str(ckpt), "--sampler", "euler",
                                      "--sweeps", "2", "--shifts", ".8", ".95", "1.05", "1.25", "--output", str(grid)])
    F.main()
    search = json.loads(grid.read_text())
    assert len(field.calls) == 16 * (103 + search["candidates"] * budget)
    for start in range(16 * 103, len(field.calls), budget):
        check_trace(field.calls[start:start + budget], steps, budget)
    logging.info("budget=%d search=%d reference=%d pack forwards", budget, 16 * search["candidates"] * budget, 16 * 103)
    c, u = Encoder().encode_many(G.read_prompts(val))

    def replay(knots, rows=None):
        field.calls.clear()
        raw = G.sample(backend, c, u, steps, 4., 601, batch=8, seeds=[601] * 8, timesteps=knots, solver_rows=rows)
        assert check_trace(field.calls, steps, budget) == list(knots)
        assert torch.isfinite(raw).all()
        return raw

    replay(search["shifted_timesteps"])
    fitted = G.load_timesteps(grid, ckpt, steps, "euler", 4., False)
    replay(fitted)
    uniform = torch.linspace(1, 0, steps + 1).tolist()
    original = S.optimize
    final = {}

    def observe(backend, batches, schedule, rows, params, epochs, lr):
        assert len(batches) == 16 and len(field.calls) == 16 * 103
        field.calls.clear()
        original(backend, batches, schedule, rows, params, epochs, lr)
        assert len(field.calls) == 16 * budget
        for start in range(0, len(field.calls), budget):
            knots = check_trace(field.calls[start:start + budget], steps, budget, grad=True)
            if start == 0:
                assert knots == (fitted if arm == "bns_fitted" else uniform)
        # optimize checks finite gradients before every step. Also catch disconnected families.
        for param in params:
            assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
        assert not field.training and not field.weight.requires_grad and field.weight.grad is None
        assert field.weight.item() == .25
        if arm in ("times", "joint"):
            assert len(field.time_grads) == 16 * budget
            grads = torch.stack(field.time_grads)
            assert torch.isfinite(grads).all() and grads.abs().sum() > 0
        else:
            assert not field.time_grads
        final.update(times=schedule(), rows=rows)

    monkeypatch.setattr(S, "optimize", observe)
    arms = {"bns_uniform": [], "bns_fitted": ["--timesteps", str(grid)]}
    arms.update({mode: ["--dss", mode] for mode in ("times", "coefficients", "joint")})
    for arm, flags in arms.items():
        field.calls.clear()
        field.time_grads.clear()
        field.train().requires_grad_(True)  # the fitter must freeze it
        path = tmp_path / f"{arm}.json"
        monkeypatch.setattr(sys, "argv", ["fit_solver.py", *common, *flags, "--epochs", "1", "--lr", "1e-4",
                                          "--validation-prompts", str(val), "--validation-seeds", "601", "--output", str(path)])
        S.main()
        record = json.loads(path.read_text())
        assert record["updates"] == 16 and record["reference_evaluations_per_sprite"] == 103
        assert record["grid_sha256"] == (G.file_sha256(grid) if arm == "bns_fitted" else None)
        assert record["validation_sha256"] == G.file_sha256(val) and record["validation_seeds"] == [601]
        assert len(field.calls) == 16 * budget + 103 + 17 * len(record["dev_mse"]) * budget
        knots, rows = G.load_schedule(None, path, ckpt, steps, "euler", 4., backend, {}, "prism-60m", None, None, "torch")
        assert knots == list(final["times"])
        expected = replay(final["times"], final["rows"])
        actual = replay(knots, rows)
        assert torch.equal(actual, expected)
        assert torch.equal(actual, replay(knots)) == (arm == "times")
        logging.info("%s %d+%d: 16 backwards, %d grad forwards, %d reference forwards; raw replay exact",
                     arm, steps, budget - steps, 16 * budget, 17 * 103)
