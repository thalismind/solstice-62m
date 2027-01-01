"""CPU stand-ins for fixed-grid BNS fitting and replay. No weights or network."""
import json
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fit_solver as S
import fit_timesteps as F
import generate as G
from test_generate_many import FakeEncoder


class Regular:
    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 6
    sampler = "heun"

    def __init__(self):
        self.model = torch.nn.Linear(1, 1)
        self.calls = []

    def call(self, x, t, condition, guidance, sc=None):
        self.calls.append((x.detach().clone(), t, sc, torch.is_grad_enabled()))
        bias = condition[0].mean((1, 2)).view(-1, 1, 1, 1)
        return .25 * x + t ** 2 + bias + (0 if sc is None else .125 * sc)


class Encoder(FakeEncoder):
    @torch.inference_mode()
    def encode_many(self, prompts):
        return super().encode_many(prompts)


@pytest.mark.parametrize("guidance", [1., 4.])
def test_euler_initialization_exact_noise_cfg_and_self_conditioning(guidance):
    times = [1., .75, .375, .125, 0.]
    c, u = Encoder().encode_many(["cat", "hat"])
    args = dict(steps=4, guidance=guidance, seed=1, batch=2, seeds=[1, 9], timesteps=times)
    base, candidate = Regular(), Regular()
    rows = S.euler_rows(times, candidate.device)
    expected = G.sample(base, c, u, **args)
    actual = G.sample(candidate, c, u, solver_rows=rows, **args)
    assert not actual.requires_grad and torch.equal(expected, actual)
    assert len(base.calls) == len(candidate.calls) == G.evaluation_count(times, "euler", False, guidance)
    for (x, t, sc, _), (y, s, other, grad) in zip(base.calls, candidate.calls):
        assert not grad and t == s > 0 and torch.equal(x, y)
        assert (sc is None and other is None) or torch.equal(sc, other)


def test_documented_budget_matches_backend_calls():
    c, u = FakeEncoder().encode("fox")
    assert S.matched_heun(19, 11, 4.) == 6
    for sampler, steps in (("euler", 11), ("heun", 6)):
        times = torch.linspace(1, 0, steps + 1).tolist()
        rows = S.euler_rows(times, "cpu") if sampler == "euler" else None
        backend = Regular()
        G.sample(backend, c, u, steps, 4., 1, sampler, timesteps=times, solver_rows=rows)
        assert len(backend.calls) == G.evaluation_count(times, sampler, False, 4.) == 19


def test_absolute_rows_and_terminal_euler_keep_gradient_path():
    # With empty conditioning and no SC, v(x,t) = .25*x + t^2.
    backend = Regular()
    backend.self_cond = False
    c, u = FakeEncoder().encode("")
    rows = [torch.tensor([.5, -.125], requires_grad=True), torch.tensor([2., -.25, .5], requires_grad=True)]
    out = G._sample(backend, c, u, 3, 1., 2, timesteps=[1., .75, .25, 0.], solver_rows=rows)
    noise = backend.calls[0][0]
    v0 = .25 * noise + 1.
    x1 = .5 * noise - .125 * v0
    v1 = .25 * x1 + .75 ** 2
    x2 = 2. * noise - .25 * v0 + .5 * v1
    torch.testing.assert_close(out, x2 - .25 * (.25 * x2 + .25 ** 2))
    out.square().mean().backward()
    assert all(r.grad is not None and torch.isfinite(r.grad).all() and r.grad.abs().sum() > 0 for r in rows)
    assert [t for _, t, _, _ in backend.calls] == [1., .75, .25]


def test_fit_frozen_grid_then_replay(tmp_path, monkeypatch):
    backend = Regular()
    monkeypatch.setattr(G, "make_backend", lambda *a, **kw: backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    ckpt, dev, validation, grid, solver, png = (tmp_path / name for name in
        ("model.safetensors", "dev", "validation", "grid.json", "bns.json", "a.png"))
    ckpt.write_bytes(b"teacher")
    dev.write_text("cat\nred hat\npear\n")
    validation.write_text("fox\n")
    common = [str(ckpt), "--steps", "3", "--prompts-file", str(dev), "--seeds", "1", "--pack", "2",
              "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", ["fit_timesteps.py", *common, "--sampler", "euler", "--reference",
                                      str(ckpt), "--output", str(grid)])
    F.main()
    backend.calls.clear()
    argv = ["fit_solver.py", *common, "--timesteps", str(grid), "--epochs", "1", "--output", str(solver)]
    valid = ["--validation-prompts", str(validation), "--validation-seeds", "4"]
    for extra in ([], ["--validation-prompts", str(dev), "--validation-seeds", "4"],
                  ["--validation-prompts", str(validation), "--validation-seeds", "1"]):
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit):
            S.main()
    monkeypatch.setattr(sys, "argv", argv + valid)
    original = grid.read_bytes()
    grid_hash = G.file_sha256(grid)
    for key, bad in (("evaluations_per_sprite", 6), ("pack", 3), ("reference_steps", 4), ("seeds", [9])):
        grid.write_text(json.dumps(dict(json.loads(original), **{key: bad})))
        with pytest.raises(SystemExit):
            S.main()
    assert not backend.calls
    grid.write_bytes(original)
    fit = S.fit_rows
    fitted = []

    def replace_grid_during_fit(*args):
        grid.write_text("{}")
        fitted.extend(fit(*args))
        return fitted

    monkeypatch.setattr(S, "fit_rows", replace_grid_during_fit)
    S.main()
    data = json.loads(solver.read_text())
    assert data["timesteps"] == json.loads(original)["timesteps"] and data["grid_sha256"] == grid_hash
    assert data["updates"] == 2 and data["evaluations_per_sprite"] == 5 and data["matched_heun_steps"] == 2
    assert S.matched_heun(7, 4, 4.) is None
    assert data["validation_sha256"] == G.file_sha256(validation) and data["validation_seeds"] == [4]
    assert set(data["validation_mse"]) == {"fixed_euler", "uniform_euler", "bns", "uniform_heun"}
    assert data["rows"] != [r.tolist() for r in S.euler_rows(data["timesteps"], "cpu")]
    assert all(not p.requires_grad and p.grad is None for p in backend.model.parameters())
    # Three reference packs, two differentiable solver forwards, four controls/candidates on every pack.
    assert len(backend.calls) == 3 * data["reference_evaluations_per_sprite"] + (2 + 4 * 3) * 5
    assert sum(grad for _, _, _, grad in backend.calls) == 2 * 5
    # Compare raw validation endpoints, before rounding/clipping for a PNG.
    times, replay = G.load_schedule(None, solver, ckpt, 3, "euler", 4., backend, {}, None, None, None, None)
    c, u = FakeEncoder().encode("fox")
    expected = G._sample(backend, c, u, 3, 4., 4, timesteps=data["timesteps"],
                         solver_rows=[r.clone().requires_grad_() for r in fitted])
    actual = G.sample(backend, c, u, 3, 4., 4, timesteps=times, solver_rows=replay)
    assert expected.requires_grad and not actual.requires_grad and torch.equal(expected, actual)
    backend.calls.clear()
    monkeypatch.setattr(sys, "argv", ["generate.py", str(ckpt), "--solver", str(solver), "--steps", "3",
                                      "--sampler", "euler", "--prompt", "fox", "--output", str(png), "--device", "cpu"])
    G.main()
    with Image.open(png) as image:
        meta = G.parse_a1111_parameters(image.info["parameters"])
        assert meta["BNS SHA256"] == G.file_sha256(solver)
    assert len(backend.calls) == 5
    packed = G.generate_many(["fox", "fox"], ckpt, steps=3, sampler="euler", solver=solver, pack=1, device="cpu")
    assert len(backend.calls) == 15 and packed[0][-1].tobytes() == packed[1][-1].tobytes()
    for key, bad in [("format", "solstice-timesteps-v1"), ("checkpoint_sha256", "wrong"), ("steps", 4),
                     ("guidance", 1.), ("sampler", "heun"), ("text_encoder", "t5gemma"), ("encoder_revision", "x"),
                     ("evaluations_per_sprite", 6), ("timesteps", [1., .9, .4, 0.]), ("rows", []),
                     ("rows", [[1., 0., 0.], [1., 0., 0.]]), ("rows", [[1., False], [1., 0., 0.]]),
                     ("rows", [[1., float("nan")], [1., 0., 0.]])]:
        solver.write_text(json.dumps(dict(data, **{key: bad})))
        with pytest.raises(ValueError):
            G.generate("fox", ckpt, steps=3, sampler="euler", solver=solver, device="cpu")
    assert len(backend.calls) == 15


@pytest.mark.parametrize("option", [dict(guided=True), dict(sampler="heun"), dict(lora="extra"),
                                    dict(timesteps="grid"), dict(engine="flare"), dict(text_encoder_dtype="fp32")])
def test_unsupported_replay_rejected_before_reading_file(option):
    backend = Regular()
    backend.guided = option.pop("guided", False)
    args = dict(timesteps=None, solver="missing", checkpoint="model.safetensors", steps=3, sampler="euler",
                guidance=4., backend=backend, settings={}, text_encoder=None, text_encoder_dtype=None,
                lora=None, engine=None)
    with pytest.raises(ValueError, match="Regular"):
        G.load_schedule(**dict(args, **option))
