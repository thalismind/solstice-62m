"""generate.py --engine {torch,onnx,flare} on the CPU: the engine follows the file type unless given, and a mismatch
is an error. --engine flare without the solstice_flare package, off Linux or off a CUDA card falls back to torch with a
reason; with an engine, sample() hands plain Euler runs of a guidance-distilled model to engine.sample and everything
else (palette hooks, reference pictures, Heun) to the step-by-step path. No downloads, no GPU.

    python -m pytest tests/test_generate_engine.py -q
"""
import builtins
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate as G  # noqa: E402


def conditions():
    c = (torch.full((1, 4, 8), 0.2), torch.ones(1, 4, dtype=torch.bool), torch.zeros(1, 8))
    u = (torch.zeros(1, 4, 8), torch.ones(1, 4, dtype=torch.bool), torch.zeros(1, 8))
    return c, u


class StepModel:
    """A guidance-distilled stand-in: velocity of x0 = tanh(0.7 x + cond)."""
    guided = True
    self_cond = False
    sc_input = True

    def __init__(self, engine=None):
        self.device = torch.device("cpu")
        self.engine = engine
        self.calls = 0

    def call(self, x, t, condition, guidance, sc=None):
        if self.engine is not None and sc is None:
            return self.engine.call(x, t, condition, guidance)
        self.calls += 1
        return velocity(x, t, condition)


def velocity(x, t, condition):
    return (x - torch.tanh(0.7 * x + condition[0].mean())) / max(t, 0.05)


class FakeEngine:
    """Flare's interface, computing the same maths as StepModel."""

    def __init__(self):
        self.samples, self.calls = [], 0

    def sample(self, noise, tokens, mask, pool, guidance, steps=None, times=None):
        self.samples.append(list(times))
        x = noise
        for t0, t1 in zip(times, times[1:]):
            x = x + (t1 - t0) * velocity(x, t0, (tokens, mask, pool))
        return x

    def call(self, x, t, condition, guidance, sc=None):
        self.calls += 1
        return velocity(x, t, condition)


def test_no_package_falls_back(monkeypatch):
    real = builtins.__import__

    def no_flare(name, *a, **k):
        if name.startswith("solstice_flare"):
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_flare)
    monkeypatch.setattr(sys, "platform", "linux")
    engine, why = G.flare_engine(None, torch.device("cuda"), 5)
    assert engine is None and "not installed" in why


def test_cpu_falls_back():
    engine, why = G.flare_engine(None, torch.device("cpu"), 5)
    assert engine is None and "CUDA" in why


def test_other_platform_falls_back(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    engine, why = G.flare_engine(None, torch.device("cuda"), 5)
    assert engine is None and "Linux" in why


def test_backend_on_cpu_prints_reason_and_samples(tmp_path, capsys):
    from safetensors.torch import save_file
    from model import SolsticeGenerator
    config = G.load_config("configs/d62-1211.json")
    model = SolsticeGenerator(**dict(config["constructor"], guidance=True))
    path = tmp_path / "turbo.safetensors"
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path),
              metadata={"guidance_distilled": "true", "sampling_steps": "2", "config": "configs/d62-1211.json"})
    backend = G.TorchBackend(path, torch.device("cpu"), engine="flare")
    assert backend.engine is None
    assert "--engine flare: Flare needs a CUDA device; using the torch engine" in capsys.readouterr().out
    dim = config["constructor"]["text_dim"]
    c = tuple(torch.zeros(1, *s) for s in ((64, dim), (64,), (model.pool_dim,)))
    c = (c[0], c[1].bool(), c[2])
    x = G.sample(backend, c, c, 2, 4.0, seed=0)
    assert x.shape == (1, 4, 32, 32) and torch.isfinite(x).all()


def test_plain_euler_uses_engine_sample():
    c, u = conditions()
    ref = G.sample(StepModel(), c, u, 5, 4.0, seed=3, batch=2)
    engine = FakeEngine()
    out = G.sample(StepModel(engine), c, u, 5, 4.0, seed=3, batch=2)
    assert engine.samples == [torch.linspace(1, 0, 6).tolist()] and engine.calls == 0
    assert torch.allclose(out, ref, atol=1e-6)


def test_img2img_passes_its_schedule():
    c, u = conditions()
    init = torch.zeros(1, 4, 32, 32)
    ref = G.sample(StepModel(), c, u, 10, 4.0, seed=1, init=init, strength=0.5)
    engine = FakeEngine()
    out = G.sample(StepModel(engine), c, u, 10, 4.0, seed=1, init=init, strength=0.5)
    assert engine.samples == [torch.linspace(0.5, 0, 6).tolist()]
    assert torch.allclose(out, ref, atol=1e-6)


def test_reference_and_heun_go_step_by_step():
    c, u = conditions()
    engine = FakeEngine()
    backend = StepModel(engine)
    G.sample(backend, c, u, 4, 4.0, seed=0, reference=torch.zeros(1, 4, 32, 32), reference_until=0.5)
    assert engine.samples == [] and backend.calls == 3 and engine.calls == 1   # t = 1, 0.75, 0.5 torch; 0.25 Flare
    G.sample(backend, c, u, 4, 4.0, seed=0, sampler="heun")
    assert engine.samples == [] and engine.calls == 1 + 7



def test_engine_from_file_type():
    assert G.pick_engine("m.safetensors") == "torch"
    assert G.pick_engine("m.onnx") == "onnx"
    assert G.pick_engine("m.safetensors", "flare") == "flare"
    assert G.pick_engine("m.safetensors", "torch") == "torch"
    assert G.pick_engine("m.onnx", "onnx") == "onnx"


@pytest.mark.parametrize("path,engine", [("m.onnx", "flare"), ("m.onnx", "torch"), ("m.safetensors", "onnx"),
                                         ("m.safetensors", "tensorrt")])
def test_engine_file_conflicts_are_errors(path, engine):
    with pytest.raises(ValueError, match="--engine"):
        G.pick_engine(path, engine)


def test_cli_conflict_is_a_clear_error(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["generate.py", str(tmp_path / "m.onnx"), "--prompt", "crown",
                                      "--output", str(tmp_path / "o.png"), "--engine", "flare"])
    with pytest.raises(SystemExit):
        G.main()
    assert "--engine flare cannot run a .onnx file" in capsys.readouterr().err


def test_onnx_engine_rejects_cuda_graph(tmp_path):
    with pytest.raises(ValueError, match="torch-engine option"):
        G.generate("crown", tmp_path / "m.onnx", device="cpu", cuda_graph=True)


def test_onnx_engine_runs_onnx_backend(monkeypatch, tmp_path):
    """--engine onnx (or an .onnx path with no --engine) reaches OnnxBackend; stubbed, no onnxruntime needed."""
    seen = []

    class Stop(Exception):
        pass

    def fake(checkpoint, device):
        seen.append(checkpoint)
        raise Stop
    monkeypatch.setattr(G, "OnnxBackend", fake)
    for engine in (None, "onnx"):
        with pytest.raises(Stop):
            G.generate("crown", tmp_path / "m.onnx", device="cpu", engine=engine)
    assert len(seen) == 2
