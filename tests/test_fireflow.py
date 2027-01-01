"""FireFlow on a CPU stand-in: cached midpoint recurrence, inversion, guidance and CLI. No downloads."""
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark as B  # noqa: E402
import generate as G  # noqa: E402


class Backend:
    device = torch.device("cpu")
    guided = True
    self_cond = False

    def __init__(self):
        self.calls = []

    def call(self, x, t, condition, guidance, sc=None):
        self.calls.append((t, x.clone(), guidance, sc, condition[0]))
        return x + t + condition[0]


def cond(value):
    return (torch.full((1, 1, 1, 1), value),)


def test_fireflow_midpoint_cache_and_reversal():
    # Hand-computed two steps each way for v(x,t) = x + t. The first call of each leg is an
    # endpoint evaluation. Every later input uses the previous midpoint to predict the next one.
    backend = Backend()
    backend.self_cond = True
    init = torch.zeros(1, 4, 32, 32)
    x = G.sample(backend, cond(0), cond(0), 2, 1.0, 0, "fireflow", init=init, source_condition=cond(0))
    assert [c[0] for c in backend.calls] == [0, .25, .75, 1, .75, .25]
    assert [c[1].flatten()[0].item() for c in backend.calls] == [0, 0, .1875, .59375, .1953125, -.115234375]
    assert torch.all(x == .0537109375)
    assert [c[3] is None for c in backend.calls] == [True, False, False, True, False, False]
    assert torch.all(backend.calls[2][3] == -.0625)


@pytest.mark.parametrize("sampler,steps", [("fireflow", 8), ("euler", 9), ("heun", 5)])
def test_inversion_matched_evaluations_and_seed_independence(sampler, steps):
    backend = Backend()
    init = torch.zeros(1, 4, 32, 32)
    outputs = []
    for seed in [0, 123]:
        backend.calls.clear()
        outputs.append(G.sample(backend, cond(2), cond(0), steps, 4.0, seed, sampler, batch=2,
                                init=init, source_condition=cond(1)))
        assert len(backend.calls) == 18
        for i, (t, x, guidance, _, prompt) in enumerate(backend.calls):
            assert guidance == (1 if i < 9 else 4)
            assert torch.all(prompt == (1 if i < 9 else 2)) and prompt.shape[0] == x.shape[0] == 2
    assert torch.equal(*outputs)


def test_fireflow_partial_inversion_and_return_only_controls():
    backend = Backend()
    backend.sc_input = True
    init = torch.ones(1, 4, 32, 32)
    reference = -init
    called = []

    class Palette:
        def __call__(self, x, t):
            called.append(t)
            return x

        def finish(self, x):
            called.append("finish")
            return x

    G.sample(backend, cond(1), cond(0), 2, 4.0, 0, "fireflow", init=init, source_condition=cond(0), strength=.5,
             reference=reference, reference_until=.5, palette=Palette())
    assert [c[0] for c in backend.calls] == [0, .25, .5, .25]
    assert [c[3] is not None for c in backend.calls] == [False, False, True, False]
    assert torch.equal(backend.calls[2][3], reference)
    assert called == [.5, .25, "finish"]


@pytest.mark.parametrize("guided", [True, False])
def test_fireflow_generation_evaluations_and_cfg(guided):
    backend = Backend()
    backend.guided = guided
    x = G.sample(backend, cond(1), cond(0), 2, 4.0, 7, "fireflow")
    assert [c[0] for c in backend.calls] == ([1, .75, .25] if guided else [1, .75, .75, .25, .25])
    assert len(backend.calls) == B.evaluations(2, "fireflow", guided)
    assert torch.isfinite(x).all()


def test_fireflow_inversion_cli(tmp_path, monkeypatch):
    class Encoder:
        def encode(self, prompt):
            return cond({"red flask": 1, "blue flask": 2}[prompt]), cond(0)

    backend = Backend()
    monkeypatch.setattr(G, "make_backend", lambda *args: backend)
    monkeypatch.setattr(G, "TextEncoder", lambda *args: Encoder())
    source, output = tmp_path / "source.png", tmp_path / "out.png"
    Image.new("RGBA", (32, 32), "red").save(source)
    monkeypatch.setattr(sys, "argv", ["generate.py", "x.safetensors", "--sampler", "fireflow", "--steps", "2",
                                     "--source-prompt", "red flask", "--prompt", "blue flask", "--init-image",
                                     str(source), "--output", str(output), "--device", "cpu"])
    G.main()
    assert [c[0] for c in backend.calls] == [0, .25, .75, 1, .75, .25]
    assert [c[4].item() for c in backend.calls] == [1, 1, 1, 2, 2, 2]
    with Image.open(output) as image:
        params = G.parse_a1111_parameters(image.info["parameters"])
    assert params["Sampler"] == "FireFlow" and params["Source prompt"] == "red flask"
    assert params["Denoising strength"] == "1.0"


def test_inversion_requires_image_and_valid_strength():
    with pytest.raises(ValueError, match="init_image"):
        G.generate("blue", source_prompt="red", sampler="fireflow")
    for strength in [0, -1, 1.1, float("nan")]:
        with pytest.raises(ValueError, match="strength"):
            G.sample(Backend(), cond(1), cond(0), 2, 4.0, 0, "fireflow", source_condition=cond(0),
                     init=torch.ones(1, 4, 32, 32), strength=strength)
