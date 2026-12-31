"""generate.sample image to image (--init-image / --strength) and the self-conditioning reference, on the CPU with a
stand-in backend: text to image is bit-identical to the sampler before these options, img2img starts from the noised
picture and lands on it when the model predicts it, and pictures are put on the 32 px grid. No downloads, no GPU.

    python -m pytest tests/test_generate_img2img.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate as G  # noqa: E402


class FakeBackend:
    """velocity of a model that predicts x0 = tanh(a * x + b * sc + cond); unguided teacher with self-conditioning."""

    def __init__(self, self_cond=True, x0=None):
        self.device = torch.device("cpu")
        self.guided = False
        self.self_cond = self_cond
        self.x0 = x0
        self.calls = []

    def call(self, x, t, condition, guidance, sc=None):
        self.calls.append((t, None if sc is None else sc.clone()))
        if self.x0 is not None:     # a perfect model of one picture
            return (x - self.x0) / t
        tokens, _, _ = condition
        s = torch.zeros_like(x) if sc is None else sc
        x0 = torch.tanh(0.7 * x + 0.3 * s + tokens.mean())
        return (x - x0) / max(t, 0.05)


def conditions():
    c = (torch.full((1, 4, 8), 0.2), torch.ones(1, 4, dtype=torch.bool), torch.zeros(1, 8))
    u = (torch.zeros(1, 4, 8), torch.ones(1, 4, dtype=torch.bool), torch.zeros(1, 8))
    return c, u


@torch.inference_mode()
def sample_before(backend, condition, uncondition, steps, guidance, seed, sampler="euler", batch=1):
    """generate.sample as released before the image-to-image options (frozen copy)."""
    noise = []
    for i in range(batch):
        generator = torch.Generator(device=backend.device).manual_seed(seed + i)
        noise.append(torch.randn((1, 4, 32, 32), generator=generator, device=backend.device))
    x = torch.cat(noise)
    condition = tuple(c.expand(batch, *c.shape[1:]) for c in condition)
    uncondition = tuple(c.expand(batch, *c.shape[1:]) for c in uncondition)
    schedule = torch.linspace(1, 0, steps + 1).tolist()
    state = {"sc": None}

    def velocity(x, t):
        conditional = backend.call(x, t, condition, guidance, state["sc"])
        if backend.guided or guidance == 1.0 or t > 0.75 + 1e-5:
            v = conditional
        else:
            unconditional = backend.call(x, t, uncondition, guidance, state["sc"])
            v = unconditional + guidance * (conditional - unconditional)
        if backend.self_cond:
            state["sc"] = (x - t * v).clamp(-1, 1)
        return v

    for i, (t0, t1) in enumerate(zip(schedule, schedule[1:])):
        v = velocity(x, t0)
        if sampler == "heun" and i < steps - 1:
            v = 0.5 * (v + velocity(x + (t1 - t0) * v, t1))
        x = x + (t1 - t0) * v
    return x


@pytest.mark.parametrize("sampler,batch", [("euler", 1), ("heun", 1), ("heun", 3)])
def test_text_to_image_unchanged(sampler, batch):
    c, u = conditions()
    old = sample_before(FakeBackend(), c, u, 12, 4.0, 5, sampler, batch)
    new = G.sample(FakeBackend(), c, u, 12, 4.0, 5, sampler, batch)
    assert torch.equal(old, new)
    # an init picture at strength 1.0 is ignored: still the text-to-image run
    init = torch.rand(1, 4, 32, 32) * 2 - 1
    same = G.sample(FakeBackend(), c, u, 12, 4.0, 5, sampler, batch, init=init, strength=1.0)
    assert torch.equal(old, same)


def test_img2img_starts_from_noised_init_and_keeps_spacing():
    c, u = conditions()
    init = torch.rand(1, 4, 32, 32) * 2 - 1
    be = FakeBackend()
    G.sample(be, c, u, 30, 4.0, 7, "euler", 1, init=init, strength=0.5)
    ts = [t for t, _ in be.calls]
    assert ts[0] == pytest.approx(0.5)
    # 15 Euler steps from 0.5 (the 30-step grid spacing); CFG adds an unconditional call at t <= 0.75
    assert len(set(ts)) == 15
    # the first model input is the init noised to t = 0.5 with the seed's noise
    seen = []
    be.call = lambda x, t, *a: seen.append(x.clone()) or torch.zeros_like(x)
    G.sample(be, c, u, 30, 1.0, 7, "euler", 1, init=init, strength=0.5)
    noise = torch.randn((1, 4, 32, 32), generator=torch.Generator().manual_seed(7))
    assert torch.allclose(seen[0], 0.5 * init + 0.5 * noise)
    # a model that predicts the picture returns it
    out = G.sample(FakeBackend(x0=init), c, u, 30, 1.0, 7, "euler", 1, init=init, strength=0.5)
    assert torch.allclose(out, init, atol=1e-5)


def test_reference_feeds_sc_until_cutoff():
    c, u = conditions()
    ref = torch.rand(1, 4, 32, 32) * 2 - 1
    be = FakeBackend()
    G.sample(be, c, u, 10, 1.0, 3, "euler", 2, reference=ref, reference_until=0.5)
    for t, sc in be.calls:
        if t >= 0.5 - 1e-6:
            assert torch.equal(sc, ref.expand(2, -1, -1, -1))
        else:
            assert sc is not None and not torch.equal(sc, ref.expand(2, -1, -1, -1))
    with pytest.raises(ValueError):
        G.sample(FakeBackend(self_cond=False), c, u, 4, 1.0, 0, "euler", 1, reference=ref)


def test_reference_on_a_distilled_student():
    """A student (guided, no self-conditioning feedback) with the sc input layer takes the reference while
    t >= reference_until and None (zeros) afterwards; without a reference nothing changes."""
    c, u = conditions()
    ref = torch.rand(1, 4, 32, 32) * 2 - 1
    be = FakeBackend(self_cond=False)
    be.guided, be.sc_input = True, True
    G.sample(be, c, u, 5, 4.0, 3, "euler", 1, reference=ref, reference_until=0.5)
    assert [round(t, 6) for t, _ in be.calls] == [1.0, 0.8, 0.6, 0.4, 0.2]   # one forward per step: no CFG pass
    for t, sc in be.calls:
        if t >= 0.5:
            assert torch.equal(sc, ref)
        else:
            assert sc is None
    plain = FakeBackend(self_cond=False)
    plain.guided, plain.sc_input = True, True
    old = sample_before(plain, c, u, 5, 4.0, 3, "euler", 1)
    assert torch.equal(old, G.sample(plain, c, u, 5, 4.0, 3, "euler", 1))
    assert all(sc is None for _, sc in plain.calls)
    # a student export without an `sc` input still refuses
    onnx_like = FakeBackend(self_cond=False)
    onnx_like.guided, onnx_like.sc_input = True, False
    with pytest.raises(ValueError):
        G.sample(onnx_like, c, u, 5, 4.0, 0, "euler", 1, reference=ref)


def test_init_from_image_grid():
    # a 32 px sprite goes in pixel for pixel
    sp = np.zeros((32, 32, 4), np.uint8)
    sp[8:20, 10:14] = (255, 0, 0, 255)
    x = G.init_from_image(Image.fromarray(sp, "RGBA"))
    assert x.shape == (1, 4, 32, 32)
    assert torch.equal(x[0, 3] > 0, torch.from_numpy(sp[..., 3] > 0))
    assert torch.allclose(x[0, :3, 10, 11], torch.tensor([1.0, -1.0, -1.0]))
    assert float(x[0, 0, 0, 0]) == 0.0 and float(x[0, 3, 0, 0]) == -1.0
    # a large picture: cropped to its visible part, long side 28 cells, centred
    big = np.zeros((300, 400, 4), np.uint8)
    big[50:250, 100:300] = (0, 0, 255, 255)
    x = G.init_from_image(Image.fromarray(big, "RGBA"))
    op = x[0, 3] > 0
    rows, cols = torch.where(op)
    assert int(rows.max() - rows.min() + 1) == 28 and int(cols.max() - cols.min() + 1) == 28
    assert torch.allclose(x[0, :3][:, op].mean(1), torch.tensor([-1.0, -1.0, 1.0]))
    # an opaque photo becomes a filled rectangle with the picture's aspect
    photo = Image.new("RGB", (640, 320), (10, 200, 30))
    op = G.init_from_image(photo)[0, 3] > 0
    assert int(op.sum()) == 28 * 14
