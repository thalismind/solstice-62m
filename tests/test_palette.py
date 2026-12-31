"""palette.py and generate.sample's palette path on the CPU with a toy velocity: parsing, OKLab, snapping, the
hooks, and default sampling unchanged without a palette. No downloads, no GPU.

    python -m pytest tests/test_palette.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate as G  # noqa: E402
import palette as P  # noqa: E402


class Toy:
    """A deterministic stand-in backend: velocity toward a fixed sprite that depends on the condition."""
    device = torch.device("cpu")
    guided = False

    def __init__(self, self_cond=True):
        self.self_cond = self_cond
        g = torch.Generator().manual_seed(0)
        self.target = (torch.rand((1, 4, 32, 32), generator=g) * 2 - 1)
        self.calls = []

    def call(self, x, t, condition, guidance, sc=None):
        self.calls.append((t, sc is None))
        x0 = (self.target * condition[2][:, :1, None, None]).clamp(-1, 1)
        if sc is not None:
            x0 = 0.9 * x0 + 0.1 * sc
        return (x - x0) / max(t, 0.05)


def colours_of(image):
    a = np.asarray(image)
    return {tuple(int(v) for v in p[:3]) for p in a.reshape(-1, 4) if p[3] == 255}


def conds(batch=1):
    c = (torch.zeros(1, 4, 8), torch.ones(1, 4, dtype=torch.bool), torch.ones(1, 8))
    u = (torch.zeros(1, 4, 8), torch.ones(1, 4, dtype=torch.bool), torch.full((1, 8), 0.5))
    return c, u


def reference_sample(backend, condition, uncondition, steps, guidance, seed, sampler="euler", batch=1):
    """generate.sample as it was before palettes (kept here to pin default behaviour)."""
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


def test_parse_presets_and_hex():
    assert P.parse_palette("pico8").shape == (16, 3)
    assert P.parse_palette("PICO-8").shape == (16, 3)
    assert P.parse_palette("gb").shape == (4, 3)
    assert P.parse_palette("endesga32").shape == (32, 3)
    assert P.parse_palette("nes").shape[0] > 50
    c = P.parse_palette("#ff0000, 00ff00 #00F #ff0000")
    assert torch.equal(c, torch.tensor([[1.0, 0, 0], [0, 1, 0], [0, 0, 1]]))
    for bad in ("", "#12345", "zzzzzz", "pico9"):
        with pytest.raises(ValueError):
            P.parse_palette(bad)


def test_oklab_round_trip_and_red_stays_red():
    rgb = torch.rand(500, 3)
    assert (P.from_oklab(P.oklab(rgb)) - rgb).abs().max() < 1e-4
    # plain RGB distance sends this red to PICO-8 brown; the weighted OKLab distance keeps it red
    x = torch.tensor([0.8, 0.15, 0.15]).view(1, 3, 1, 1) * 2 - 1
    x = torch.cat([x, torch.ones(1, 1, 1, 1)], 1)
    out = (P.nearest(x, P.parse_palette("pico8"))[0, :3, 0, 0] + 1) * 127.5
    assert out.round().tolist() == [255, 0, 77]


def test_snap_only_opaque_pixels_and_exact_colours():
    colours = P.parse_palette("gb")
    x = torch.rand(2, 4, 32, 32) * 2 - 1
    y = P.snap(x, colours)
    assert torch.equal(y[:, 3], x[:, 3])
    clear = (x[:, 3:] <= 0).expand(-1, 3, -1, -1)
    assert torch.equal(y[:, :3][clear], x[:, :3][clear])
    allowed = {tuple(c) for c in (colours * 255).round().int().tolist()}
    for image in G.to_images(y):
        assert colours_of(image) <= allowed
    # dithering keeps the alpha; outline turns the dark opaque pixels black
    assert torch.equal(P.snap(x, colours, dither=0.1)[:, 3], x[:, 3])
    kd = P.snap(x, colours, outline=0.3)
    dark = (P.oklab(P._rgb(x))[..., 0] < 0.3)[:, None] & (x[:, 3:] > 0)
    assert dark.any() and (kd[:, :3][dark.expand(-1, 3, -1, -1)] == -1).all()
    # tone matching: a two-colour palette splits a sprite's light-to-dark range between its two colours
    duo = P.parse_palette("#1b1f3b,#e8e3d3")
    assert P.tone_palette(duo) and P.tone_palette(P.parse_palette("gb")) and not P.tone_palette(P.parse_palette("pico8"))
    ramp = torch.linspace(-0.8, -0.2, 32).view(1, 1, 1, 32).expand(1, 3, 32, 32)   # all dark greys
    x = torch.cat([ramp, torch.ones(1, 1, 32, 32)], 1)
    idx = P.assign(x, duo, match="tone")
    assert 0.3 < idx.float().mean() < 0.7                  # both colours used
    assert (P.assign(x, duo, match="colour") == 0).all()   # colour match: all navy


def test_hook_weights_and_max_colors():
    colours = P.parse_palette("pico8")
    lock = P.PaletteHook(colours, "lock", 1.0, 0.5)
    assert lock.weight(0.9) == 0 and lock.weight(0.5) == 0 and lock.weight(0.25) == pytest.approx(0.5)
    assert lock.weight(0.0) == pytest.approx(1.0)
    assert P.PaletteHook(colours, "guide", 0.3, 0.6).weight(0.5) == pytest.approx(0.3)
    assert P.PaletteHook(colours, "snap").weight(0.1) == 0
    x0 = torch.rand(3, 4, 32, 32) * 2 - 1
    assert torch.equal(lock(x0, 0.9), x0)
    hook = P.PaletteHook(colours, "lock", 1.0, 1.0, max_colors=3)
    assert torch.equal(P.snap(x0, colours, max_colors=3), P.snap(x0, colours, allowed=P.limit(x0, colours, 3)))
    out = hook(x0, 0.0)   # weight 1: every opaque pixel is one of at most 3 entries per sprite
    assert torch.equal(out[:, 3], x0[:, 3])
    for row in hook.finish(out):
        px = row[:3].permute(1, 2, 0)[row[3] > 0]
        assert len(torch.unique(px, dim=0)) <= 3
    with pytest.raises(ValueError):
        P.PaletteHook(colours, "nope")


def test_scheme_turns_hue_keeps_greys():
    x = torch.ones(1, 4, 1, 2)
    x[0, :3, 0, 0] = torch.tensor([0.35, 0.6, 0.35]) * 2 - 1   # green (in gamut once turned red)
    x[0, :3, 0, 1] = 0.0                                     # grey
    out = P.scheme_shift(x, P.parse_palette("#ff0000"), 1.0)
    r, g, b = ((out[0, :3, 0, 0] + 1) / 2).tolist()
    assert r > g and r > b                                    # now a red
    assert torch.allclose(out[0, :3, 0, 1], x[0, :3, 0, 1], atol=1e-3)
    assert float(P.oklab((out[0, :3, 0, 0] + 1) / 2)[0]) == pytest.approx(float(P.oklab((x[0, :3, 0, 0] + 1) / 2)[0]), abs=0.02)


@pytest.mark.parametrize("sampler,self_cond", [("euler", True), ("heun", True), ("heun", False)])
def test_default_sampling_bit_identical(sampler, self_cond):
    c, u = conds()
    a = G.sample(Toy(self_cond), c, u, 8, 4.0, 7, sampler, batch=2)
    b = reference_sample(Toy(self_cond), c, u, 8, 4.0, 7, sampler, batch=2)
    assert torch.equal(a, b)


def test_palette_sampling_locks_and_zero_strength_is_close():
    c, u = conds()
    colours = P.parse_palette("pico8")
    plain = G.sample(Toy(), c, u, 10, 4.0, 3, "heun")
    off = G.sample(Toy(), c, u, 10, 4.0, 3, "heun", palette=P.PaletteHook(colours, "guide", 0.0, 0.6))
    torch.testing.assert_close(off, plain, atol=1e-4, rtol=0)   # same path up to float rounding
    locked = G.sample(Toy(), c, u, 10, 4.0, 3, "heun", palette=G.make_palette("pico8"))
    allowed = {tuple(v) for v in (colours * 255).round().int().tolist()}
    image = G.to_images(locked)[0]
    assert colours_of(image) <= allowed
    guided = G.sample(Toy(), c, u, 10, 4.0, 3, "euler", palette=G.make_palette("pico8", "guide"))
    assert guided.shape == plain.shape and torch.isfinite(guided).all()
    for mode in ("scheme", "snap"):
        out = G.sample(Toy(), c, u, 6, 4.0, 3, "euler", palette=G.make_palette("#ff0000,#0000ff", mode))
        assert torch.isfinite(out).all()


def test_snap_mode_equals_post_hoc_snap():
    c, u = conds()
    colours = P.parse_palette("nes")
    plain = G.sample(Toy(), c, u, 8, 4.0, 1, "heun")
    out = G.sample(Toy(), c, u, 8, 4.0, 1, "heun", palette=G.make_palette("nes", "snap"))
    torch.testing.assert_close(out, P.snap(plain, colours), atol=1e-4, rtol=0)
