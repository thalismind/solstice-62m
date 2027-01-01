"""Reference-Mean Guidance: CPU equation checks and sampler integration. No downloads."""
import csv
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tests")]
from reference_mean import ReferenceMeanGuidance  # noqa: E402
import rmg_sampler as R  # noqa: E402
import rmg_pilot as pilot  # noqa: E402
import generate as G  # noqa: E402
from test_generate_engine import FakeEngine, StepModel, conditions  # noqa: E402
from test_generate_many import FakeEncoder, RowBackend  # noqa: E402


SHAPE = (4, 32, 32)


def test_distances_and_velocity_match_direct_equations():
    gen = torch.Generator().manual_seed(4)
    refs = torch.rand(3, *SHAPE, generator=gen) * 2 - 1
    refs[0] *= .9  # unequal norms: the reference-dependent bias in Eq. 6 matters
    x, v = torch.randn(2, 2, *SHAPE, generator=gen)
    t, strength, temperature = .63, .35, 39.
    distances = (x.double()[:, None] - (1-t) * refs.double()).square().sum((2, 3, 4))
    weights = (-distances / (2 * temperature * t**2)).softmax(dim=1)
    mean = (weights[:, :, None, None, None] * refs).sum(1)
    expected = v - strength * t**2 * (mean - (x - t * v)) / t
    guide = ReferenceMeanGuidance(refs, strength, temperature)
    torch.testing.assert_close(guide(x, t, v), expected.float())


def test_pure_noise_uniform_and_single_reference_unit_endpoint():
    refs = torch.stack([torch.full(SHAPE, value) for value in (-1., .25, .5)])
    x, v = torch.randn(2, 2, *SHAPE)
    guided = ReferenceMeanGuidance(refs, 1.)(x, 1., v)
    torch.testing.assert_close(x - guided, refs.mean(0).expand_as(x))
    guided = ReferenceMeanGuidance(refs[:1], 4.)(x, .5, v)
    torch.testing.assert_close(x - .5 * guided, refs[:1].expand_as(x))


def test_alpha_only_and_batch_isolation():
    refs = torch.zeros(2, *SHAPE)
    refs[0, 3, 2, 7], refs[1, 3, 2, 7] = -1, 1
    x = refs * .5
    guide = ReferenceMeanGuidance(refs, 4., temperature=1.)
    together = guide(x, .5, torch.zeros_like(x))
    assert (x - .5 * together)[:, 3, 2, 7].tolist() == pytest.approx([-.761594, .761594])
    for i in range(2):
        row = x[i:i+1]
        torch.testing.assert_close(together[i:i+1], guide(row, .5, torch.zeros_like(row)))


def test_sharp_matches_stay_finite():
    refs = torch.stack([torch.ones(SHAPE), -torch.ones(SHAPE)])
    guide = ReferenceMeanGuidance(refs, 4., temperature=1e-40)
    x = .5 * refs
    torch.testing.assert_close(x - .5 * guide(x, .5, torch.zeros_like(x)), refs)


def test_bypass_at_zero_strength_and_cutoff():
    refs = torch.zeros(1, *SHAPE)
    x, v = torch.randn(2, 1, *SHAPE)
    assert ReferenceMeanGuidance(refs, 0)(x, 1., v) is v
    assert ReferenceMeanGuidance(refs, 1., cutoff=0)(x, 0., v) is v
    guide = ReferenceMeanGuidance(refs, 1.)
    assert guide(x, torch.tensor(.15).item(), v) is v
    assert guide(x, .1, v) is v
    assert guide(x, .16, v) is not v


@pytest.mark.parametrize("options", [dict(strength=-1), dict(strength=float('nan')), dict(temperature=0),
                                    dict(temperature=float('inf')), dict(cutoff=-.1), dict(cutoff=1.1)])
def test_invalid_parameters(options):
    with pytest.raises(ValueError, match="RMG"):
        ReferenceMeanGuidance(torch.zeros(1, *SHAPE), **{"strength": 1., **options})


@pytest.mark.parametrize("refs", [torch.empty(0, *SHAPE), torch.zeros(1, 3, 32, 32), torch.full((1, *SHAPE), 1.1)])
def test_invalid_bank(refs):
    with pytest.raises(ValueError, match="RMG"):
        ReferenceMeanGuidance(refs, 1.)


def test_fused_loop_bypassed_only_when_enabled():
    engine = FakeEngine()
    backend = StepModel(engine)
    c, u = conditions()
    refs = torch.ones(1, *SHAPE)
    plain = R.sample(backend, c, u, 2, 4., 7)
    off = R.sample(backend, c, u, 2, 4., 7, rmg=ReferenceMeanGuidance(refs, 0.))
    guide = ReferenceMeanGuidance(refs, .4)
    on = R.sample(backend, c, u, 2, 4., 7, rmg=guide)
    assert torch.equal(off, plain) and not torch.equal(on, plain)
    assert len(engine.samples) == 2 and engine.calls == 2
    torch.testing.assert_close(on, R.sample(StepModel(), c, u, 2, 4., 7, rmg=guide))
    R.sample(backend, c, u, 2, 4., 7, rmg=guide, init=refs, strength=.1)
    assert len(engine.samples) == 3 and engine.calls == 2  # partial trajectory below cutoff


@pytest.mark.parametrize("sampler,times", [("euler", [1., .375]), ("heun", [1., .375, .375]),
                                           ("fireflow", [1., .6875, .1875])])
def test_actual_times_after_cfg_before_palette_and_sc(sampler, times):
    backend = RowBackend()
    backend.guided, backend.self_cond = False, True
    seen, endpoints = [], []

    def call(x, t, condition, guidance, sc):
        if endpoints:
            torch.testing.assert_close(sc, endpoints[-1].clamp(-1, 1))
        else:
            assert sc is None
        return torch.full_like(x, condition[0].item())

    backend.call = call
    guide = ReferenceMeanGuidance(torch.ones(1, *SHAPE), .5)

    def check(_, inputs, v):
        x, t, before = inputs
        seen.append(t)
        assert torch.all(before == (1 if t == 1 else 4))
        endpoints.append(x - t * v)

    guide.register_forward_hook(check)

    class Palette:
        def __call__(self, x0, t):
            torch.testing.assert_close(x0, endpoints[-1])
            endpoints[-1] = .1 * x0
            return endpoints[-1]

        def finish(self, x):
            return x

    # Feed the nonuniform test grid straight to the integrator.
    x = torch.randn(1, *SHAPE, generator=torch.Generator().manual_seed(7))
    R._integrate(backend, x, [1., .375, 0.], sampler, (torch.ones(1),), (torch.zeros(1),), 4.,
                 rmg=guide, palette=Palette())
    assert seen == times


def test_partial_inversion_only_guides_return_and_keeps_sc_hint_separate():
    backend = RowBackend()
    backend.sc_input = True
    hint = torch.ones(1, *SHAPE)
    guide = ReferenceMeanGuidance(-hint, 1.)
    seen, inputs = [], []
    guide.register_forward_hook(lambda _, args, v: seen.append(args[1]))

    def call(x, t, condition, guidance, sc):
        inputs.append(sc)
        return torch.zeros_like(x)

    backend.call = call
    R.sample(backend, *conditions(), 4, 4., 7, 'fireflow', rmg=guide, init=hint, source_condition=conditions()[0],
             strength=.5, reference=hint, reference_until=.5)
    assert seen == [.5, .375, .125]
    assert [i is not None for i in inputs] == [False, False, False, True, False, False]
    assert torch.equal(inputs[3], hint)


def test_packed_prompts_match_singles_with_shared_bank():
    prompts = ["gem", "golden flask", "large coin"]
    c, u = FakeEncoder().encode_many(prompts)
    seeds = [21, 7, 13]
    guide = R.make_rmg([Image.new("RGBA", (4, 4), color) for color in ('red', 'blue')], strength=.3)
    packed = R.sample(RowBackend(), c, u, 5, 4., 0, batch=3, seeds=seeds, rmg=guide)
    for i, prompt in enumerate(prompts):
        single = R.sample(RowBackend(), *FakeEncoder().encode(prompt), 5, 4., seeds[i], rmg=guide)
        torch.testing.assert_close(packed[i:i+1], single)


@pytest.mark.parametrize("packed", [True, False])
def test_cli_repeatable_images_and_metadata(tmp_path, monkeypatch, packed):
    monkeypatch.setattr(G, "make_backend", lambda *args: RowBackend())
    monkeypatch.setattr(G, "TextEncoder", FakeEncoder)
    args = ["rmg_sampler.py", "x.onnx", "--device", "cpu", "--steps", "1", "--rmg-strength", "1"]
    for color in ("red", "blue"):
        path = tmp_path / f"{color}.png"
        Image.new("RGBA", (32, 32), color).save(path)
        args += ["--rmg-image", str(path)]
    out = tmp_path / ("pack" if packed else "out.png")
    if packed:
        prompts = tmp_path / "prompts.txt"
        prompts.write_text("gem\nflask\nkey\n")
        args += ["--prompts-file", str(prompts), "--pack", "2"]
    else:
        args += ["--prompt", "gem"]
    monkeypatch.setattr(sys, "argv", args + ["--output", str(out)])
    R.main()
    files = list(out.glob('*.png')) if packed else [out]
    assert len(files) == (3 if packed else 1)
    for file in files:
        with Image.open(file) as image:
            params = G.parse_a1111_parameters(image.info["parameters"])
            assert params["RMG images"] == "red.png, blue.png"
            assert params["RMG strength"] == "1.0"
            assert params["RMG temperature"] == "64.0" and params["RMG cutoff"] == "0.15"
            assert image.getpixel((2, 2)) == pytest.approx((128, 0, 128, 255), abs=1)


@pytest.mark.parametrize("options", [["--rmg-image", "a.png"], ["--rmg-strength", "1"],
                                     ["--rmg-image", "a.png", "--rmg-strength", "1", "--tileset", "a", "b"]])
def test_cli_rejects_unsupported_or_incomplete_options(monkeypatch, capsys, options):
    monkeypatch.setattr(sys, "argv", ["rmg_sampler.py", "--prompt", "gem", *options])
    with pytest.raises(SystemExit):
        R.main()
    assert "--rmg" in capsys.readouterr().err.split("error:")[-1]


def test_unsupported_solver_cannot_fall_back_to_euler():
    with pytest.raises(ValueError, match='sampler'):
        R.sample(RowBackend(), *conditions(), 11, 4., 21, sampler='bns')


def test_pilot_banks():
    banks = pilot.references()
    guides = pilot.guides(banks)
    assert set(guides) == set(pilot.ARMS) and guides['O'] is None
    for orientation in 'PQ':
        a, b, mask = [guides[key + orientation].bank.view(4, 4, 32, 32) for key in 'ABM']
        assert torch.equal(a[:, 3], b[:, 3]) and torch.equal(a[:, 3], mask[:, 3])
        assert not mask[:, :3].any()
    for colour in 'AB':
        upright = guides[colour + 'P'].bank.view(4, 4, 32, 32)
        assert torch.equal(torch.rot90(upright, -1, (2, 3)).flatten(1), guides[colour + 'Q'].bank)
    times = torch.linspace(1, 0, 21).tolist()[:-1]
    assert sum(guides['AP'].active(t) for t in times) == 17


def test_pilot_measurements():
    sprites = pilot.tiles(HERE / 'sprites.png', len(pilot.ROWS), len(pilot.ARMS))
    rows = pilot.measure(sprites, pilot.references())
    with (HERE / 'diagnostics.csv').open() as file:
        saved = list(csv.DictReader(file))
    assert len(rows) == len(saved) == 512
    for actual, expected in zip(rows, saved):
        for key, value in actual.items():
            if key in ('prompt', 'arm'):
                assert value == expected[key]
            else:
                assert value == pytest.approx(float(expected[key]), abs=1e-12)
