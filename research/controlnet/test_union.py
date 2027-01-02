"""One net for several kinds of map (--kind union) on the CPU with a toy model. No downloads, no GPU.

    python -m pytest research/controlnet/test_union.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "research/controlnet"), str(ROOT / "research/factorized-diffusion")]
import controlnet as C  # noqa: E402
import maps as M  # noqa: E402
import test_controlnet as B  # noqa: E402
import train_controlnet as R  # noqa: E402
from test_controlnet import run, toys  # noqa: E402, F401
from test_train_lora_slider import toy_inputs, toy_model  # noqa: E402

CHANNELS = {k: M.CHANNELS.get(k, 3) for k in M.UNION}


def net(model=None, trained=True):
    torch.manual_seed(3)
    model = model or toy_model()
    control = C.attach(model, CHANNELS)
    control.model = model   # for draw()
    if trained:
        with torch.no_grad():
            for name, p in control.branch.named_parameters():
                if name.startswith(("link_", "fusion.shift", "which.2")) or (name.startswith("readers.") and ".2." in name):
                    p.normal_(0, 0.1)
    return control


def some_maps(rows=3):
    g = torch.Generator().manual_seed(1)
    return {k: torch.rand(rows, n, 32, 32, generator=g) for k, n in CHANNELS.items()}


def draw(control, maps, inputs, present=None):
    control.map, control.present = maps, present
    return run(control.model, inputs)


def test_untrained_or_without_maps_it_is_exactly_the_base_model():
    inputs, maps = toy_inputs(), some_maps()
    want = run(toy_model(), inputs)
    control = net(trained=False)
    assert torch.equal(draw(control, maps, inputs), want)
    control = net()
    assert torch.equal(draw(control, {}, inputs), want) and torch.equal(draw(control, None, inputs), want)
    assert torch.equal(draw(control, maps, inputs, torch.zeros(3, 7, dtype=torch.bool)), want)
    assert (draw(control, maps, inputs) - want).abs().max() > 1e-3


def test_every_kind_reaches_the_output_and_every_part_learns():
    inputs, maps, control = toy_inputs(), some_maps(), net()
    seen = [draw(control, {k: maps[k]}, inputs) for k in M.UNION]
    assert all((a - b).abs().max() > 1e-4 for i, a in enumerate(seen) for b in seen[:i])
    control.map = maps
    control.model(*inputs[:5], sc=inputs[5]).square().sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in control.branch.parameters())


def test_absent_maps_leave_no_trace_and_the_order_does_not_matter():
    inputs, maps, control = toy_inputs(), some_maps(), net()
    two = {k: maps[k] for k in ("edge", "pose")}
    want = draw(control, two, inputs)
    assert torch.equal(draw(control, dict(reversed(two.items())), inputs), want)
    present = torch.tensor([[k in two for k in M.UNION]])
    torch.testing.assert_close(draw(control, maps, inputs, present), want)        # the others' maps are not looked at
    blank = {**two, "depth": torch.zeros_like(maps["depth"])}
    assert (draw(control, blank, inputs) - want).abs().max() > 1e-4               # a blank map is a map


def test_rows_with_different_maps_are_as_alone():
    inputs, maps, control = toy_inputs(), some_maps(), net()
    present = torch.zeros(3, 7, dtype=torch.bool)
    present[0, 0] = present[1, 2] = present[1, 4] = present[1, 5] = True          # row 2 has none
    together = draw(control, maps, inputs, present)
    for i in range(3):
        alone = [v[i:i + 1] for v in inputs]
        mine = {k: maps[k][i:i + 1] for k, on in zip(M.UNION, present[i]) if on}
        torch.testing.assert_close(draw(control, mine, alone), together[i:i + 1], atol=1e-5, rtol=1e-4)
    assert torch.equal(together[2:], run(toy_model(), inputs)[2:])


def test_wrong_maps_are_refused():
    inputs, control = toy_inputs(), net()
    with pytest.raises(TypeError):
        draw(control, some_maps()["edge"], inputs)
    with pytest.raises(ValueError, match="no map of this net: palette"):
        draw(control, {"palette": torch.zeros(3, 125, 32, 32)}, inputs)


def test_files_and_one_kind_of_them(tmp_path):
    inputs, maps, control = toy_inputs(), some_maps(), net()
    want = draw(control, {"rough": maps["rough"]}, inputs)
    C.save(control, tmp_path / "union.safetensors", {"kind": "union"})
    again = C.load(model := toy_model(), tmp_path / "union.safetensors")
    again.model = model
    assert again.kind == "union" and torch.equal(draw(again, {"rough": maps["rough"]}, inputs), want)
    model = toy_model()
    rough = C.load(model, f"{tmp_path}/union.safetensors@rough")
    rough.map = maps["rough"]
    assert rough.kind == "rough" and torch.equal(run(model, inputs), want) and rough.map is not None
    rough.strength = 0.0
    assert torch.equal(run(model, inputs), run(toy_model(), inputs))
    rough.strength, rough.end = 1.0, 0.0   # it stops before the drawing starts
    assert torch.equal(run(model, inputs), run(toy_model(), inputs))
    rough.end, rough.map = 1.0, None
    assert torch.equal(run(model, inputs), run(toy_model(), inputs)) and rough.map is None
    with pytest.raises(SystemExit, match="not palette"):
        C.load(toy_model(), f"{tmp_path}/union.safetensors@palette")
    single = C.attach(toy_model())
    C.save(single, tmp_path / "edge.safetensors", {"kind": "edge"})
    with pytest.raises(SystemExit, match="leave out @edge"):
        C.load(toy_model(), f"{tmp_path}/edge.safetensors@edge")


def map_files(folder, names, posed):
    data = np.random.default_rng(0).integers(1, 9, (len(names), 32, 32), np.uint8)
    files = [B.stored(folder, kind, names, data) for kind in ("depth", "segmentation")]
    return [*files, B.stored(folder, "pose", posed, torch.stack([B.pose(i % 3) for i in range(len(posed))]).numpy())]


def test_what_a_batch_is_made_of(tmp_path):
    names = [f"s{i}" for i in range(40)]
    source = M.Several(map_files(tmp_path, names, names[:4]), names)
    assert source.has.sum(0).tolist() == [40, 40, 40, 40, 4, 40, 40]
    rows, present = source.pick(7000, torch.Generator().manual_seed(0))
    assert (source.has[rows] | ~present).all() and present.any(1).all()
    count = present.sum(1)
    assert all(abs((count == n).float().mean() - want) < 0.03 for n, want in ((1, 0.5), (2, 0.35), (3, 0.15)))
    alone = present[count == 1].float().mean(0)
    assert (alone - 1 / 7).abs().max() < 0.03                                     # pose too, though few sprites have one
    with pytest.raises(SystemExit, match="no file of pose maps"):
        M.Several(map_files(tmp_path, names, names[:4])[:2], names)
    x = torch.cat([B.sprite((0.5, 0, 0), (8 - i, 24)) for i in range(4)])
    flip, rows = torch.tensor([False, True, False, True]), torch.arange(4)
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    present = torch.eye(7, dtype=torch.bool)[[0, 2, 4, 4]]
    got = source.get(x, rows, present, flip)
    for i, kind in enumerate(("edge", "depth", "pose", "pose")):
        assert torch.equal(got[kind][i:i + 1], source.sources[kind].get(x[i:i + 1], rows[i:i + 1], flip[i:i + 1]))
    assert not got["edge"][1:].any() and not got["rough"].any()


@pytest.fixture
def union(toys):  # noqa: F811
    names = sorted(p.name for p in (toys / "data").glob("*.png"))
    return [*B.options(toys), "--kind", "union", "--maps", *map_files(toys, names, names[:6])]


def test_training(toys, union):  # noqa: F811
    R.main([*union, "--draw", "0"])
    log = [json.loads(line) for line in open(toys / "run/log.jsonl")]
    evals = [r for r in log if "val" in r]
    assert [r["step"] for r in evals] == [0, 3, 6]
    assert evals[0]["val_all"] == evals[0]["base"] == evals[0]["val_edge"] != evals[-1]["val_edge"]
    assert all(f"val_{k}" in evals[-1] for k in M.UNION)
    assert C.load(toy_model(), toys / "run/control.safetensors").kind == "union"


def test_pausing_changes_nothing(toys, union, monkeypatch):  # noqa: F811
    R.main([*union, "--draw", "0"])
    want = torch.load(toys / "run/state.pt", weights_only=True)["branch"]
    real, calls = R.T.loss_weights, []

    def stop_at_four(x):
        calls.append(1)
        if len(calls) == stop:
            R.signal.raise_signal(R.signal.SIGTERM)
        return real(x)
    stop = -1
    monkeypatch.setattr(R.T, "loss_weights", stop_at_four)
    R.main([*union, "--draw", "0"])
    stop, calls[:] = len(calls) // 2, []
    R.main([*union, "--draw", "0"])
    assert torch.load(toys / "run/state.pt", weights_only=True)["step"] < 6
    stop = -1
    R.main([*union, "--draw", "0", "--resume"])
    got = torch.load(toys / "run/state.pt", weights_only=True)["branch"]
    assert all(torch.equal(v, got[k]) for k, v in want.items())


def test_compiled_training_is_the_same(toys, union):  # noqa: F811
    done = []
    for how in ("off", "default"):
        R.main([*union, "--draw", "0", "--compile", how, "--lr", "1e-3"])
        done.append(torch.load(toys / "run/state.pt", weights_only=True)["branch"])
    assert all(torch.allclose(v, done[1][k], atol=1e-4) for k, v in done[0].items())


def test_sheet_of_a_run(toys, union, monkeypatch):  # noqa: F811
    monkeypatch.setattr(R.T.G, "teacher_sampling", lambda c: (2, "heun"))
    R.main([*union, "--draw", "3"])
    assert (toys / "run/held_000006.png").exists()


def test_guidance_repeats_rows_and_their_presence():
    inputs, maps, control = toy_inputs(), some_maps(), net()
    present = torch.eye(7, dtype=torch.bool)[:3]
    once = draw(control, maps, inputs, present)
    twice = draw(control, maps, [torch.cat([v, v]) for v in inputs], present)
    torch.testing.assert_close(twice, torch.cat([once, once]), atol=1e-5, rtol=1e-4)
