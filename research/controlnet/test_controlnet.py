"""research/controlnet on the CPU with a toy model: an untrained branch changes nothing at all, the maps are what
maps.py says and mirror with their sprites, training moves only the branch, and files load on Regular and Turbo. No downloads, no GPU.

    python -m pytest research/controlnet/test_controlnet.py -q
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
import draw_controlnet as D  # noqa: E402
import evaluate_inputs as I  # noqa: E402
import maps as M  # noqa: E402
import solstice_control as S  # noqa: E402
import train_controlnet as R  # noqa: E402
from model import SolsticeGenerator  # noqa: E402
from test_factorized_diffusion import Backend, Encoder, sprite  # noqa: E402
from test_train_lora_slider import TOY, FakeTexts, sprite_folder, toy_inputs, toy_model  # noqa: E402

T = R.T


def run(model, inputs, **more):
    with torch.no_grad():
        return model(*inputs[:5], sc=inputs[5], **more)


def fill(control):
    """Stand in for training: the zero convolutions get values."""
    with torch.no_grad():
        for name, p in control.branch.named_parameters():
            if name.startswith(("link_", "read_map.2")):
                p.normal_(0, 0.1)


def maps(rows):
    return M.edge(torch.cat([sprite((0.5, 0, 0), (8 - i, 24 - i)) for i in range(rows)]))


def test_untrained_branch_is_exactly_the_base_model():
    plain, model, inputs = toy_model(), toy_model(), toy_inputs()
    want = run(plain, inputs)
    control = C.attach(model)
    assert torch.equal(run(model, inputs), want)          # no map
    control.map = maps(3)
    assert torch.equal(run(model, inputs), want)          # a map, zero convolutions still at zero
    assert control.branch.stem_conv.weight is not model.stem_conv.weight
    fill(control)
    assert (run(model, inputs) - want).abs().max() > 1e-3
    control.strength = 0.0
    assert torch.equal(run(model, inputs), want)
    control.strength = 1.0
    control.remove()
    assert torch.equal(run(model, inputs), want)


def test_each_link_reaches_the_output():
    model, inputs = toy_model(), toy_inputs()
    want, control = run(model, inputs), C.attach(model)
    control.map = maps(3)
    for name in ("link_32", "link_16", "link_8"):
        link = getattr(control.branch, name)
        torch.nn.init.normal_(link.weight, 0, 0.1)
        assert (run(model, inputs) - want).abs().max() > 1e-4, name
        torch.nn.init.zeros_(link.weight)


def test_branch_follows_the_models_own_encoder():
    """With an all-zero map reading, the copy computes the features the model itself hands to its decoder."""
    model, inputs, seen = toy_model(), toy_inputs(), {}
    model.fuse_16.register_forward_pre_hook(lambda m, a: seen.update(s16=a[0][:, model.outer_dim:]))
    model.fuse_32.register_forward_pre_hook(lambda m, a: seen.update(s32=a[0][:, model.stem_conv.out_channels:]))
    run(model, inputs)
    branch = C.Branch(model)
    for link in (branch.link_32, branch.link_16):
        torch.nn.init.dirac_(link.weight)
    with torch.no_grad():
        f32, f16, _ = branch(maps(3), *inputs[:5], sc=inputs[5])
    torch.testing.assert_close(f32, seen["s32"])
    torch.testing.assert_close(f16, seen["s16"])


def test_edge():
    x = sprite((0, 0, 0), (8, 24))
    lines, inside, _ = M.edge(x)[0]
    assert inside.sum() == 16 * 16 and lines.sum() == 16 * 4 - 4   # one dark outline, one colour inside it: no inner lines
    x[:, 3, 14:18, 14:18] = -1                                     # a hole has an edge of its own, without corners
    assert M.edge(x)[0, 0].sum() == 60 + 16
    assert M.edge(torch.ones(1, 4, 32, 32))[0, 0].sum() == 32 * 4 - 4   # a shape is closed at the canvas border
    y = sprite((0.5, 0.5, 0.5), (8, 24))
    y[:, :3, 9:23, 16:23] = -0.5                                   # two halves: the darker side of the seam
    lines = M.edge(y)[0, 0]
    assert lines[9:23, 16].sum() == 14 and lines[9:23, 15].sum() == 0 and lines.sum() == 60 + 14
    assert C.overlap(x, M.shape(x)).item() == 1


def test_scribble():
    x = torch.cat([sprite((0.5, 0, 0), (4, 28))] * 8)
    still = M.scribble(x)
    assert torch.equal(still[:, 0], M.edge(x)[:, 0]) and not still[:, 1:].any()
    drawn = M.scribble(x, torch.Generator().manual_seed(0))
    assert not torch.equal(drawn[0], drawn[1]) and 0.5 < drawn.sum() / still.sum() < 1.3
    far = torch.nn.functional.max_pool2d(still[:, :1], 7, 1, 3)
    assert (drawn[:, :1] * (1 - far)).sum() == 0                   # never far from the real line
    lines = torch.zeros(1, 1, 32, 32)
    lines[0, 0, 5, 3:7], lines[0, 0, 20, 3:12] = 1, 1
    assert M.long_lines(lines)[0, 0].sum(1).nonzero().flatten().tolist() == [20]


def stored(tmp_path, kind, names, data):
    torch.manual_seed(0)
    M.np.savez(tmp_path / f"{kind}.npz", kind=kind, names=M.np.array(names), maps=data, scores=M.np.zeros(0))
    return str(tmp_path / f"{kind}.npz")


def pose(shift=0.0):
    at = dict(head=(0, 6), nose=(1, 7), neck=(0, 10), shoulder=(3, 11), elbow=(6, 14), hand=(9, 18), hip=(2, 19), knee=(3, 24), foot=(3, 29))
    j = torch.ones(15, 3)
    for k, name in enumerate(M.JOINTS):
        x, j[k, 1] = at[name.split("_")[-1]]
        j[k, 0] = 16 + shift + x * (-1 if name.startswith("r_") else 1)
    return j


def test_stored_maps_mirror_with_their_sprites(tmp_path):
    x = torch.cat([sprite((0.5, 0, 0), (8 - i, 24)) for i in range(2)])
    flip = torch.tensor([False, True])
    mirrored = torch.stack([x[0], x[1].flip(-1)])
    data = M.np.random.default_rng(0).integers(1, 255, (2, 32, 32), M.np.uint8)
    for kind in ("depth", "segmentation"):
        source = M.Maps(kind, stored(tmp_path, kind, ["b", "a"], data), ["a", "b"])
        plain, turned = source.get(x, torch.arange(2)), source.get(mirrored, torch.arange(2), flip)
        assert torch.equal(turned[0], plain[0]) and torch.equal(turned[1], plain[1].flip(-1)) and not torch.equal(plain[0], plain[1])
    poses = torch.stack([pose(2), pose(-1)]).numpy()
    source = M.Maps("pose", stored(tmp_path, "pose", ["a", "b"], poses), ["a", "missing", "b"])
    assert source.missing == [1]
    plain, turned = source.get(x, torch.tensor([0, 2])), source.get(mirrored, torch.tensor([0, 2]), flip)
    assert torch.equal(turned[0], plain[0])
    assert torch.equal(turned[1].amax(0) > 0, plain[1].flip(-1).amax(0) > 0)        # the figure is turned around
    assert not torch.allclose(turned[1], plain[1].flip(-1))                         # and its right arm is now its left
    with pytest.raises(SystemExit, match="--maps"):
        M.Maps("depth")
    with pytest.raises(SystemExit, match="holds pose maps"):
        M.Maps("depth", str(tmp_path / "pose.npz"))


def test_pose_figure():
    j = pose()[None]
    whole = M.draw_pose(j)
    right = whole[0, :, :, :14].sum((1, 2))
    assert right[0] > right[2] and whole[0, 2, :, 18:].sum() > whole[0, 0, :, 18:].sum()   # right is red, left is blue
    k = M.JOINTS.index("r_hand")
    j[0, k, 2] = 0.5
    hidden = M.draw_pose(j)
    j[0, k, 2] = 0
    gone = M.draw_pose(j)
    assert whole.sum() > hidden.sum() > gone.sum()


def test_region_colours():
    regions = torch.zeros(2, 32, 32, dtype=torch.uint8)
    regions[:, 8:24, 8:24], regions[:, 10:14, 10:14] = 1, 2
    same = M.region_colours(regions)
    assert torch.equal(same[0], same[1]) and not same[0, :, 0, 0].any()
    drawn = M.region_colours(regions, torch.Generator().manual_seed(1))
    assert not torch.equal(drawn[0], drawn[1])
    assert all(len(torch.unique(v.flatten(1), dim=1)[0]) == 3 for v in drawn)


def test_guidance_doubles_the_maps():
    model, inputs = toy_model(), toy_inputs()
    control = C.attach(model)
    fill(control)
    control.map = maps(3)
    want = run(model, inputs)
    twice = [torch.cat([v, v]) for v in inputs]
    torch.testing.assert_close(run(model, twice), torch.cat([want, want]), atol=1e-5, rtol=1e-4)
    control.map = maps(2)
    with pytest.raises(ValueError, match="2 maps for a batch of 3"):
        run(model, inputs)


@pytest.fixture
def toys(tmp_path, monkeypatch):
    sprite_folder(tmp_path / "data", 12, 1.0)
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher", lambda device, *_: toy_model().to(device).requires_grad_(False))
    return tmp_path


def options(toys, *more):
    return ["--kind", "edge", "--data", str(toys / "data"), "--out", str(toys / "run"), "--steps", "6", "--batch", "4", "--warmup", "2",
            "--val-frac", "0.25", "--eval-every", "3", "--lr", "1e-2", "--device", "cpu", "--model", "d62-1224", *more]


def test_training_saving_and_loading(toys, monkeypatch):
    config = T.G.CONFIG
    frozen = {}

    def teacher(device, *_):
        frozen["model"] = toy_model().requires_grad_(False)
        return frozen["model"]
    monkeypatch.setattr(T, "load_teacher", teacher)
    monkeypatch.setattr(T.G, "teacher_sampling", lambda c: (2, "heun"))
    R.main(options(toys, "--draw", "2"))
    log = [json.loads(line) for line in open(toys / "run/log.jsonl")]
    evals = [r for r in log if "val" in r]
    assert [r["step"] for r in evals] == [0, 3, 6] and evals[0]["val"] == evals[0]["base"] != evals[-1]["val"]
    assert all("overlap" in r for r in evals) and (toys / "run/held_000006.png").exists()
    fresh = toy_model()
    hooked = frozen["model"].state_dict()
    assert all(torch.equal(v, hooked[k]) for k, v in fresh.state_dict().items())   # the base model did not move
    assert T.train.__module__ == "train_lora" and config is not None

    plain = run(toy_model(), toy_inputs())
    model = toy_model()
    control = C.load(model, toys / "run/control.safetensors")
    assert control.branch.link_32.weight.abs().max() > 0 and control.branch.read_map[2].weight.abs().max() > 0
    assert torch.equal(run(model, toy_inputs()), plain)
    control.map = maps(3)
    trained = run(model, toy_inputs())
    assert not torch.equal(trained, plain)

    # Turbo has a guidance input on top; the same file loads there, and the branch leaves it out
    turbo = SolsticeGenerator(**dict(TOY["constructor"], guidance=True)).eval()
    turbo.load_state_dict(toy_model().state_dict(), strict=False)
    C.load(turbo, toys / "run/control.safetensors").map = maps(3)
    torch.testing.assert_close(run(turbo, toy_inputs(), w=torch.full((3,), 4.0)), trained)


def test_held_ids_and_refused_options(toys):
    names = sorted(p.name for p in (toys / "data").glob("*.png"))[:2]
    (toys / "held.txt").write_text("\n".join(names))
    R.main(options(toys, "--draw", "0", "--held-ids", str(toys / "held.txt")))
    for more in (["--patience", "2"], ["--prior-frac", "0.5"]):
        with pytest.raises(SystemExit, match=more[0]):
            R.main(options(toys, *more))


@pytest.mark.parametrize("kind", M.KINDS)
def test_every_kind_trains(toys, kind):
    names, more = sorted(p.name for p in (toys / "data").glob("*.png")), []
    if kind in M.STORED:
        data = torch.stack([pose()] * 11).numpy() if kind == "pose" else M.np.ones((11, 32, 32), M.np.uint8)
        more = ["--maps", stored(toys, kind, names[1:], data)]      # one sprite has no map: it is left out
    if kind in M.VIEWS:   # more in test_reference_view.py
        (toys / "groups.json").write_text(json.dumps({n: [str(i // 2), str(i % 2)] for i, n in enumerate(names)}))
        (toys / "held.txt").write_text("\n".join(names[:2]))
        more = ["--maps", str(toys / "groups.json"), "--held-ids", str(toys / "held.txt"), "--val-frac", "0"]
    R.main([*options(toys, "--draw", "0"), "--kind", kind, *more])
    control = C.load(toy_model(), toys / "run/control.safetensors")
    assert control.kind == kind and control.branch.link_16.weight.abs().max() > 0


def test_pausing_and_resuming_changes_nothing(toys, monkeypatch, capsys):
    import os
    import signal
    R.main(options(toys, "--draw", "0"))
    whole = C.load(toy_model(), toys / "run/control.safetensors").branch.state_dict()
    (toys / "run/control.safetensors").unlink()
    real, calls = T.lr_factor, []

    def factor(step, *more):
        calls.append(step)
        if step == 4:
            os.kill(os.getpid(), signal.SIGTERM)
        return real(step, *more)
    monkeypatch.setattr(T, "lr_factor", factor)
    R.main(options(toys, "--draw", "0"))
    assert calls == [1, 2, 3, 4] and not (toys / "run/control.safetensors").exists()
    assert "paused after step 4" in capsys.readouterr().out
    R.main(options(toys, "--draw", "0", "--resume"))
    assert calls == [1, 2, 3, 4, 5, 6]
    again = C.load(toy_model(), toys / "run/control.safetensors").branch.state_dict()
    assert all(torch.equal(v, again[k]) for k, v in whole.items())


def test_compiled_training_is_the_same(toys, monkeypatch):
    real = torch.compile
    monkeypatch.setattr(torch, "compile", lambda m, mode=None: real(m, backend="aot_eager"))   # no C compiler needed
    saved = []
    for how in ("off", "default"):
        R.main([*options(toys, "--draw", "0"), "--compile", how, "--lr", "1e-3"])
        saved.append(C.load(toy_model(), toys / "run/control.safetensors").branch.state_dict())
    start = C.attach(toy_model()).branch.state_dict()
    assert all(torch.allclose(v, saved[1][k], atol=1e-5) for k, v in saved[0].items())
    assert saved[1]["link_16.weight"].abs().max() > 0 and not torch.equal(saved[1]["stem_conv.weight"], start["stem_conv.weight"])


def test_coco_points_become_joints():
    import estimate as E
    k = M.np.arange(34, dtype=M.np.float32).reshape(17, 2)
    k[:, 1] = 10
    j = E.coco_joints(k)
    assert j[M.JOINTS.index("r_hand"), 0] == k[10, 0] and j[M.JOINTS.index("l_knee"), 0] == k[13, 0]
    assert j[M.JOINTS.index("neck"), 0] == 11 and j[M.JOINTS.index("l_foot"), 1] == pytest.approx(10.7)


def test_draw(tmp_path, monkeypatch):
    model = toy_model()
    C.save(C.attach(model), tmp_path / "c.safetensors", {"kind": "edge"})
    monkeypatch.setattr(D.G, "TorchBackend", Backend)
    monkeypatch.setattr(D.G, "TextEncoder", Encoder)
    source = tmp_path / "s.png"
    D.G.to_images(sprite((0.5, 0, 0)))[0].save(source)
    rows = D.main(["--control", str(tmp_path / "c.safetensors"), "--source", str(source), "--prompt", "owl", "--seeds", "2",
                   "--out", str(tmp_path / "o.png"), "--device", "cpu"])
    assert torch.equal(rows["plain prompt"], rows["ControlNet"]) and not torch.equal(rows["plain prompt"], rows["fixed guide"])
    assert (tmp_path / "o.png").exists()


def test_published_scores_give_the_published_tables():
    import evaluate_controlnet as E
    found = E.tables(dict(np.load(E.HERE / "scores.npz")))
    assert {k: v["verdict"] for k, v in found.items()} == {
        (model, kind): "not better" if kind == "scribble" else "follows the map better, no clear cost"
        for model in ("turbo", "regular") for kind in E.KINDS}
    assert [round(100 * found["turbo", "edge"][m]["success"][0], 1) for m in ("guide", "edge-1", "edge-2")] == [77.0, 76.3, 76.8]
    assert round(found["regular", "depth"]["depth-1"]["map_gain"][0], 3) == 0.034


def test_one_pixel_of_tolerance_changes_only_the_scribble_verdict():
    import evaluate_controlnet as E
    scores = dict(np.load(E.HERE / "scores.npz"))
    strict, found = E.tables(scores), E.tables(scores, tolerant=True)
    assert {v["verdict"] for v in found.values()} == {"follows the map better, no clear cost"}
    assert {k for k in found if found[k]["verdict"] != strict[k]["verdict"]} == {("turbo", "scribble"), ("regular", "scribble")}
    assert round(100 * found["turbo", "scribble"]["scribble-1"]["success"][0], 1) == 77.1
    assert round(found["turbo", "edge"]["guide"]["map"][0], 2) == 0.95
    assert found["turbo", "depth"]["guide"]["map"] == strict["turbo", "depth"]["guide"]["map"]
    with pytest.raises(KeyError):   # never the strict score under a tolerant heading
        E.tables({k: v for k, v in scores.items() if not k.endswith("_tolerant")}, tolerant=True)


def test_outline_score_allows_one_pixel():
    import evaluate_controlnet as E

    def box(top, left, size=16):
        x = np.zeros((1, 32, 32, 4), np.uint8)
        x[:, top:top + size, left:left + size] = 255
        return x
    assert E.outline_score(box(8, 8), box(8, 8)).item() == 1
    assert E.outline_score(box(8, 8), box(9, 9)).item() == 1             # diagonally, too
    assert E.outline_score(box(8, 8), box(7, 7, 18)).item() == 1
    assert E.outline_score(box(8, 8), box(10, 10)).item() < 0.9
    assert E.outline_score(box(8, 8), box(8, 8, 8)).item() < 0.9         # part of it is missing
    assert E.outline_score(box(8, 8), np.zeros((1, 32, 32, 4), np.uint8)).item() == 0


def test_drawings_and_sheets_keep_their_order(tmp_path):
    import evaluate_controlnet as E
    x = np.random.default_rng(0).integers(0, 255, (len(E.REQUESTS), 2, 32, 32, 4), dtype=np.uint8)
    E.save_sheet(tmp_path / "a.png", x)
    assert (E.load_sheet(tmp_path / "a.png") == x).all()
    source = E.load_sheet(E.HERE / "drawings/turbo/source.png")
    assert (source[:8] == source[:1]).all()     # one subject, eight materials: the same source sprite
    assert not (source[0] == source[8]).all()


def test_map_scores():
    import evaluate_controlnet as E
    line = torch.zeros(1, 1, 32, 32)
    line[..., 10, 5:20] = 1
    moved = torch.roll(line, 1, 2)
    assert E.lines_shared(line, line, 0).item() == 1
    assert E.lines_shared(line, moved, 0).item() == 0
    assert E.lines_shared(line, moved, 1).item() == 1
    depth = torch.arange(1, 1025).float().reshape(1, 32, 32)
    assert abs(E.correlation(depth, 2 * depth).item() - 1) < 1e-4
    assert abs(E.correlation(depth, 1025 - depth).item() + 1) < 1e-4


def test_the_rule():
    import evaluate_controlnet as E
    up, flat, down = (0.1, 0.05, 0.15), (0.0, -0.05, 0.05), (-0.1, -0.15, -0.05)
    assert E.verdict([up, up], [up, up]) == "better than the guide"
    assert E.verdict([up, up], [up, flat]) == "follows the map better, no clear cost"
    assert E.verdict([up, up], [flat, down]) == "not better"
    assert E.verdict([up, flat], [up, up]) == "not better"


# --- inpaint and palette ---

def test_wide_maps_and_old_files(tmp_path):
    """A net takes the map channels of its kind, its file remembers them, and files with three channels load as before."""
    for channels, hidden in ((3, 32), (5, 32), (125, 128)):
        model, inputs = toy_model(), toy_inputs()
        want, control = run(model, inputs), C.attach(model, channels)
        control.map = torch.rand(3, channels, 32, 32)
        assert torch.equal(run(model, inputs), want)
        fill(control)
        drawn = run(model, inputs)
        C.save(control, tmp_path / "c.safetensors", {"kind": "edge"})
        again = toy_model()
        loaded = C.load(again, tmp_path / "c.safetensors")
        assert loaded.branch.read_map[0].weight.shape[:2] == (hidden, channels)
        loaded.map = control.map
        assert torch.equal(run(again, inputs), drawn) and not torch.equal(drawn, want)


def test_inpaint_hides_what_is_erased():
    x = torch.cat([sprite((0.5, 0, 0), (4, 28))] * 300)
    g = torch.Generator().manual_seed(0)
    regions = torch.zeros(300, 32, 32, dtype=torch.uint8)
    regions[:, 4:12, 4:28], regions[:, 12:28, 4:16], regions[:, 12:28, 16:28] = 1, 2, 3
    area = M.erased_areas(x, g, regions)
    assert set(area.unique().tolist()) == {0, 1} and (area * M.shape(x)).sum((1, 2, 3)).min() > 0
    share = (area.mean((1, 2, 3)) == 1).float().mean()
    assert 0.05 < share < 0.25                                         # about a tenth is erased completely
    maps = M.inpaint(x, area)
    other = torch.where(area > 0, torch.rand_like(x) * 2 - 1, x)       # another old part gives the same map
    assert maps.shape == (300, 5, 32, 32) and torch.equal(M.inpaint(other, area), maps)
    for a in area[:, 0]:                                               # every area is a full rectangle: no old outline
        ys, xs = a.nonzero().T
        assert a[ys.min():ys.max() + 1, xs.min():xs.max() + 1].all()
    again = M.erased_areas(x, torch.Generator().manual_seed(0), regions)
    assert torch.equal(again, area) and not torch.equal(M.erased_areas(x, g, regions), area)
    empty = torch.full((40, 4, 32, 32), -1.0)
    assert M.erased_areas(empty, g).any()                              # an empty sprite is no error


def test_inpaint_uses_mirrored_parts(tmp_path):
    data = M.np.zeros((1, 32, 32), M.np.uint8)
    data[0, 10:20, 4:9] = 1
    maps = M.Maps("inpaint", stored(tmp_path, "segmentation", ["a"], data), ["a"])
    seen = []
    keep, M.erased_areas = M.erased_areas, lambda x, g, regions: seen.append(regions) or torch.zeros_like(x[:, :1])
    try:
        for flip in (False, True):
            maps.get(sprite((0, 0, 0), (4, 28)), torch.tensor([0]), torch.tensor([flip]), None)
    finally:
        M.erased_areas = keep
    assert torch.equal(seen[0].flip(-1), seen[1]) and not torch.equal(seen[0], seen[1])


def test_palette_carries_colours_and_nothing_else():
    x = torch.cat([sprite((0.5, 0, 0), (4, 28)), sprite((0.5, 0, 0), (4, 28))])
    x[:, :3, 8:12, 8:24] = torch.tensor([-0.5, 0.25, 1.0])[:, None, None]
    moved = torch.roll(x, (2, -3), (2, 3))
    colours, present = M.colours_of(x, torch.tensor([4, 16]))
    assert present.sum(1).tolist() == [4, 16]
    own = {tuple(c) for c in ((x[0, :3] + 1) / 2)[:, x[0, 3] > 0].T.tolist()}
    assert {tuple(c) for c in colours[0][present[0]].tolist()} == own  # every colour of the sprite, and no other
    maps = M.palette(colours, present)
    assert maps.shape == (2, 125, 32, 32) and (maps == maps[:, :, :1, :1]).all()
    assert torch.allclose(maps[0], maps[1])                            # repeats change nothing
    assert torch.allclose(M.palette(*M.colours_of(moved, torch.tensor([4, 16]))), maps)
    assert torch.equal(M.palette(colours[:1].flip(1)), M.palette(colours[:1]))
    one = torch.tensor([[[0.3, 0.62, 0.9]]])                           # the exact value can be read back
    grid = M.palette(one)[0, :, 0, 0].view(5, 5, 5)
    at = torch.arange(5) / 4
    back = [(grid.sum(d) * at).sum().item() for d in ((1, 2), (0, 2), (0, 1))]
    assert back == pytest.approx([0.3, 0.62, 0.9], abs=1e-5)
    assert M.palette(torch.ones(1, 1, 3))[0, 124, 0, 0] == 1 and M.palette(torch.zeros(1, 1, 3))[0, 0, 0, 0] == 1


def test_inpaint_trains_with_few_empty_captions(toys, monkeypatch):
    seen = {}
    monkeypatch.setattr(T, "main", lambda argv: seen.update(argv=argv))
    for kind, want in (("inpaint", "0.1"), ("palette", "0.5")):
        R.main(["--kind", kind, "--data", "x", "--out", str(toys / kind)])
        argv = seen["argv"]
        assert [argv[i + 1] for i, word in enumerate(argv) if word == "--p-empty"][-1] == want   # the last one counts


def test_draw_inpaint_and_palette(tmp_path, monkeypatch):
    monkeypatch.setattr(D.G, "TorchBackend", Backend)
    monkeypatch.setattr(D.G, "TextEncoder", Encoder)
    source = tmp_path / "s.png"
    D.G.to_images(sprite((0.5, 0, 0)))[0].save(source)
    for kind in ("inpaint", "palette"):
        C.save(C.attach(toy_model(), M.CHANNELS[kind]), tmp_path / f"{kind}.safetensors", {"kind": kind})
    always = ["--prompt", "owl", "--seeds", "2", "--out", str(tmp_path / "o.png"), "--device", "cpu"]
    rows = D.main(["--control", str(tmp_path / "inpaint.safetensors"), "--source", str(source), "--box", "0", "0", "32", "12", *always])
    want = D.G.init_from_image(D.Image.open(source))
    below = want[..., 12:, :]
    got = rows["ControlNet"][..., 12:, :]
    assert torch.equal(got[:, 3] > 0, (below[:, 3] > 0).expand(2, -1, -1))
    assert ((got - below).abs() * (below[:, 3:] > 0)).max() < 1e-5     # what is kept is exact
    assert not torch.equal(rows["ControlNet"], rows["plain prompt"])
    rows = D.main(["--control", str(tmp_path / "palette.safetensors"), "--palette", "#000000,#ff0000,#00ff00,#0000ff", *always])
    assert torch.equal(rows["plain prompt"], rows["ControlNet"]) and (tmp_path / "o.png").exists()
    for wrong in (["--control", str(tmp_path / "palette.safetensors"), "--source", str(source)],
                  ["--control", str(tmp_path / "inpaint.safetensors"), "--source", str(source)],
                  ["--control", str(tmp_path / "palette.safetensors"), "--palette", "#000000,#ffffff"]):
        with pytest.raises(SystemExit):
            D.main([*wrong, *always])


def test_input_scores():
    x = M.np.zeros((1, 32, 32, 4), M.np.uint8)
    x[0, 8:24, 8:24] = (100, 100, 100, 255)
    area = M.np.zeros((1, 32, 32), bool)
    area[0, :16] = True
    assert I.step_across(x, area)[0] == 0
    x[0, :16, 8:24, :3] = 140
    assert I.step_across(x, area)[0] == pytest.approx(30)              # 40 in three of four channels
    colours = torch.tensor([[100, 100, 100], [140, 140, 140], [255, 0, 0]]) / 255
    distance, used = I.palette_distance(x, colours)
    assert distance[0] == pytest.approx(0, abs=1e-3) and used[0] == pytest.approx(2 / 3)
    assert I.palette_distance(x, colours[2:])[0][0] > 0.2


def test_input_areas_and_requests():
    x = sprite((0.5, 0, 0), (8, 28))
    assert I.head_area(x)[0, 0].any(1).nonzero().flatten().tolist() == list(range(16))
    d = torch.zeros(1, 1, 32, 32)
    d[..., 24:28] = 1
    assert I.hand_area(x, d)[0, 0].any(0).nonzero().flatten().tolist() == list(range(21, 32))
    assert len(I.requests("inpaint")) == 224 and len(I.requests("palette")) == 288
    assert not {r[0] for r in I.requests("palette")} & {r[0] for r in I.requests("palette", True)}
    assert not set(I.CHARACTERS) & set(I.TUNING_CHARACTERS)
    assert all(4 <= len(I.parse_palette(c)) <= 16 for c, _ in [*I.PALETTES.values(), *I.TUNING_PALETTES.values()])


def test_input_rules():
    up, down, flat = (0.1, 0.05, 0.15), (-0.1, -0.15, -0.05), (0, -0.05, 0.05)
    assert I.verdict("inpaint", [dict(success=up, join=flat)] * 2) == "better than the free method"
    assert I.verdict("inpaint", [dict(success=up, join=up)] * 2) == "not better"
    assert I.verdict("inpaint", [dict(success=flat, join=down)] * 2) == "joins better, no clear cost"
    assert I.verdict("inpaint", [dict(success=up, join=flat), dict(success=flat, join=flat)]) == "not better"
    assert I.verdict("palette", [dict(distance=down, subject=up)] * 2) == "better than naming the colours"
    assert I.verdict("palette", [dict(distance=down, subject=flat)] * 2) == "closer colours, no clear cost"
    assert I.verdict("palette", [dict(distance=down, subject=down)] * 2) == "not better"


@pytest.mark.parametrize("task", ("inpaint", "palette"))
def test_whole_test_draws_on_regular(tmp_path, monkeypatch, task):
    """Regular has no guidance built in, so every method also runs with the empty prompt."""
    monkeypatch.setattr(I.G, "TorchBackend", Backend)
    monkeypatch.setattr(I.G, "TextEncoder", Encoder)
    monkeypatch.setattr(I.D, "redraw", lambda *a, steps=None, **k: redraw(*a, steps=2, **k))
    monkeypatch.setattr(I.Drawer, "sample", lambda d, text, empty, seeds, guide=None, steps=2: I.G.sample(
        d.backend, text, empty, steps, 4.0, 0, "euler", len(seeds), palette=guide, seeds=seeds))
    C.save(C.attach(toy_model(), M.CHANNELS[task]), tmp_path / "c.safetensors", {"kind": task})
    I.main(["draw", task, "--control", str(tmp_path / "c.safetensors"), "--seeds", "1", "--every", "75", "--out", str(tmp_path / "t"), "--device", "cpu"])
    drawn = np.load(tmp_path / "t.npz")
    if task == "palette":
        assert set(drawn) == {"prompt", "named", "net-1", "lock"} and np.array_equal(drawn["net-1"], drawn["prompt"])
        return
    assert {"source", "area", "repaint", "held", "prompt", "net-1", "net-1-alone"} == set(drawn)
    for name in ("repaint", "held", "net-1"):
        assert np.array_equal(drawn[name][~drawn["area"]], drawn["source"][~drawn["area"]])   # the rest is kept exactly
    assert np.array_equal(drawn["net-1"], drawn["held"])                                      # untrained: the base model


redraw = I.D.redraw


def test_generate_py_uses_the_same_maps_and_net():
    """solstice_control.py, which generate.py --control needs, is a copy: same maps, same features, same numbers."""
    x = sprite((1.0, -0.5, 0.2))
    area = torch.zeros(1, 1, 32, 32)
    area[..., 4:14, 6:24] = 1
    for kind in ("edge", "scribble"):
        assert torch.equal(getattr(S, kind)(x), getattr(M, kind)(x))
    assert torch.equal(S.inpaint(x, area), M.inpaint(x, area))
    colours = torch.rand(1, 6, 3, generator=torch.Generator().manual_seed(1))
    assert torch.equal(S.palette(colours), M.palette(colours))
    for channels in (3, *M.CHANNELS.values()):
        model, inputs = toy_model(), toy_inputs()
        control = C.attach(model, channels)
        fill(control)
        control.map = torch.rand(1, channels, 32, 32, generator=torch.Generator().manual_seed(2))
        ours = run(model, inputs)
        control.remove()
        plain = run(model, inputs)
        theirs = S.Control(model, S.Branch(model, channels))
        theirs.branch.load_state_dict(control.branch.state_dict())
        theirs.map = control.map
        assert torch.equal(run(model, inputs), ours)
        assert not torch.equal(ours, plain)


def test_published_input_scores_give_the_published_tables():
    found = {(task, run): I.results(task, about["requests"], scores) for task in ("inpaint", "palette")
             for run in ("turbo", "regular") for about, scores in [I.published(task, run)]}
    assert {k: v[1] for k, v in found.items()} == {("inpaint", "turbo"): "joins better, no clear cost", ("inpaint", "regular"): "not better",
                                                   ("palette", "turbo"): "not better", ("palette", "regular"): "not better"}
    show = lambda task, run, what, by, digits, names: [round(by * found[task, run][0][n][what][0], digits) for n in names]
    methods = ("net-1", "net-2", "repaint", "held")
    assert show("inpaint", "turbo", "success", 100, 1, (*methods, "prompt")) == [89.2, 89.1, 88.7, 84.9, 93.5]
    assert show("inpaint", "turbo", "join", 1, 1, (*methods, "source")) == [48.4, 48.9, 50.7, 52.4, 43.1]
    assert show("inpaint", "regular", "success", 100, 1, (*methods, "prompt")) == [94.2, 93.8, 91.1, 93.8, 93.8]
    assert show("inpaint", "regular", "join", 1, 1, (*methods, "source")) == [47.9, 48.2, 49.1, 50.1, 43.5]
    assert show("palette", "turbo", "distance", 1, 3, ("prompt", "net-1", "net-2", "named", "lock")) == [0.105, 0.094, 0.095, 0.075, 0]
    assert show("palette", "turbo", "subject", 100, 1, ("prompt", "net-1", "net-2", "named", "lock")) == [99.7, 99.2, 99.5, 98.4, 98.7]
    for task, strength in (("inpaint", 0.6), ("palette", 1.2)):
        about, scores = I.published(task, "tuning")
        assert I.best_strength(task, about["requests"], scores, about["strengths"]) == strength
