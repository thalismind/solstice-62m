"""generate.py --control and solstice_control.py on the CPU with a toy model: what each kind of net needs, the maps, that the
net is really used and the kept pixels really kept, and plain errors for everything else. No downloads, no GPU.

    python -m pytest tests/test_control.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate as G  # noqa: E402
import solstice_control as S  # noqa: E402
from test_train_lora_slider import toy_model  # noqa: E402


class Backend:
    guided, self_cond, steps, sampler = True, False, 3, "euler"

    def __init__(self):
        self.device, self.model = torch.device("cpu"), toy_model().eval()

    def call(self, x, t, condition, guidance, sc=None):
        tokens, mask, pool = condition
        with torch.no_grad():
            return self.model(x, torch.full((len(x),), t), pool, tokens, mask)


class Encoder:
    def __init__(self, *args, **kwargs):
        pass

    def encode(self, prompt):
        g = torch.Generator().manual_seed(len(prompt))
        model = toy_model()
        width, pool = model.text_norm.weight.shape[0], model.pool_norm.weight.shape[0]
        row = torch.randn(1, 5, width, generator=g), torch.ones(1, 5, dtype=torch.bool), torch.randn(1, pool, generator=g)
        return row, row

    def encode_many(self, prompts):
        rows = [self.encode(p)[0] for p in prompts]
        return tuple(torch.cat(c) for c in zip(*rows)), self.encode("")[1]


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """A toy model for generate(), a sprite, and net(kind): a file with random weights for that kind."""
    monkeypatch.setattr(G, "make_backend", lambda *a, **k: Backend())
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    pixels = np.zeros((32, 32, 4), np.uint8)
    pixels[6:26, 8:24] = (30, 30, 30, 255)
    pixels[8:24, 10:22] = (200, 40, 40, 255)
    pixels[12:16, 10:22] = (250, 220, 90, 255)
    Image.fromarray(pixels).save(tmp_path / "sprite.png")

    def net(kind):
        from safetensors.torch import save_file
        torch.manual_seed(0)
        branch = S.Branch(toy_model(), {"inpaint": 5, "palette": 125, "rough": 4}.get(kind, 3))
        path = tmp_path / f"{kind}.safetensors"
        save_file({k: v.contiguous() for k, v in branch.state_dict().items()}, str(path), metadata={"format_version": S.FORMAT, "kind": kind})
        return path
    net.folder, net.sprite, net.pixels = tmp_path, tmp_path / "sprite.png", pixels
    return net


def draw(**more):
    return np.asarray(G.generate("a red box", "toy.safetensors", **more))


def test_every_kind_changes_the_sprite(toy, monkeypatch):
    monkeypatch.setattr(S, "ESTIMATORS", {k: lambda source, device: (lambda rgba: torch.rand(1, 3, 32, 32)) for k in S.MODELS})
    plain = draw()
    for kind in S.STRENGTH:
        given = {"palette": {"colours": "gb"}, "inpaint": {"image": toy.sprite, "box": (0, 0, 32, 12)}}.get(kind, {"image": toy.sprite})
        spec = S.make_control(toy(kind), **given)
        assert (spec.kind, spec.strength) == (kind, S.STRENGTH[kind])
        assert (draw(control=spec) != plain).any(), kind
        if kind != "inpaint":   # inpaint still keeps the rest
            assert (draw(control=S.make_control(toy(kind), strength=0, **given)) == plain).all(), kind


def test_inpaint_keeps_every_other_pixel(toy):
    mask = np.zeros((32, 32), np.uint8)
    mask[:12] = 255
    Image.fromarray(mask).save(toy.folder / "mask.png")
    net = toy("inpaint")
    spec = S.make_control(net, toy.sprite, box=(0, 0, 32, 12))
    got = draw(control=spec)
    assert (got[12:] == toy.pixels[12:]).all() and (got[:12] != toy.pixels[:12]).any()
    assert (draw(control=S.make_control(net, toy.sprite, toy.folder / "mask.png")) == got).all()
    locked = draw(control=spec, palette=G.make_palette("gb"))     # the palette only touches the area
    assert (locked[12:] == toy.pixels[12:]).all()
    assert {tuple(p[:3]) for p in locked[:12].reshape(-1, 4) if p[3]} <= {(15, 56, 15), (48, 98, 48), (139, 172, 15), (155, 188, 15)}
    many = [np.asarray(i) for _, _, _, i in G.iter_generate_many(["a red box", "a box"], "toy.safetensors", control=spec)]
    assert all((i[12:] == toy.pixels[12:]).all() for i in many)


def test_maps(toy):
    made = S.make_map(S.make_control(toy("inpaint"), toy.sprite, box=(0, 0, 32, 12)))
    assert made.shape == (1, 5, 32, 32) and not made[:, :4, :12].any() and made[:, 4, :12].all() and not made[:, 4, 12:].any()
    assert torch.allclose(made[0, :3, 20, 12], torch.tensor([200, 40, 40]) / 255)
    own = S.make_control(toy("palette"), toy.sprite)
    assert {tuple((c * 255).round().int().tolist()) for c in own.colours} == {(30, 30, 30), (200, 40, 40), (250, 220, 90)}
    grid = S.make_map(own)
    assert grid.shape == (1, 125, 32, 32) and (grid == grid[..., :1, :1]).all()
    flat = S.make_map(S.make_control(toy("rough"), toy.sprite))   # its colours and its shape, nothing else
    assert flat.shape == (1, 4, 32, 32) and not flat[:, :, :6].any() and flat[0, 3, 6:26, 8:24].all()
    assert torch.allclose(flat[0, :, 20, 12], torch.tensor([200, 40, 40, 255]) / 255)
    mixed = S.palette(own.colours.flip(0)[None])
    assert torch.equal(mixed, grid)   # neither the order nor repeats matter


@pytest.mark.parametrize("kind, given, says", [
    ("inpaint", {"image": 1}, "mask or a box"), ("inpaint", {"image": 1, "box": (0, 0, 40, 8)}, "0 to 32"),
    ("inpaint", {"box": (0, 0, 8, 8)}, "needs the sprite"), ("edge", {"image": 1, "box": (0, 0, 8, 8)}, "for inpaint nets"),
    ("edge", {}, "needs the sprite"), ("rough", {}, "flat colours"), ("edge", {"image": 1, "colours": "gb"}, "for palette nets"), ("palette", {}, "needs colours"),
    ("palette", {"colours": "#000000,#ffffff"}, "4 to 16"), ("palette", {"colours": "gb", "image": 1}, "not both")])
def test_wrong_input(toy, kind, given, says):
    if given.get("image"):
        given = {**given, "image": toy.sprite}
    with pytest.raises(ValueError, match=says):
        S.make_control(toy(kind), **given)


def test_wrong_files(toy):
    Image.new("RGBA", (64, 64)).save(toy.folder / "big.png")
    Image.new("RGB", (32, 32)).save(toy.folder / "full.png")
    for name, says in (("big.png", "32x32"), ("full.png", "transparent background")):
        with pytest.raises(ValueError, match=says):
            S.make_control(toy("edge"), toy.folder / name)
    with pytest.raises(ValueError, match="no white pixels"):
        S.make_control(toy("inpaint"), toy.sprite, toy.folder / "full.png")
    with pytest.raises(ValueError, match="readable"):
        S.make_control(toy.sprite, toy.sprite)
    spec = S.make_control(toy("edge"), toy.sprite)
    for option in ("compiled", "cuda_graph"):
        backend = Backend()
        setattr(backend, option, True)
        with pytest.raises(ValueError, match="torch engine"):
            S.attach(backend, spec)
    with pytest.raises(ValueError, match="BNS and fitted"):
        G.validate_sampling(None, 11, "bns", "uniform", 4.0, "prism-60m", control=spec)


def test_command_line(toy, monkeypatch, capsys):
    monkeypatch.setattr(G.solstice_hub, "checkpoint", lambda name=None: Path("toy.safetensors"))
    out = toy.folder / "out.png"
    base = ["generate.py", "--prompt", "a red box", "--output", str(out), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", [*base, "--control", str(toy("inpaint")), "--control-image", str(toy.sprite),
                                      "--control-box", "0", "0", "32", "12", "--control-strength", "0.8"])
    G.main()
    image = Image.open(out)
    assert (np.asarray(image)[12:] == toy.pixels[12:]).all() and "ControlNet: inpaint 0.8" in image.text["parameters"]
    monkeypatch.setattr(sys, "argv", [*base, "--control-image", str(toy.sprite)])
    with pytest.raises(SystemExit):
        G.main()
    assert "need --control" in capsys.readouterr().err


def test_several_nets(toy):
    edge, rough, palette = (S.make_control(toy(k), toy.sprite) for k in ("edge", "rough", "palette"))
    one, both = draw(control=edge), draw(control=[edge, rough])
    assert (draw(control=[edge]) == one).all() and (draw(control=[]) == draw()).all()
    assert (both != one).any() and (both != draw(control=rough)).any()
    off = S.make_control(toy("rough"), toy.sprite, strength=0)
    assert (draw(control=[edge, off]) == one).all()                  # a net at strength 0 changes nothing
    inpaint = S.make_control(toy("inpaint"), toy.sprite, box=(0, 0, 32, 12))
    for pair in ([inpaint, palette], [palette, inpaint]):
        assert (draw(control=pair)[12:] == toy.pixels[12:]).all()    # in any order, the rest is kept
    with pytest.raises(ValueError, match="only one inpaint"):
        draw(control=[inpaint, inpaint])


def test_line_drawing(toy):
    """Black lines on white or on transparent give the map of the same lines around a white fill."""
    line = np.zeros((32, 32), bool)
    for i in range(10):   # a diamond whose pixels only touch at the corners, with a line across
        line[[6 + i, 25 - i, 6 + i, 25 - i], [15 - i, 15 - i, 16 + i, 16 + i]] = True
    line[15, 7:25] = True
    inside = (line.cumsum(1) > 0) & (line[:, ::-1].cumsum(1)[:, ::-1] > 0)
    black, white, clear = (0, 0, 0, 255), (255, 255, 255, 255), (0, 0, 0, 0)
    for name, page in (("filled", clear), ("white", white), ("clear", clear)):
        pixels = np.where(inside[..., None], clear if name == "clear" else white, page)
        pixels[line] = black
        Image.fromarray(pixels.astype(np.uint8)).save(toy.folder / f"{name}.png")
    Image.open(toy.folder / "white.png").convert("RGB").save(toy.folder / "white.png")
    for kind in ("edge", "scribble"):
        make = lambda name, **more: S.make_map(S.make_control(toy(kind), toy.folder / f"{name}.png", **more))  # noqa: B023
        want = make("filled")
        assert (want[0, 0].numpy()[line] == 1).all() and (kind == "scribble" or (want[0, 1].numpy() == inside).all())
        for name in ("filled", "white", "clear"):
            assert torch.equal(make(name, lines=True), want), (kind, name)
    hollow = S.make_map(S.make_control(toy("edge"), toy.folder / "clear.png"))
    assert (hollow[0, 1].numpy() == line).all()   # without the option it is read as a sprite, as before
    for picture in (line & (np.arange(32) > 9)[:, None] & (np.arange(32) != 15)[:, None], line | True, line & False):
        Image.fromarray((~picture * 255).astype(np.uint8)).save(toy.folder / "open.png")   # a gap, all black, all white
        with pytest.raises(ValueError, match="without gaps"):
            S.make_control(toy("edge"), toy.folder / "open.png", lines=True)
    with pytest.raises(ValueError, match="for edge and scribble"):
        S.make_control(toy("rough"), toy.sprite, lines=True)


def test_line_drawing_on_the_command_line(toy, monkeypatch):
    monkeypatch.setattr(G.solstice_hub, "checkpoint", lambda name=None: Path("toy.safetensors"))
    page = np.full((32, 32), 255, np.uint8)
    page[8:24, 8:24] = 0
    page[9:23, 9:23] = 255
    Image.fromarray(page).save(toy.folder / "box.png")
    out, edge = toy.folder / "out.png", str(toy("edge"))
    monkeypatch.setattr(sys, "argv", ["generate.py", "--prompt", "a red box", "--output", str(out), "--device", "cpu", "--control", edge,
                                      "--control-lines", "--control-image", str(toy.folder / "box.png"), "--control-strength", "0.8"])
    G.main()
    assert (np.asarray(Image.open(out)) == draw(control=S.make_control(edge, toy.folder / "box.png", lines=True, strength=0.8))).all()


def test_start_and_end(toy):
    make = lambda **more: draw(control=S.make_control(toy("edge"), toy.sprite, **more))
    assert (make(start=0, end=1) == make()).all()
    assert len({make(**w).tobytes() for w in ({}, {"end": 0.5}, {"start": 0.5})} | {draw().tobytes()}) == 4
    for start, end in ((0.5, 0.5), (0.6, 0.2), (-1, 1), (0, 2)):
        with pytest.raises(ValueError, match="from 0 to 1"):
            make(start=start, end=end)


def test_several_nets_on_the_command_line(toy, monkeypatch, capsys):
    monkeypatch.setattr(G.solstice_hub, "checkpoint", lambda name=None: Path("toy.safetensors"))
    out, sprite = toy.folder / "out.png", str(toy.sprite)
    edge, rough = (["--control", str(toy(k)), "--control-image", sprite] for k in ("edge", "rough"))

    def command(*given):
        monkeypatch.setattr(sys, "argv", ["generate.py", "--prompt", "a red box", "--output", str(out), "--device", "cpu", *given])
        G.main()
        return np.asarray(Image.open(out)), Image.open(out).text["parameters"]
    got, text = command(*edge, "--control-strength", "0.4", *rough, "--control-end", "0.5")
    want = [S.make_control(toy("edge"), toy.sprite, strength=0.4), S.make_control(toy("rough"), toy.sprite, end=0.5)]
    assert (got == draw(control=want)).all() and "ControlNet: edge 0.4 + rough 1.2 (0 to 0.5)" in text
    assert (command(*edge)[0] == command(*edge[2:], *edge[:2])[0]).all()   # one net: its options may come first
    for wrong, says in (([*edge[2:], *edge[:2], *rough], "after its own --control"), ([*edge, *edge[2:]], "given twice")):
        with pytest.raises(SystemExit):
            command(*wrong)
        assert says in capsys.readouterr().err


@pytest.fixture
def union(toy):
    """The all-in-one net with random weights."""
    from safetensors.torch import save_file
    torch.manual_seed(1)
    channels = {k: {"inpaint": 5, "rough": 4}.get(k, 3) for k in ("edge", "scribble", "depth", "segmentation", "pose", "inpaint", "rough")}
    branch = S.UnionBranch(toy_model(), channels)
    path = toy.folder / "all-in-one.safetensors"
    save_file({k: v.contiguous() for k, v in branch.state_dict().items()}, str(path),
              metadata={"format_version": S.UNION_FORMAT, "kind": "union", "kinds": ",".join(channels)})
    return path


def test_all_in_one(toy, union, monkeypatch):
    monkeypatch.setattr(S, "ESTIMATORS", {k: lambda source, device: (lambda rgba: torch.ones(1, 3, 32, 32)) for k in S.MODELS})
    plain, seen = draw(), set()
    make = lambda kind, **more: S.make_control(union, toy.sprite, kind=kind, **({"box": (0, 0, 32, 12)} if kind == "inpaint" else {}), **more)  # noqa: E731
    assert set(S.UNION_STRENGTH) == set(S.STRENGTH) - {"palette"}
    for kind, strength in S.UNION_STRENGTH.items():
        assert S.settle([make(kind)])[0].strength == strength
        got = draw(control=make(kind))
        seen.add(got.tobytes())
        assert (got == draw(control=make(kind, strength=strength))).all() and (got != plain).any()
    assert len(seen) == len(S.UNION_STRENGTH)
    edge, rough, pose = make("edge"), make("rough"), make("pose")
    both = draw(control=[edge, rough])
    assert (both == draw(control=[rough, edge])).all() and (both == draw(control=[make("edge", strength=1.0), rough])).all()
    assert all((both != draw(control=one)).any() for one in (edge, rough))
    assert [s.strength for s in S.settle([edge, pose])] == [1.2, 1.2]
    assert (draw(control=[edge, make("rough", start=0.9999)]) == draw(control=make("edge", strength=1.0))).all()   # not there yet: absent
    assert (draw(control=[edge, make("rough", end=0.5)]) != both).any()
    kept = draw(control=[make("inpaint"), pose])
    assert (kept[12:] == toy.pixels[12:]).all() and (kept[:12] != toy.pixels[:12]).any()
    mixed = draw(control=[edge, S.make_control(toy("palette"), toy.sprite)])   # beside a net of its own
    assert (mixed != draw(control=edge)).any()
    for given, says in (([make("edge", strength=0.5), make("rough", strength=1.0)], "share one strength"), ([edge, edge], "given twice")):
        with pytest.raises(ValueError, match=says):
            draw(control=given)
    for path, kind, says in ((union, None, "say which one"), (union, "palette", "doesn't read palette"), (toy("edge"), "depth", "reads edge maps, not depth")):
        with pytest.raises(ValueError, match=says):
            S.make_control(path, toy.sprite, kind=kind)


def test_all_in_one_runs_once(toy, union, monkeypatch):
    calls, forward = [], S.UnionBranch.forward
    monkeypatch.setattr(S.UnionBranch, "forward", lambda self, control, *a, **k: (calls.append(tuple(control)), forward(self, control, *a, **k))[1])
    draw(control=[S.make_control(union, toy.sprite, kind=k) for k in ("edge", "rough")])
    assert calls == [("edge", "rough")] * 3


def test_ready_made_maps(toy, union):
    """A map saved as a PNG draws what the sprite it was made from draws; anything else is refused."""
    given = {"edge": {}, "scribble": {}, "rough": {}, "inpaint": {"box": (0, 0, 32, 12)}, "palette": {}}
    files = {}
    for kind, more in given.items():
        spec = S.make_control(toy(kind), toy.sprite, **more)
        made = S.make_map(spec)
        if kind == "inpaint":   # magenta at half opacity marks the area
            made = made[:, :4] + made[:, 4:] * torch.tensor([1, 0, 1, 0.5]).view(1, 4, 1, 1)
        elif kind == "palette":
            made = torch.zeros(1, 4, 32, 32)
            for n, colour in enumerate((*spec.colours.unique(dim=0), torch.tensor([0.2, 0.4, 0.6]))):
                made[0, :3, n], made[0, 3, n] = colour[:, None], 1
        pixels = (made[0].permute(1, 2, 0) * 255).round().to(torch.uint8).numpy()
        files[kind] = toy.folder / f"map-{kind}.png"
        Image.fromarray(pixels).save(files[kind])
        ready = S.make_control(toy(kind), map=files[kind])
        if kind == "palette":
            assert len(ready.colours) == 4 and S.make_map(ready).shape == (1, 125, 32, 32)
            continue
        assert torch.allclose(S.make_map(ready), S.make_map(spec), atol=1e-6)
        assert (np.abs(draw(control=ready).astype(int) - draw(control=spec)) <= 1).all(), kind
        ours = S.make_control(union, map=files[kind], kind=kind)
        assert (np.abs(draw(control=ours).astype(int) - draw(control=S.make_control(union, toy.sprite, kind=kind, **more))) <= 1).all(), kind
    for kind in given:
        for other, file in files.items():
            if other != kind and (kind, other) != ("rough", "palette"):   # flat colours are a placeholder too
                with pytest.raises(ValueError, match=f"isn't an? {kind} map"):
                    S.make_control(toy(kind), map=file)
    Image.new("RGB", (64, 64)).save(toy.folder / "large.png")
    with pytest.raises(ValueError, match="must be 32x32, not 64x64"):
        S.make_control(toy("depth"), map=toy.folder / "large.png")
    for kind in ("depth", "segmentation", "pose"):
        with pytest.raises(ValueError, match=f"isn't a {kind} map"):
            S.make_control(toy(kind), map=toy.sprite)
    with pytest.raises(ValueError, match="goes alone"):
        S.make_control(toy("edge"), toy.sprite, map=files["edge"])


def test_depth_segmentation_and_pose_maps(toy):
    depth = torch.zeros(1, 3, 32, 32)
    depth[:, 1, 6:26, 8:24], depth[:, 0, 6:26, 8:24] = 1, torch.linspace(0.1, 1, 16)
    regions = torch.zeros(1, 32, 32)
    regions[:, 6:16, 8:24], regions[:, 16:26, 8:24] = 1, 2
    joints = torch.ones(1, 15, 3)
    joints[0, :, 0], joints[0, :, 1], joints[0, 5, 2] = torch.linspace(4, 28, 15), torch.tensor([5.0, 20.0] * 7 + [9.0]), 0.5
    for kind, made in (("depth", depth), ("segmentation", S.region_colours(regions)), ("pose", S.draw_pose(joints))):
        file = toy.folder / f"{kind}.png"
        Image.fromarray((made[0].permute(1, 2, 0) * 255).to(torch.uint8).numpy()).save(file)   # cut, not rounded
        assert torch.allclose(S.make_map(S.make_control(toy(kind), map=file)), made, atol=1.01 / 255)


def test_all_in_one_and_maps_on_the_command_line(toy, union, monkeypatch, capsys):
    monkeypatch.setattr(G.solstice_hub, "checkpoint", lambda name=None: Path("toy.safetensors"))
    out, sprite, ready = toy.folder / "out.png", str(toy.sprite), toy.folder / "edge-map.png"
    made = S.make_map(S.make_control(toy("edge"), toy.sprite))[0].permute(1, 2, 0)
    Image.fromarray((made * 255).to(torch.uint8).numpy()).save(ready)

    def command(*given):
        monkeypatch.setattr(sys, "argv", ["generate.py", "--prompt", "a red box", "--output", str(out), "--device", "cpu", *map(str, given)])
        G.main()
        return np.asarray(Image.open(out)), Image.open(out).text["parameters"]
    got, text = command("--control", union, "--control-kind", "edge", "--control-map", ready,
                        "--control", union, "--control-kind", "rough", "--control-image", sprite)
    want = [S.make_control(union, map=ready, kind="edge"), S.make_control(union, toy.sprite, kind="rough")]
    assert (got == draw(control=want)).all() and "ControlNet: all-in-one edge 1 + all-in-one rough 1" in text
    with pytest.raises(SystemExit):
        command("--control", union, "--control-image", sprite)
    assert "--control-kind" in capsys.readouterr().err
