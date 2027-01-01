"""The net that draws a character from another side, on the CPU with a toy model: an untrained one changes nothing, the sprite it
looks at reaches the drawing, pairs are two views of one group and mirror together, and the test's scores and rule are what
evaluate_views.py says. No downloads, no GPU.

    python -m pytest research/controlnet/test_reference_view.py -q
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
import evaluate_views as V  # noqa: E402
import maps as M  # noqa: E402
import train_controlnet as R  # noqa: E402
import view_judge as J  # noqa: E402
from PIL import Image  # noqa: E402
from test_factorized_diffusion import Backend, Encoder, sprite  # noqa: E402
from test_train_lora_slider import FakeTexts, toy_inputs, toy_model  # noqa: E402

T = R.T


def run(model, inputs):
    with torch.no_grad():
        return model(*inputs[:5], sc=inputs[5])


def fill(control):
    with torch.no_grad():
        for name, p in control.branch.named_parameters():
            if name.startswith("link_"):
                p.normal_(0, 0.1)


def sprites(rows):
    return torch.cat([sprite((0.9 - 0.4 * i, 0.3 * i - 0.5, 0), (8 - i, 24 - i)) for i in range(rows)])


def test_untrained_branch_changes_nothing():
    plain, model, inputs = toy_model(), toy_model(), toy_inputs()
    want = run(plain, inputs)
    control = C.attach(model, reference=True)
    control.map = sprites(3)
    assert torch.equal(run(model, inputs), want)
    fill(control)
    first = run(model, inputs)
    assert (first - want).abs().max() > 1e-3
    control.map = sprites(3).flip(0)
    assert (run(model, inputs) - first).abs().max() > 1e-5   # another sprite, another drawing
    control.map = None
    assert torch.equal(run(model, inputs), want)


def test_each_row_sees_only_its_own_sprite():
    model, inputs = toy_model(), toy_inputs()
    control = C.attach(model, reference=True)
    fill(control)
    control.map = sprites(3)
    first = run(model, inputs)
    changed = sprites(3)
    changed[1] = changed[1].flip(-1) * 0.5
    control.map = changed
    apart = (run(model, inputs) - first).abs().amax((1, 2, 3))
    assert apart[1] > 1e-5 and apart[0] < 1e-6 and apart[2] < 1e-6
    twice = [torch.cat([v, v]) for v in inputs]   # guidance doubles the batch
    want = run(model, inputs)
    torch.testing.assert_close(run(model, twice), torch.cat([want, want]), atol=1e-5, rtol=1e-4)


def test_branch_looks_as_reference_attention_does():
    """Untrained, its 16x16 features are those of the base encoder under research/reference-attention, with a clean reference."""
    model, (x, t, pool, tokens, mask, sc) = toy_model(), toy_inputs()
    branch, other, seen = C.ReferenceBranch(model), sprites(3), {}
    torch.nn.init.dirac_(branch.link_16.weight)
    hook = model.fuse_16.register_forward_pre_hook(lambda m, a: seen.update(z=a[0][:3, model.outer_dim:]))
    with torch.no_grad(), V.Reference.__init__.__globals__["looking"](model, ("enc",), 3, [0, 1, 2], 1):
        model(torch.cat([x, other]), torch.cat([t, torch.zeros(3)]), *(torch.cat([v, v]) for v in (pool, tokens, mask)), sc=torch.cat([sc, other]))
        got = branch(other, x, t, pool, tokens, mask, sc)[1]
    hook.remove()
    torch.testing.assert_close(got, seen["z"], atol=1e-4, rtol=1e-3)


def test_view_words():
    assert M.view_words("red hood, full body, standing, back view, facing away") == "back view, facing away"
    assert M.view_words("knight, three-quarter view facing left") == "three-quarter view facing left"
    assert M.view_words("robe, rear three-quarter view, facing back-left") == "rear three-quarter view, facing back-left"
    assert M.view_words("a red apple") == "a red apple"


def groups(path, known):
    path.write_text(json.dumps(known))
    return str(path)


def test_pairs(tmp_path):
    names = ["a0", "a1", "a2", "b0", "b1", "c0", "d0"]
    file = groups(tmp_path / "g.json", {"a0": ["a", "front"], "a1": ["a", "back"], "a2": ["a", "back"], "b0": ["b", "front"], "b1": ["b", "side"],
                                        "c0": ["c", "front"]})
    source = M.Maps("view", file, names)
    assert source.missing == [5, 6]   # one view only, and not in the file
    pairs = source.keep([0, 1, 2, 3, 4]).pairs
    g = torch.Generator().manual_seed(0)
    pick = pairs.pick(4000, g)
    share = torch.bincount(pick, minlength=5) / 4000
    torch.testing.assert_close(share, torch.tensor([0.25, 0.125, 0.125, 0.25, 0.25]), atol=0.03, rtol=0)   # groups and views evenly
    for i, j in zip(pick.tolist(), pairs.partners(pick, g).tolist()):
        assert pairs.of[i][0] == pairs.of[j][0] and pairs.of[i][1] != pairs.of[j][1]
    assert torch.equal(pairs.partners([0, 3]), pairs.partners([0, 3]))

    source.sprites = torch.arange(5.0)[:, None, None, None] + torch.linspace(0, 0.5, 32).expand(5, 4, 32, 32)
    rows, flip = torch.tensor([1, 4]), torch.tensor([False, True])
    got = source.get(torch.zeros(2, 4, 32, 32), rows, flip, torch.Generator().manual_seed(1))
    assert torch.equal(got[0], source.sprites[0]) and torch.equal(got[1], source.sprites[3].flip(-1))
    with pytest.raises(SystemExit, match="maps"):
        M.Maps("view")


@pytest.fixture
def toys(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    rows, known = [], {}
    for i in range(12):
        name, view = f"s{i:02d}.png", ("front", "side", "back")[i % 3]
        a = np.zeros((32, 32, 4), np.uint8)
        a[6:26, 8 + i % 3:24 - i % 3] = (40 * (i // 3) + 60, 90, 20 * i, 255)
        Image.fromarray(a).save(folder / name)
        rows.append(json.dumps({"file": name, "caption": f"knight {i // 3}, {view} view, facing {'left' if view == 'side' else 'away'}"}))
        known[name] = [f"knight {i // 3}", view]
    (folder / "captions.jsonl").write_text("\n".join(rows))
    (tmp_path / "held.txt").write_text("\n".join(f"s{i:02d}.png" for i in (0, 1, 2)))
    groups(tmp_path / "groups.json", known)
    monkeypatch.setattr(T, "Texts", FakeTexts)
    monkeypatch.setattr(T, "load_teacher", lambda device, *_: toy_model().to(device).requires_grad_(False))
    monkeypatch.setattr(T.G, "teacher_sampling", lambda c: (2, "heun"))
    return tmp_path


def options(toys, *more):
    return ["--kind", "view", "--maps", str(toys / "groups.json"), "--data", str(toys / "data"), "--held-ids", str(toys / "held.txt"), "--out",
            str(toys / "run"), "--steps", "6", "--batch", "4", "--warmup", "2", "--eval-every", "3", "--lr", "1e-2", "--device", "cpu",
            "--model", "d62-1224", *more]


@pytest.mark.parametrize("kind", M.VIEWS)
def test_training_saving_and_loading(toys, kind):
    R.main([*options(toys, "--draw", "2"), "--kind", kind])
    log = [json.loads(line) for line in open(toys / "run/log.jsonl")]
    evals = [r for r in log if "val" in r]
    assert [r["step"] for r in evals] == [0, 3, 6] and evals[0]["val"] == evals[0]["base"] != evals[-1]["val"]
    model, inputs = toy_model(), toy_inputs()
    plain = run(model, inputs)
    control = C.load(model, toys / "run/control.safetensors")
    assert control.kind == kind and isinstance(control.branch, C.ReferenceBranch) == (kind == "view")
    assert control.branch.link_16.weight.abs().max() > 0
    if kind == "view":
        assert control.branch.mark.abs().max() > 0
    control.map = sprites(3)
    assert not torch.equal(run(model, inputs), plain)


def test_captions_of_the_view_alone(toys, monkeypatch):
    asked, real = [], FakeTexts.get

    def get(self, ids, enc=None):
        asked.extend(torch.as_tensor(ids).tolist())
        return real(self, ids, enc)
    monkeypatch.setattr(FakeTexts, "get", get)
    shares = []
    for share in ("0", "1"):
        asked.clear()
        R.main(options(toys, "--draw", "0", "--steps", "60", "--eval-every", "0", "--lr", "1e-4", "--only-view", share))
        shares.append(len(set(asked)))
    assert shares[1] <= 7 < shares[0]   # with 1: the three views, the mirrored side, the empty caption and two held-out captions


def test_groups_are_held_out_whole(toys):
    (toys / "held.txt").write_text("s00.png\ns01.png")
    with pytest.raises(SystemExit, match="whole groups"):
        R.main(options(toys, "--draw", "0"))


def test_draw(toys, monkeypatch):
    R.main(options(toys, "--draw", "0"))
    monkeypatch.setattr(D.G, "TorchBackend", Backend)
    monkeypatch.setattr(D.G, "TextEncoder", Encoder)
    monkeypatch.setattr(D.G.solstice_hub, "checkpoint", lambda c: c)
    out = toys / "back.png"
    rows = D.main(["--control", str(toys / "run/control.safetensors"), "--source", str(toys / "data/s00.png"), "--prompt", "knight, back view",
                   "--source-prompt", "knight, front view", "--out", str(out), "--seeds", "2", "--device", "cpu"])
    assert out.exists() and not torch.equal(rows["ControlNet"], rows["plain prompt"]) and not torch.equal(rows["fixed guide"], rows["plain prompt"])


def test_judge_swaps_left_and_right():
    judge, a = J.Judge(width=8).eval(), (np.random.default_rng(0).random((20, 32, 32, 4)) * 255).astype(np.uint8)
    seen, mirrored = judge.look(a), judge.look(a[:, :, ::-1])
    assert (np.array(J.MIRROR)[seen] == mirrored).all()
    assert sorted(J.MIRROR) == list(range(len(J.VIEWS)))


def test_judge_learns():
    a = np.zeros((64, 32, 32, 4), np.uint8)
    for i in range(64):
        a[i, 4:28, 12:20] = (200, 90 + i, 40, 255)
        if i % 2:
            a[i, 8:12, 20:28] = (90, 200, 40, 255)   # a nose to the right
    view, held = np.where(np.arange(64) % 2, "sideR", "back"), np.arange(64) >= 48
    judge = J.train(a, view, held, steps=60, batch=16)
    assert (np.array(J.VIEWS)[judge.look(a[48:])] == view[48:]).mean() > 0.9


def test_colour_distance():
    a = np.zeros((3, 32, 32, 4), np.uint8)
    a[:, 8:24, 8:24] = (200, 40, 40, 255)
    b = np.roll(a, 5, 2)                       # elsewhere: the same colours
    b[1, 8:12] = np.where(b[1, 8:12, :, 3:] > 0, np.array([40, 40, 200, 255], np.uint8), b[1, 8:12])
    b[2] = 0                                   # nothing drawn
    d = V.colour_distance(a, b)
    assert d[0] == pytest.approx(0, abs=1e-3) and d[1] > 0.02 and d[2] == 1
    np.testing.assert_allclose(V.colour_distance(b, a), d, atol=1e-4)


def test_the_rule():
    def found(colours, view):
        return {f"net-{n}": {"colours-prompt": colours, "view-prompt": view} for n in (1, 2)}
    lower, same, higher = (-.02, -.03, -.01), (0, -.01, .01), (.02, .01, .03)
    names = ["net-1", "net-2"]
    assert V.verdict(found(lower, higher), "prompt", names) == "better"
    assert V.verdict(found(lower, same), "prompt", names) == "colours closer, no clear cost"
    assert V.verdict(found(lower, lower), "prompt", names) == "not better" == V.verdict(found(same, higher), "prompt", names)
    one = found(lower, higher)
    one["net-2"]["colours-prompt"] = same      # both trainings have to agree
    assert V.verdict(one, "prompt", names) == "not better"
    nets = {f"net-1@{s:g}": {"colours": (c, 0, 0), "view": (v, 0, 0), "view-prompt": (0, -1, h)} for s, c, v, h in
            ((0.6, .03, .9, .1), (0.8, .02, .8, .01), (1.0, .01, .5, -.1), (1.2, .02, .7, .01))}
    assert V.best_strength(nets, [0.6, 0.8, 1.0, 1.2]) == 0.8   # 1.0 is closer but loses views; 0.8 and 1.2 are as near to 1


def test_requests_and_files(tmp_path, monkeypatch):
    asked = V.own_requests(False)
    assert len(asked) == 14 * 4 * 3 and not {r["who"] for r in asked} & {r["who"] for r in V.own_requests(True)}
    monkeypatch.setattr(V.G, "TorchBackend", Backend)
    monkeypatch.setattr(V.G, "TextEncoder", Encoder)
    monkeypatch.setattr(V.G.solstice_hub, "checkpoint", lambda c: c)
    control = C.attach(toy_model(), reference=True)
    fill(control)
    C.save(control, tmp_path / "net.safetensors", {"kind": "view"})
    a = V.E.to_bytes(sprites(3))
    np.savez(tmp_path / "given.npz", reference=a, target=a[::-1], who=["x", "x", "y"], view=["back", "sideR", "threeR"], tuning=[False, False, True],
             prompt=["x, back view", "x, side view, facing right", "y"], reference_prompt=["x, front view"] * 3)
    judge = J.Judge()
    from safetensors.torch import save_file
    save_file(judge.state_dict(), str(tmp_path / "judge.safetensors"))
    V.main(["draw", "--control", str(tmp_path / "net.safetensors"), "--sprites", str(tmp_path / "given.npz"), "--every", "56", "--seeds", "2",
            "--out", str(tmp_path / "t"), "--device", "cpu"])
    V.main(["draw", "--control", str(tmp_path / "net.safetensors"), "--sprites", str(tmp_path / "given.npz"), "--every", "169", "--seeds", "2",
            "--out", str(tmp_path / "u"), "--device", "cpu"])
    z, about = np.load(tmp_path / "u.npz"), json.loads((tmp_path / "u.json").read_text())
    assert about["given"] == [None, 1, 1] and about["rows"] == [0, 1, 1]
    assert (z["reference"][1] == a[1]).all() and (z["reference"][2] == a[1]).all()
    assert set(z.files) == {"reference", "prompt", "attend", "attend-view", "net-1", "net-1-view"}
    V.main(["score", str(tmp_path / "u"), "--judge", str(tmp_path / "judge.safetensors"), "--sprites", str(tmp_path / "given.npz")])
    s = np.load(tmp_path / "u-scores.npz")
    assert np.isnan(s["real/colours"][0]) and s["real/colours"][1] == pytest.approx(V.colour_distance(a[1:2], a[1:2])[0], abs=1e-3)


def test_published_scores():
    """The page's verdicts, from scores-views.npz."""
    names, verdicts = ["net-1", "net-2"], {}
    for run in ("turbo", "regular"):
        who, source, _, scores = V.published(run)
        assert len(set(who)) == 50 and set(source) == {"given", "drawn"}
        for part, only in (("all", None), ("given", source == "given"), ("drawn", source == "drawn")):
            found = V.results(who, scores, only)
            verdicts[run, part] = [V.verdict(found, free, names) for free in V.FREE]
    carries = "colours closer, no clear cost"
    assert verdicts == {("turbo", "all"): [carries, "not better"], ("turbo", "given"): ["better", "better"], ("turbo", "drawn"): ["not better"] * 2,
                        ("regular", "all"): ["not better"] * 2, ("regular", "given"): [carries, "better"], ("regular", "drawn"): ["not better"] * 2}
    for run, strength in (("tuning", 0.8), ("view-map-tuning", 0.6)):
        who, _, _, scores = V.published(run)
        assert V.best_strength(V.results(who, scores), V.STRENGTHS) == strength
