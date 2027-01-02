"""Two nets in one drawing, on the CPU with a toy model: one net draws what it always did, two add up in any order, the start
and end steps, the average of velocities, MaxFusion's merge, and the whole test. No downloads, no GPU.

    python -m pytest research/controlnet/test_multi.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "research/controlnet"), str(ROOT / "research/factorized-diffusion")]
import combine  # noqa: E402
import controlnet as C  # noqa: E402
import evaluate_multi as X  # noqa: E402
import maps as M  # noqa: E402
import solstice_control as S  # noqa: E402
from test_controlnet import fill, maps, run  # noqa: E402
from test_factorized_diffusion import Backend, Encoder  # noqa: E402
from test_train_lora_slider import toy_inputs, toy_model  # noqa: E402


def two(module=C):
    """A toy model with two different nets on it, and its inputs."""
    model, nets = toy_model(), []
    for seed in (1, 2):
        torch.manual_seed(seed)
        net = C.attach(model) if module is C else S.Control(model, S.Branch(model))
        fill(net)
        net.map = maps(3).roll(seed, 2)
        nets.append(net)
    return model, nets, toy_inputs()


@pytest.mark.parametrize("module", (C, S))
def test_two_nets_add_their_features(module):
    model, (a, b), inputs = two(module)
    both = run(model, inputs)
    kept, b.map = b.map, None
    only_a = run(model, inputs)
    b.remove()
    assert torch.equal(run(model, inputs), only_a)   # a second net without a map, or none at all: the same
    b.hook(model)
    b.map, a.map, first = kept, None, a.map
    only_b = run(model, inputs)
    assert not torch.equal(both, only_a) and not torch.equal(both, only_b)
    a.map = first
    a.run(model, inputs[:5], {"sc": inputs[5]})
    b.run(model, inputs[:5], {"sc": inputs[5]})
    added = [x + y for x, y in zip(a.features, b.features)]
    b.map = None
    a.run = lambda *_: setattr(a, "features", added)   # one net that gives the sum
    for hook in a.hooks:
        hook.remove()
    a.hook(model)
    torch.testing.assert_close(run(model, inputs), both, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("module", (C, S))
def test_start_and_end(module):
    model, (a, b), inputs = two(module)
    b.remove()
    x, _, *rest = inputs
    at = lambda t: run(model, [x, torch.full((len(x),), t), *rest])
    full = {t: at(t) for t in (1.0, 0.75, 0.5, 0.25)}
    a.map, kept = None, a.map
    none = {t: at(t) for t in full}
    a.map = kept
    for start, end, works in ((0, 0.5, (1.0, 0.75)), (0.5, 1, (0.5, 0.25)), (0.25, 0.75, (0.75, 0.5)), (0, 1, tuple(full))):
        a.start, a.end = start, end
        for t in full:
            assert torch.equal(at(t), (full if t in works else none)[t]), (start, end, t)


def test_velocities():
    model, nets, inputs = two()

    class Direct:
        guided = True

        def call(self, x, *more):
            return run(model, inputs)
    got = {}
    for name, keep in (("a", (1, 0)), ("b", (0, 1)), ("none", (0, 0))):
        saved = [n.map for n in nets]
        for n, k in zip(nets, keep):
            n.map = n.map if k else None
        got[name] = run(model, inputs)
        for n, m in zip(nets, saved):
            n.map = m
    draw = lambda *weights: combine.Velocities(Direct(), nets, weights).call(inputs[0], 0.5, None, 4.0)
    torch.testing.assert_close(draw(.5, .5), (got["a"] + got["b"]) / 2)
    torch.testing.assert_close(draw(1, 1), got["a"] + got["b"] - got["none"], atol=1e-5, rtol=1e-4)
    assert all(n.map is not None for n in nets) and combine.Velocities(Direct(), nets, [1, 1]).guided


def test_maxfusion():
    a = torch.randn(1, 8, 4, 4, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(combine.maxfusion(a, 2 * a), 1.5 * a)                # they agree: the mean
    b = -a
    b[:, :, :2] *= 3                                                            # they don't: the one that stands out there
    got = combine.maxfusion(a, b)
    assert torch.equal(got[:, :, :2], b[:, :, :2]) and torch.equal(got[:, :, 2:], a[:, :, 2:])
    model, nets, inputs = two()
    both = run(model, inputs)
    merged = combine.MaxFusion(model, nets)
    assert not torch.equal(run(model, inputs), both)
    nets[1].map, kept = None, nets[1].map
    alone = run(model, inputs)
    merged.remove(model)
    assert torch.equal(run(model, inputs), alone)                               # one map: nothing to merge
    nets[1].map = kept
    assert torch.equal(run(model, inputs), both)


def test_what_is_asked():
    for task in X.TASKS:
        test, tuning = X.requests(task), X.requests(task, True)
        assert not {r["source"] for r in test} & {r["source"] for r in tuning}
        assert max(r["who"] for r in test) < len(X.subject_names(task, False)) and max(r["who"] for r in tuning) < len(X.subject_names(task, True))
    assert X.SETTINGS[X.SUM] == (1, 1, 1, 1) and X.SETTINGS[X.AVERAGE] == (.5, .5, 1, 1) and len(X.SETTINGS) == 11


def test_poses_and_areas():
    j = np.ones((15, 3), np.float32)
    for name, at in {"head": (16, 6), "nose": (16, 7), "neck": (16, 11), "r_shoulder": (13, 11), "l_shoulder": (19, 11), "r_hip": (14, 19), "l_hip": (18, 19)}.items():
        j[X.J[name], :2] = at
    up = X.posed(j, "arms up")
    assert up[X.J["r_hand"], 1] < up[X.J["r_shoulder"], 1] and up[X.J["r_hand"], 0] < 13 and up[X.J["l_hand"], 0] > 19
    assert (up[:3] == j[:3]).all() and (up[:, :2] >= 1).all() and (up[:, :2] <= 31).all()
    assert X.apart(up, up) == 0 and X.apart(up, up[X.SWAPPED]) == 0 and X.apart(up, X.posed(j, "arms out")) > 1
    assert [M.JOINTS[i] for i in X.SWAPPED][3:6] == ["l_shoulder", "l_elbow", "l_hand"]
    rgba = np.zeros((32, 32, 4), np.uint8)
    rgba[2:30, 10:22] = 255
    area = X.body_area(rgba, j)
    assert not area[:11, 10:22].any() and area[11:].all() and area[:, :10].all()


def test_rule():
    who = np.repeat(np.arange(10), 4)
    make = lambda share: dict(success=np.tile(np.arange(4) < share, 10))
    found = {"first": make(1), "second": make(2), "sum": make(3), "average": make(2)}
    assert X.verdict(found, "sum", who) == "better than either alone"
    assert X.verdict(found, "average", who) == "better than the first only"
    scores = {"line-art|first|map1": np.arange(101.0), "line-art|second|map2": np.arange(101.0)}
    assert X.limits(scores, "line-art") == [25, 75]                             # lines: more is better. colours: less


def test_the_whole_test_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(X.G, "TorchBackend", Backend)
    monkeypatch.setattr(X.G, "TextEncoder", Encoder)
    monkeypatch.setattr(X.Drawer, "joints", lambda d, rgba: [(np.random.default_rng(0).uniform(4, 28, (15, 3)).astype(np.float32), 0.9) for _ in rgba])

    class Judge:
        materials = torch.eye(8)
        look = staticmethod(lambda x: torch.eye(8)[:1].expand(len(x), -1))
        best = staticmethod(lambda seen, names: np.zeros(len(seen), int))
    monkeypatch.setattr(X.I, "Judge", lambda device: Judge)
    monkeypatch.setattr(X.G, "sample", lambda b, text, empty, steps, *a, **k: sample(b, text, empty, 2, *a, **k))
    nets, tasks = tmp_path / "nets", ["new-pose", "line-art", "scribble-colours", "outline-colours", "posed-rough", "new-hat"]
    nets.mkdir()
    for kind in {k for t in tasks for k in X.TASKS[t]}:
        C.save(C.attach(toy_model(), M.CHANNELS.get(kind, 3)), nets / f"{kind}.safetensors", {"kind": kind})
    always = ["--nets", str(nets), "--velocities", "--every", "40", "--seeds", "1", "--device", "cpu", "--tasks", *tasks]
    X.main(["draw", *always, "--tuning", "--out", str(tmp_path / "tune")])
    X.main(["score", str(tmp_path / "tune"), "--device", "cpu"])
    chosen = json.loads((tmp_path / "tune-chosen.json").read_text())
    assert set(chosen["setting"]) == set(chosen["limits"]) == set(tasks) and set(chosen["setting"].values()) <= set(X.SETTINGS)
    X.main(["draw", *always, "--chosen", str(tmp_path / "tune-chosen.json"), "--out", str(tmp_path / "test")])
    X.main(["score", str(tmp_path / "test"), "--chosen", str(tmp_path / "tune-chosen.json"), "--device", "cpu"])
    X.main(["sheets", str(tmp_path / "test")])
    z = np.load(tmp_path / "test-new-pose.npz")
    kept = ~z["given/area"]
    for name in ("first", "sum", "velocity average", "maxfusion", "neither"):   # untrained nets: the base model, and the head kept
        assert np.array_equal(z[name], z["neither"]) and np.array_equal(z[name][kept], z["given/source"][kept])
    assert (tmp_path / "test-line-art-example.png").exists() and (tmp_path / "test-line-art-blind-key.json").exists()


def test_the_published_scores_give_the_numbers_of_the_page():
    z = dict(np.load(Path(X.__file__).with_name("scores-multi.npz")))
    limit, page = json.loads(str(z["chosen"]))["limits"], Path(X.__file__).with_name("README.md").read_text()
    for run, better in ("turbo", set(X.TASKS) - {"new-pose", "depth-parts"}), ("regular", set()):
        mine = {k.removeprefix(run + "/"): v for k, v in z.items() if k.startswith(run + "/")}
        tasks = json.loads(str(mine.pop("about")))
        assert len(tasks) == {"turbo": 7, "regular": 3}[run]
        for task, about in tasks.items():
            who = np.array(about["who"])
            found = X.results(mine, task, who, limit[task])
            rate = [f"{100 * found[m]['success'].mean():.0f}%" for m in ("first", "second", "sum")]
            assert "| {} | {} | **{}** |".format(*rate) in page, task
            assert (X.verdict(found, "sum", who) == "better than either alone") == (task in better)


sample = X.G.sample
