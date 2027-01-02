"""The rough net of research/controlnet, on the CPU with a toy model: its map holds what maps.py says and nothing more, it trains with few empty captions, and the test's scores and rule do what evaluate_gamedev.py says.

    python -m pytest research/controlnet/test_gamedev.py -q
"""
import json

import numpy as np
import torch
from test_controlnet import C, D, M, R, T, Backend, Encoder, sprite, stored, toy_model

import evaluate_gamedev as V  # test_controlnet.py put the folders on the path


def figure():
    """A head, a body and a belt, with a dark outline."""
    x = sprite((0.6, -0.2, -0.2), (6, 26))
    x[:, :3, 7:13, 7:25] = torch.tensor([0.7, 0.5, 0.2])[:, None, None]
    x[:, :3, 18:20, 7:25] = torch.tensor([-0.2, -0.1, 0.6])[:, None, None]
    return x


def test_rough_is_flat_art_in_about_the_same_colours():
    x = torch.cat([figure()] * 200)
    maps = M.rough(x, torch.Generator().manual_seed(0))
    assert maps.shape == (200, 4, 32, 32) and maps.min() >= 0 and maps.max() <= 1
    assert set(maps[:, 3].unique().tolist()) == {0, 1} and (maps[:, :3] * (1 - maps[:, 3:])).abs().max() == 0
    for m in maps:
        assert 1 <= len(torch.unique(m[:3, m[3] > 0], dim=1).T) <= 8           # a few flat colours
    want, got = M.drawing(x), maps
    both = want[:, 3:] * got[:, 3:]
    assert both.sum() / torch.maximum(want[:, 3:], got[:, 3:]).sum() > 0.75    # about the same place
    inner = both * (1 - M.dark_lines(x))
    assert ((want - got).abs()[:, :3] * inner).sum() / (3 * inner.sum()) < 0.12
    dark = (got[:, :3].amax(1) < 0.1) & (got[:, 3] > 0)
    assert dark.float().sum() / got[:, 3].sum() < 0.02                         # the outline is gone
    assert len({m.numpy().tobytes() for m in maps}) > 190                      # a new one each time


def test_rough_is_repeatable_and_forgets_the_outlines_colour():
    x = torch.cat([figure()] * 8)
    assert torch.equal(M.rough(x), M.rough(x))
    g = torch.Generator().manual_seed(1)
    first = M.rough(x, g)
    assert torch.equal(first, M.rough(x, torch.Generator().manual_seed(1))) and not torch.equal(first, M.rough(x, g))
    line = M.dark_lines(x)
    other = torch.cat([torch.where(line > 0, x[:, :3] + 0.05, x[:, :3]), x[:, 3:]], 1)
    assert line.any() and torch.equal(M.rough(other), M.rough(x))
    clear = torch.full((3, 4, 32, 32), -1.0)
    assert not M.rough(clear).any()                                            # an empty sprite is no error
    dot = clear.clone()
    dot[:, 3, 5, 5] = 1
    assert M.rough(dot).shape == (3, 4, 32, 32)


def test_rough_can_follow_regions(tmp_path):
    x = sprite((0.5, 0.5, 0.5), (4, 28))                                       # one colour: only the regions have parts
    data = np.zeros((1, 32, 32), np.uint8)
    data[0, 4:28, 4:28], data[0, 4:28, 4:12] = 1, 2
    maps = M.Maps("rough", stored(tmp_path, "segmentation", ["a"], data), ["a"])
    seen = []
    keep, M.rough = M.rough, lambda x, g, regions: seen.append(regions) or torch.zeros_like(x)
    try:
        for flip in (False, True):
            maps.get(x, torch.tensor([0]), torch.tensor([flip]), None)
    finally:
        M.rough = keep
    assert torch.equal(seen[0].flip(-1), seen[1]) and not torch.equal(seen[0], seen[1])
    count = lambda regions: np.mean([len(torch.unique(m[:3, m[3] > 0], dim=1).T) for m in M.rough(torch.cat([x] * 60), None, regions)])
    assert count(torch.from_numpy(data).expand(60, -1, -1)) > count(None) + 0.3


def test_rough_parts_and_shapes():
    labels = np.zeros((1, 32, 32), int)
    labels[0, 2:6, 2:6], labels[0, 2:6, 10:14], labels[0, 2:6, 14:20] = 1, 1, 2
    parts = M.pieces(labels)[0]
    assert len(np.unique(parts)) == 4                                          # two pieces of 1, one of 2, and nothing
    big = parts[3, 15]
    joined = M.join(parts, [big])
    assert (joined[2:6, 10:20] == big).all() and not joined[2:6, 2:6].any()    # only what touches a kept part joins it
    box = np.zeros((32, 32), bool)
    box[8:20, 5:25] = True
    assert np.array_equal(M.simple_shape(box, False), box)
    oval = M.simple_shape(box, True)
    assert 0.7 < (oval & box).sum() / box.sum() and not oval[8, 5]
    slant = np.abs(np.subtract(*np.mgrid[:32, :32])) < 3
    assert (M.simple_shape(slant, False) & slant).sum() / slant.sum() > 0.9
    paint = np.zeros((32, 32, 4), np.float32)
    paint[:16] = 1
    cells = M.in_cells(paint, 4, (0, 0))
    assert np.array_equal(cells, paint)


def test_few_empty_captions(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(T, "main", lambda argv: seen.update(argv=argv))
    R.main(["--kind", "rough", "--data", "x", "--out", str(tmp_path / "rough")])
    assert [seen["argv"][i + 1] for i, word in enumerate(seen["argv"]) if word == "--p-empty"][-1] == "0.1"


def control_file(folder, kind):
    control = C.attach(toy_model(), M.CHANNELS.get(kind, 3))
    with torch.no_grad():
        control.branch.link_32.weight.normal_(0, 0.5)
    C.save(control, folder / f"{kind}.safetensors", {"kind": kind})
    return str(folder / f"{kind}.safetensors")


def test_draw_command(tmp_path, monkeypatch):
    monkeypatch.setattr(D.G, "TorchBackend", Backend)
    monkeypatch.setattr(D.G, "TextEncoder", Encoder)
    source = tmp_path / "s.png"
    D.G.to_images(figure())[0].save(source)
    rows = D.main(["--control", control_file(tmp_path, "rough"), "--source", str(source), "--prompt", "owl", "--seeds", "2",
                   "--out", str(tmp_path / "o.png"), "--device", "cpu"])
    assert list(rows) == ["source", "plain prompt", "SDEdit", "ControlNet"] and (tmp_path / "o.png").exists()
    assert not torch.equal(rows["ControlNet"], rows["plain prompt"])


def test_what_is_asked():
    asked = V.rough_requests()
    assert len(asked) == 96 and len({r["who"] for r in asked}) == 24 and len({r["rgba"].tobytes() for r in asked}) == 96
    assert not set(V.names()) & set(V.names(True))
    for r in asked + V.rough_requests(True):
        full = r["rgba"][..., 3]
        assert set(np.unique(full)) == {0, 255} and 60 < (full > 0).sum() < 900
        assert r["colours"] == 1 or not any(w in r["prompt"] for w in ("red", "blue", "green"))
    for tuning in (False, True):                                               # only the words change
        plain, named = V.rough_requests(tuning), V.rough_requests(tuning, named=True)
        for p, q in zip(plain, named, strict=True):
            assert np.array_equal(p["rgba"], q["rgba"]) and p["right"] == q["right"] and p["prompt"] != q["prompt"]
            assert p["prompt"].split(", ")[1] == q["prompt"].split(", ")[-1]
        assert len({r["prompt"] for r in named}) == len(named) / 2


def test_scores_tell_flat_finished_and_wrong_apart():
    flat = np.stack([r["rgba"] for r in V.rough_requests()[:8]])
    assert V.fit(flat, flat)["overlap"].min() == 1 and V.fit(flat, flat)["box"].all() and V.colour_distance(flat, flat).max() < 1e-6
    moved = np.roll(flat, 1, 2)
    found = V.fit(flat, moved)
    assert found["overlap"].max() < 1 and not found["box"].any() and found["box_1"].all() and found["outline"].min() > 0.9
    swapped = flat[..., [2, 0, 1, 3]]
    assert V.colour_distance(flat, swapped).mean() > 0.1
    noisy = flat.copy()
    noisy[:, ::2, :, :3] //= 3
    assert V.detail(flat).max() < 0.2 < V.detail(noisy).min()
    outlined = flat.copy()
    ring = M.outline(torch.from_numpy((flat[..., 3:] > 0).astype(np.float32)).permute(0, 3, 1, 2))[:, 0].numpy() > 0
    outlined[ring, :3] = 0
    assert V.dark_edge(outlined).min() > 0.9 > V.dark_edge(flat).mean()
    assert V.colour_distance(flat, outlined).mean() < 0.06                     # an outline is no colour error


def test_rule():
    up, down, flat = (0.1, 0.05, 0.15), (-0.1, -0.15, -0.05), (0, -0.05, 0.05)
    g = lambda **more: [dict(dict(success=flat, kept=flat, right=flat, finished=flat, overlap=flat), **more)] * 2
    assert V.verdict(g(success=up)) == "better" and V.verdict(g()) == "not better"
    assert V.verdict(g(kept=up)) == "keeps the placeholder better, no clear cost"
    assert V.verdict(g(kept=up, right=down)) == "not better" and V.verdict(g(kept=up, finished=down)) == "not better"
    assert V.verdict([*g(success=up)[:1], *g()[:1]]) == "not better"           # both trainings have to agree
    drawn = {f"net-1@{s}": {"success": (v, 0, 0)} for s, v in ((0.6, 0.5), (0.8, 0.7), (1.0, 0.7), (1.2, 0.6))}
    assert V.best(drawn) == {"net": 1.0}


class Judge:
    """Recognises everything."""

    def __init__(self, device):
        self.materials, self.seen = torch.ones(8, 1), 0

    def look(self, rgba):
        return torch.ones(len(rgba), 1)

    def best(self, seen, names):
        return np.zeros(len(seen), int)


def test_the_whole_test_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(V.G, "TorchBackend", lambda *_, **__: Backend())
    monkeypatch.setattr(V.G, "TextEncoder", Encoder)
    monkeypatch.setattr(V.G.solstice_hub, "checkpoint", lambda name: name)
    monkeypatch.setattr(V.I, "Judge", Judge)
    monkeypatch.setattr(V, "captions_right", lambda judge, seen, captions: np.ones(len(captions), bool))
    monkeypatch.chdir(tmp_path)
    more, extra = ["--device", "cpu", "--seeds", "1"], ["--doodle", "lora"]
    np.savez("held.npz", rgba=V.E.to_bytes(torch.cat([figure()] * 3)), captions=np.array(["red crate, front view"] * 3))
    V.main(["limits", "--held", "held.npz", "--out", "limits.json"])
    assert set(json.loads((tmp_path / "limits.json").read_text())) == {"overlap", "colour", "detail", "edge", "wrong", "real"}
    net = control_file(tmp_path, "rough")
    V.main(["draw", "rough", "--tuning", "--every", "16", "--control", net, *extra, *more, "--out", "tune"])
    V.main(["score", "rough", "tune", "--device", "cpu"])
    assert set(json.loads((tmp_path / "tune-best.json").read_text())) == {"net", "sdedit", "doodle"}
    V.main(["draw", "rough", "--tuning", "--every", "20", *extra, *more, "--out", "free"])   # the free methods alone, as for Regular
    V.main(["score", "rough", "free", "--device", "cpu"])
    assert set(json.loads((tmp_path / "free-best.json").read_text())) == {"sdedit", "doodle"}
    V.main(["draw", "rough", "--named", "--best", "tune-best.json", "free-best.json", "--every", "24", "--control", net, net, *extra,
            "--held", "held.npz", *more, "--out", "test"])
    V.main(["score", "rough", "test", "--device", "cpu"])
    V.main(["sheets", "rough", "test"])
    z = np.load("test.npz")
    assert all(z[k].shape[1:] == (32, 32, 4) for k in z.files if k != "jobs") and len(z["given"]) == len(z["jobs"])
    same = [k for k in z.files if k.startswith("net-")]
    assert len(same) == 2 and np.array_equal(z[same[0]], z[same[1]]) and not np.array_equal(z[same[0]], z["prompt"])
    assert (tmp_path / "test-blind.png").exists() and (tmp_path / "test-example.png").exists()


def test_our_scores_are_the_ones_on_the_page(capsys):
    about, scores = V.published("turbo, colours named")
    found, gains, text = V.results(about["requests"], scores, np.ones(len(scores["request"]), bool))
    assert not about["tuning"] and len(scores["request"]) == 384 and "prompt" not in about["requests"][0]
    assert [round(100 * found[n]["success"][0], 1) for n in ("net-1@1.2", "sdedit@0.7", "prompt")] == [25.5, 34.6, 8.6]
    assert text == {"sdedit@0.7": "not better", "doodle@0.7": "not better", "prompt": "better"}
    V.main(["table", "rough"])
    said = capsys.readouterr().out
    assert said.count("##### ") == 6 and 'best: {' in said
