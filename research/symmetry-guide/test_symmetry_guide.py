"""research/symmetry-guide on the CPU with a toy model: the guide mirrors what it says and lets go when it says, running a
model both ways gives a symmetric answer, and the command draws a sheet. No downloads, no GPU.

    python -m pytest research/symmetry-guide/test_symmetry_guide.py -q
"""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "research/symmetry-guide")]
import generate as G  # noqa: E402
import symmetry as S  # noqa: E402
from test_train_lora_slider import TOY, toy_model  # noqa: E402

spec = importlib.util.spec_from_file_location("symmetry_draw", ROOT / "research/symmetry-guide/draw.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


class Backend:
    guided, self_cond, steps, sampler, device = False, True, 4, "heun", torch.device("cpu")

    def __init__(self, *_):
        self.model = toy_model()

    def call(self, x, t, condition, guidance, sc=None):
        tokens, mask, pool = condition
        return self.model(x, torch.full((len(x),), t), pool, tokens, mask, sc=sc)


class Encoder:
    def __init__(self, *_):
        pass

    def encode_many(self, prompts):
        c = TOY["constructor"]

        def rows(texts):
            g = [torch.Generator().manual_seed(sum(map(ord, t))) for t in texts]
            return (torch.stack([torch.randn(c["text_tokens"], c["text_dim"], generator=k) for k in g]),
                    torch.ones(len(texts), c["text_tokens"], dtype=torch.bool),
                    torch.stack([torch.randn(c["pool_dim"], generator=k) for k in g]))
        return rows(prompts), rows([""])


def box(left, right):
    x = torch.zeros(1, 4, 32, 32)
    x[:, 3] = -1
    x[:, 3, 8:24, left:right] = 1
    return x


def test_full_strength_is_exactly_symmetric():
    x = torch.rand(2, 4, 32, 32) * 2 - 1
    out = S.Mirror()(x, 0.7)
    assert torch.allclose(out, out.flip(-1), atol=1e-6) and S.symmetry(out).min() == 1
    half = S.Mirror(0.5)(x, 0.7)
    assert torch.allclose(half, (x + out) / 2, atol=1e-6)


def test_lets_go_below_the_end():
    x = torch.rand(1, 4, 32, 32)
    assert S.Mirror()(x, 0.49) is x and S.Mirror()(x, 0.5) is not x and S.Mirror(t_end=0)(x, 0.01) is not x


def test_own_middle():
    x = box(4, 14)   # left of the middle: symmetric in itself, not on the canvas
    assert S.symmetry(x).item() == 0
    assert torch.allclose(S.Mirror(centre="sprite")(x, 1.0), x)
    assert not torch.allclose(S.Mirror()(x, 1.0), x)


def test_swap_sides():
    assert S.swap_sides("left hand up, facing right") == "right hand up, facing left"
    assert S.swap_sides("bright copyright") == "bright copyright"


def test_both_ways_answers_the_same_for_the_mirrored_sprite():
    (c, empty), backend = Encoder().encode_many(["cat, facing left", "cat, facing right"]), Backend()
    one, two = (tuple(v[i:i + 1] for v in c) for i in (0, 1))
    x = torch.randn(1, 4, 32, 32)
    a = S.BothWays(backend, one, two).call(x, 0.9, one, 4.0)
    b = S.BothWays(backend, two, one).call(x.flip(-1), 0.9, two, 4.0)
    assert torch.allclose(a, b.flip(-1), atol=1e-4)
    assert torch.equal(S.BothWays(backend, one, two).call(x, 0.4, one, 4.0), backend.call(x, 0.4, one, 4.0))


def test_command(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(D.G, "solstice_hub", SimpleNamespace(checkpoint=str, DEFAULT_CHECKPOINT="toy"))
    (tmp_path / "prompts.txt").write_text("# two\ngate\nshield\n")
    out, scores = tmp_path / "sheet.png", tmp_path / "scores.json"
    blocks = D.main(["--prompts", str(tmp_path / "prompts.txt"), "--seeds", "2", "--out", str(out), "--json", str(scores),
                     "--device", "cpu"])
    assert out.is_file() and [len(rows) for _, rows in blocks] == [6, 6]
    found = json.loads(scores.read_text())["symmetry"]
    assert torch.tensor(found["all"]).min() == 1   # held to the end: exactly symmetric
    with pytest.raises(SystemExit):
        D.main(["--out", str(out)])


def test_table():
    """README.md's table has the numbers that table.py works out from results.csv."""
    spec = importlib.util.spec_from_file_location("symmetry_table", ROOT / "research/symmetry-guide/table.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    models = table.read()
    page = (ROOT / "research/symmetry-guide/README.md").read_text(encoding="utf-8")
    assert len(models) == 3
    for methods in models.values():
        for scores in methods.values():
            assert len(scores) == 9 and f"| {scores[table.KNIGHT]:.3f} |" in page
