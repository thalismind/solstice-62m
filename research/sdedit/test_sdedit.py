"""research/sdedit on the CPU with a toy model: a tiny start level keeps the sprite, level 1 is a new draw, the result is
generate.py's --init-image, and the command draws a sheet. No downloads, no GPU.

    python -m pytest research/sdedit/test_sdedit.py -q
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "research/sdedit")]
import generate as G  # noqa: E402
import sdedit as S  # noqa: E402
from test_train_lora_slider import TOY, toy_model  # noqa: E402

spec = importlib.util.spec_from_file_location("sdedit_compare", ROOT / "research/sdedit/compare.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


class Backend:
    self_cond, steps, device = True, 10, torch.device("cpu")

    def __init__(self, *_, guided=False):
        self.model, self.guided, self.sampler = toy_model(), guided, "euler" if guided else "heun"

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


def inputs():
    new, empty = Encoder().encode_many(["red owl", "blue owl"])
    sprite = C.tidy(torch.randn(2, 4, 32, 32, generator=torch.Generator().manual_seed(5)))
    return sprite, new, tuple(v.expand(2, *v.shape[1:]) for v in empty)


@pytest.mark.parametrize("guided", [True, False])
@pytest.mark.parametrize("level", [0.3, 0.7, 1.0])
def test_same_as_generate(guided, level):
    backend, (sprite, new, empty) = Backend(guided=guided), inputs()
    ours = S.sdedit(backend, sprite, new, empty, [3, 4], level)
    theirs = G.sample(backend, new, empty, backend.steps, 4.0, 0, backend.sampler, 2, init=sprite, strength=level, seeds=[3, 4])
    torch.testing.assert_close(ours, theirs)


def test_level_sets_how_much_changes_and_costs():
    sprite, new, empty = inputs()
    far, runs = [], []
    for level in (0.1, 0.5, 1.0):
        backend = C.Counted(Backend(guided=True))
        far.append((S.sdedit(backend, sprite, new, empty, [3, 4], level) - sprite).abs().mean().item())
        runs.append(backend.runs)
    assert far == sorted(far) and runs == [1, 5, 10]


def test_command(tmp_path, monkeypatch):
    monkeypatch.setattr(C.G, "TorchBackend", lambda *_: Backend(guided=True))
    monkeypatch.setattr(C.G, "TextEncoder", Encoder)
    monkeypatch.setattr(C.G, "solstice_hub", SimpleNamespace(checkpoint=lambda name: name, DEFAULT_CHECKPOINT="x"))
    rows = C.main(["--old", "owl", "--new", "red owl", "--hold", "recolour", "--levels", "0.5", "--seeds", "2",
                   "--device", "cpu", "--out", str(tmp_path / "a.png")])
    assert [r[0] for r in rows] == ["source", "SDEdit from 0.5", "new prompt alone", "hold the source", "FlowEdit from 0.8"]
    assert [r[2] for r in rows] == [0, 5, 10, 10, 32] and (tmp_path / "a.png").exists()
    with pytest.raises(SystemExit):
        C.main(["--old", "a", "--new", "b", "--levels", "0", "--out", str(tmp_path / "b.png")])
