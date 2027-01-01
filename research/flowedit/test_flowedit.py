"""research/flowedit on the CPU with a toy model: nothing changes when the prompts agree, an edit lands where a model that
knows its sprites says it should, and the command draws a sheet. No downloads, no GPU.

    python -m pytest research/flowedit/test_flowedit.py -q
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import generate as G  # noqa: E402
from test_train_lora_slider import TOY, toy_model  # noqa: E402

sys.path.insert(0, str(ROOT / "research/flowedit"))
import flowedit as F  # noqa: E402

spec = importlib.util.spec_from_file_location("flowedit_edit", ROOT / "research/flowedit/edit.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


class Backend:
    self_cond, steps, device = True, 4, torch.device("cpu")

    def __init__(self, *_, guided=False):
        self.model, self.guided, self.sampler = toy_model(), guided, "euler" if guided else "heun"

    def call(self, x, t, condition, guidance, sc=None):
        tokens, mask, pool = condition
        return self.model(x, torch.full((len(x),), t), pool, tokens, mask, sc=sc)


class Knows(Backend):
    """The perfect model of two sprites: the prompt says which one the noisy picture comes from."""

    def __init__(self, sprites):
        super().__init__(guided=True)
        self.sprites = sprites

    def call(self, x, t, condition, guidance, sc=None):
        return (x - self.sprites[int(condition[0][0, 0, 0])]) / max(t, 1e-6)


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


def box(colour, at=(8, 24)):
    x = torch.zeros(1, 4, 32, 32)
    x[:, 3] = -1
    x[:, 3, at[0]:at[1], 8:24] = 1
    x[:, :3, at[0]:at[1], 8:24] = torch.tensor(colour).view(3, 1, 1)
    return x


def test_levels():
    assert F.levels(5) == pytest.approx([1, 0.8, 0.6, 0.4, 0.2, 0])
    assert F.levels(5, 0.8) == pytest.approx([0.8, 0.6, 0.4, 0.2, 0])
    assert F.levels(5, 0.7) == pytest.approx([0.7, 0.6, 0.4, 0.2, 0])


@pytest.mark.parametrize("guided", [False, True])
def test_same_prompt_changes_nothing(guided):
    backend, source = Backend(guided=guided), box((0.5, 0.1, -0.5))
    c, empty = Encoder().encode_many(["a"])
    assert torch.allclose(F.flowedit(backend, source, c, c, empty, [0]), source, atol=1e-4)


def test_edit_becomes_the_new_sprite():
    """With a model that knows both sprites, the edit ends exactly on the new one, and only the difference moves."""
    a, b = box((0.5, 0.1, -0.5)), box((0.5, 0.1, -0.5), (4, 24))
    old, new = ((torch.full((1, 1, 1), float(i)),) for i in (0, 1))
    backend = Knows([a, b])
    assert torch.allclose(F.flowedit(backend, a, old, new, old, [3], n_max=1.0), b, atol=1e-4)
    part = F.flowedit(backend, a, old, new, old, [3], n_max=0.8)
    assert torch.allclose(part[..., 8:, :], a[..., 8:, :], atol=1e-5)
    assert torch.allclose(F.rf_inversion(backend, a, old, new, old, [3], eta=0), b, atol=1e-4)


def test_rf_inversion_pulled_all_the_way_returns_the_sprite():
    backend, source = Backend(), box((0.5, 0.1, -0.5))
    c, empty = Encoder().encode_many(["a", "b"])
    old, new = (tuple(v[i:i + 1] for v in c) for i in (0, 1))
    assert torch.allclose(F.rf_inversion(backend, source, old, new, empty, [0], eta=1.0, eta_steps=4), source, atol=1e-4)


def test_changed():
    a = box((0.5, 0.1, -0.5))
    assert F.changed(a, a).item() == 0
    assert F.changed(a, box((0.5, 0.1, -0.5), (4, 24))).item() == pytest.approx(4 * 16 / 1024)
    assert F.changed(a, box((-0.5, 0.1, -0.5))).item() == pytest.approx(16 * 16 / 1024)


def test_command(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(E.G, "solstice_hub", SimpleNamespace(checkpoint=str, DEFAULT_CHECKPOINT="toy"))
    out = tmp_path / "sheet.png"
    common = ["--seeds", "2", "--out", str(out), "--device", "cpu"]
    blocks = E.main(["--old", "knight with a sword", "--new", "knight with an axe", *common])
    assert out.is_file() and len(blocks[0][1]) == 5
    G.to_images(box((0.5, 0.2, 0.1)))[0].save(tmp_path / "source.png")
    blocks = E.main(["--source", str(tmp_path / "source.png"), "--old", "box", "--new", "red box", *common])
    assert len(blocks[0][1]) == 4   # without its noise there is no new draw to compare with
    (tmp_path / "edits.txt").write_text("# two edits\na | b\nc | d\n")
    assert len(E.main(["--edits", str(tmp_path / "edits.txt"), *common])) == 2
    with pytest.raises(SystemExit):
        E.main(["--old", "only the old prompt", *common])
