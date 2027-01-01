"""research/reference-attention on the CPU with a toy model: weight 0 and a closed window are the ordinary sampler, the
reference isn't changed by the sprites that look at it, and the command draws a sheet. No downloads, no GPU.

    python -m pytest research/reference-attention/test_reference_attention.py -q
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "research/reference-attention")]
import generate as G  # noqa: E402
import reference as R  # noqa: E402
from test_train_lora_slider import TOY, toy_model  # noqa: E402

spec = importlib.util.spec_from_file_location("reference_draw", ROOT / "research/reference-attention/draw.py")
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


def box(colour, at=8):
    x = torch.zeros(1, 4, 32, 32)
    x[:, 3] = -1
    x[:, 3, at:24, 8:24] = 1
    x[:, :3, at:24, 8:24] = torch.tensor(colour).view(3, 1, 1)
    return x


@pytest.fixture
def scene():
    backend, c, empty = Backend(), *Encoder().encode_many(["a", "b", "reference"])
    new, old = tuple(v[:2] for v in c), tuple(v[2:] for v in c)
    return backend, new, old, empty, box((0.5, 0.1, -0.5))


def sample(model, condition, empty):
    return G.sample(model, condition, empty, 4, 4.0, 0, "heun", len(condition[0]))


def test_off_is_the_ordinary_sampler(scene):
    backend, new, old, empty, source = scene
    want = sample(backend, new, empty)
    for off in ({"weight": 0}, {"until": 0}):
        assert torch.equal(sample(R.Reference(backend, source, old, **off), new, empty), want)
    none = sample(R.Reference(backend, source, old, blocks=(), until=1), new, empty)   # beside it, but out of sight
    assert torch.allclose(none, want, atol=1e-3)
    assert not torch.allclose(sample(R.Reference(backend, source, old, until=1), new, empty), want, atol=1e-3)


def test_patch_is_removed_and_the_reference_sees_only_itself(scene):
    backend, *_ = scene
    layer = backend.model.outer_encoder[0].self_attn
    x = torch.randn(3, 256, layer.qkv.in_features)
    plain = layer(x, backend.model.rope_16)
    with R.looking(backend.model, ("enc",), 2, [0, 0], 1.0):
        seen = layer(x, backend.model.rope_16)
    assert torch.allclose(seen[2:], plain[2:], atol=1e-5) and not torch.allclose(seen[:2], plain[:2], atol=1e-3)
    assert torch.equal(layer(x, backend.model.rope_16), plain)
    with R.looking(backend.model, ("enc",), 2, [0, 0], 1e-9):   # a weight of almost nothing
        assert torch.allclose(layer(x, backend.model.rope_16), plain, atol=1e-4)


def test_a_sprite_that_sees_itself_twice_is_unchanged(scene):
    backend, *_ = scene
    layer = backend.model.bottleneck[0].self_attn
    x = torch.randn(1, 64, layer.qkv.in_features).expand(2, -1, -1)
    with R.looking(backend.model, ("core",), 1, [0], 1.0):
        out = layer(x, backend.model.rope_8)
    assert torch.allclose(out[0], out[1], atol=1e-5)


def test_which(scene):
    """Each sprite looks at its own reference, whatever else is in the batch."""
    backend, new, old, empty, source = scene
    other = box((-0.9, 0.9, 0.2), 2)
    both = R.Reference(backend, torch.cat([source, other]), tuple(o.expand(2, *o.shape[1:]) for o in old), [1, 0], until=1)
    alone = R.Reference(backend, other, old, until=1)
    x = torch.randn(2, 4, 32, 32)
    a = both.call(x, 0.5, new, 4.0)
    b = alone.call(x[:1], 0.5, tuple(n[:1] for n in new), 4.0)
    assert torch.allclose(a[:1], b, atol=1e-4)


def test_scores():
    a, b = box((0.5, 0.1, -0.5)), box((-0.5, 0.1, -0.5), 16)
    assert R.same_colours(a, a).item() == 1 and R.same_colours(a, b).item() == 0
    assert R.same_outline(a, b).item() == pytest.approx(0.5)


def test_command(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(D.G, "solstice_hub", SimpleNamespace(checkpoint=str, DEFAULT_CHECKPOINT="toy"))
    out = tmp_path / "sheet.png"
    common = ["--seeds", "2", "--out", str(out), "--device", "cpu"]
    blocks = D.main(["views", "knight", "--methods", "none", "img2img", "0.6", *common])
    assert out.is_file() and [len(x) for _, x in blocks[0][1]] == [10, 10, 10]   # two seeds, a front and four views
    none, late = blocks[0][1][0][1], blocks[0][1][2][1]
    assert torch.equal(none[::5], late[::5]) and not torch.allclose(none, late, atol=1e-3)     # same fronts, other views
    (tmp_path / "poses.txt").write_text("# one\nknight | knight, sitting\n")
    blocks = D.main(["poses", "--poses", str(tmp_path / "poses.txt"), "--methods", "all", *common])
    assert [len(x) for _, x in blocks[0][1]] == [1] + [2] * 6
    G.to_images(box((0.5, 0.2, 0.1)))[0].save(tmp_path / "source.png")
    D.main(["poses", "--source", str(tmp_path / "source.png"), "--old", "box", "--new", "red box", *common])
    with pytest.raises(SystemExit):
        D.main(["views", "knight", "--methods", "core", *common])
