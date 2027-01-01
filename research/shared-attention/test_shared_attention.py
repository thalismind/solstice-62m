"""research/shared-attention on the CPU with a toy model: the first sprite of a set is the one the model draws alone, sets
don't see each other, and the command draws a sheet. No downloads, no GPU.

    python -m pytest research/shared-attention/test_shared_attention.py -q
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "research/shared-attention")]
import generate as G  # noqa: E402
import sharing as S  # noqa: E402
from test_train_lora_slider import TOY, toy_model  # noqa: E402

spec = importlib.util.spec_from_file_location("sharing_draw", ROOT / "research/shared-attention/draw.py")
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


@pytest.fixture
def batch():
    c, _ = Encoder().encode_many(["a", "b", "c", "a", "b", "c"])
    return Backend(), torch.randn(6, 4, 32, 32), c


def test_first_sprite_is_drawn_as_alone(batch):
    backend, x, c = batch
    plain = backend.call(x, 0.5, c, 4.0)
    for options in ({}, {"blocks": ("core",), "match": True}, {"blocks": ("core",), "positions": False}):
        out = S.Shared(backend, 3, **options).call(x, 0.5, c, 4.0)
        assert torch.allclose(out[[0, 3]], plain[[0, 3]], atol=1e-4)
        assert not torch.allclose(out[1], plain[1], atol=1e-4)
    assert torch.equal(backend.call(x, 0.5, c, 4.0), plain)   # the patch is gone


@pytest.mark.parametrize("mutual", [False, True])
def test_sets_are_separate_and_weight_fades_out(batch, mutual):
    backend, x, c = batch
    both = S.Shared(backend, 3, mutual=mutual).call(x, 0.5, c, 4.0)
    one = S.Shared(backend, 3, mutual=mutual).call(x[:3], 0.5, tuple(v[:3] for v in c), 4.0)
    assert torch.allclose(both[:3], one, atol=1e-4)
    off = S.Shared(backend, 3, mutual=mutual, weight=1e-9).call(x, 0.5, c, 4.0)
    assert torch.allclose(off, backend.call(x, 0.5, c, 4.0), atol=1e-3)


def test_mutual_of_two_is_symmetric(batch):
    backend, x, c = batch
    there = S.Shared(backend, 2, mutual=True).call(x[:2], 0.5, tuple(v[:2] for v in c), 4.0)
    back = S.Shared(backend, 2, mutual=True).call(x[:2].flip(0), 0.5, tuple(v[:2].flip(0) for v in c), 4.0)
    assert torch.allclose(there, back.flip(0), atol=1e-4)


def test_agreement():
    x = -torch.ones(4, 4, 32, 32)
    x[:, 3, 8:24, 8:24] = 1
    x[3, 3, 16:24] = -1   # the second set: one half the height of the other
    assert S.agreement(x, 2).tolist() == pytest.approx([1, 0.5])


def test_wrong_use(batch):
    backend, x, c = batch
    with pytest.raises(ValueError):
        S.Shared(backend, 4).call(x, 0.5, c, 4.0)
    with pytest.raises(ValueError):
        S.Shared(backend, 3, mutual=True, match=True)


def test_command(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(D.G, "solstice_hub", SimpleNamespace(checkpoint=str, DEFAULT_CHECKPOINT="toy"))
    out, sets = tmp_path / "sheet.png", tmp_path / "sets.txt"
    sets.write_text("# two sets\n[swords]\niron sword\ngold sword\n[hats]\nred hat\nblue hat\ngreen hat\n")
    blocks = D.main(["--sets", str(sets), "--methods", "all", "--seeds", "2", "--out", str(out), "--device", "cpu"])
    assert out.is_file() and [(name, size, len(rows)) for name, size, rows in blocks] == [("swords", 2, 8), ("hats", 3, 8)]
    with pytest.raises(SystemExit):
        D.main(["one prompt", "--out", str(out)])
