"""research/rf-edit on the CPU with a toy model: the two pulls do what the equations say, shared attention values come
from the right place, and the command draws a sheet. No downloads, no GPU.

    python -m pytest research/rf-edit/test_rf_edit.py -q
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(HERE)]
import compare as E  # noqa: E402
import generate as G  # noqa: E402
import rf_edit as R  # noqa: E402
from test_train_lora_slider import TOY, toy_model  # noqa: E402


class Backend:
    guided, self_cond, steps, sampler, device = False, True, 4, "heun", torch.device("cpu")

    def __init__(self, *_):
        self.model, self.seen = toy_model(), []

    def call(self, x, t, condition, guidance, sc=None):
        self.seen.append(t)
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
def setup():
    (tokens, mask, pool), empty = Encoder().encode_many(["old", "new"])
    old, new = ((tokens[i:i + 1], mask[i:i + 1], pool[i:i + 1]) for i in (0, 1))
    g = torch.Generator().manual_seed(1)
    sprite, noise = torch.rand(1, 4, 32, 32, generator=g) * 2 - 1, torch.randn(1, 4, 32, 32, generator=g)
    return Backend(), sprite, new, old, empty, noise


def test_full_pull_gives_the_sprite_back(setup):
    backend, sprite, *rest = setup
    assert torch.allclose(R.edit(backend, sprite, *rest, eta=1, eta_steps=4), sprite, atol=1e-4)


def test_full_pull_to_the_noise_is_an_ordinary_draw(setup):
    """gamma 1 goes straight to the noise. Without the other pull, drawing from there is the ordinary sampler."""
    backend, sprite, new, old, empty, noise = setup
    noise = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(7))
    out = R.edit(backend, sprite, new, old, empty, noise, gamma=1, eta_steps=0)
    assert torch.allclose(out, G.sample(backend, new, empty, 4, 4.0, 7, "heun"), atol=1e-2)


def test_first_step_follows_the_equations(setup):
    backend, sprite, new, old, empty, noise = setup
    backend.sampler = "euler"
    x = sprite + 0.5 * (0.5 * backend.call(sprite, 0.0, old, 4.0) + 0.5 * (noise - sprite))
    estimate = sprite.clamp(-1, 1)
    u = backend.call(x, 0.5, old, 4.0, estimate)
    x = x + 0.5 * (0.5 * u + 0.5 * (noise - x) / 0.5)
    v = backend.call(x, 1.0, new, 4.0)
    v = 0.1 * v + 0.9 * (x - sprite)
    y, estimate = x - 0.5 * v, (x - v).clamp(-1, 1)
    c, n = (backend.call(y, 0.5, p, 4.0, estimate) for p in (new, empty))
    want = y - 0.5 * (n + 4.0 * (c - n))
    assert torch.allclose(R.edit(backend, sprite, new, old, empty, noise, steps=2, eta_steps=1), want, atol=1e-4)


@pytest.mark.parametrize("stack", ["core", "decoder"])
def test_shared_values(setup, stack):
    backend, sprite, new, old, empty, noise = setup
    values, call = R.Values(backend.model, stack), (sprite, 0.5)
    with values.during("record", 0.5):
        plain = backend.call(*call, old, 4.0)
    passes = backend.model.core_loops if stack == "core" else backend.model.dec_loops
    assert len(values.kept) == len(values.layers) * passes
    with values.during("use", 0.5):
        assert torch.allclose(backend.call(*call, old, 4.0), plain, atol=1e-5)   # its own values: no change
        changed = values.kept
    values.kept = {k: v + 1 for k, v in changed.items()}
    with values.during("use", 0.5):
        other = backend.call(*call, old, 4.0)
    assert not torch.allclose(other, plain, atol=1e-5)
    assert torch.equal(backend.call(*call, old, 4.0), plain)   # the model is as it was


def test_sharing_changes_the_edit_and_costs_one_run(setup):
    backend, sprite, *rest = setup
    counts, out = [], []
    for share in (0, 2):
        report = {}
        out.append(R.edit(backend, sprite, *rest, eta_steps=0, share_steps=share, report=report))
        counts.append(report["model runs"])
    assert counts[1] == counts[0] + 1 and not torch.allclose(*out, atol=1e-4)
    assert not any(m._forward_hooks for m in backend.model.modules())


def test_the_lists_are_complete():
    listed = json.loads((HERE / "tests.json").read_text())
    for name in listed["sources"]:
        assert E.read(HERE / f"sources/{name}.png").shape == (1, 4, 32, 32)
    for test in ("edits", "hard", "gradients"):
        assert all(source in listed["sources"] for _, source, *_ in listed[test])


@pytest.mark.parametrize("more", [["--old", "a knight", "--new", "a red knight"], ["--test", "hard"],
                                  ["--old", "a", "--new", "b", "--source", str(HERE / "sources/knight.png"),
                                   "--eta-steps", "1", "--share-steps", "2"]])
def test_command(tmp_path, monkeypatch, more):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(E.G, "solstice_hub", SimpleNamespace(checkpoint=str, DEFAULT_CHECKPOINT="toy"))
    out = tmp_path / "sheet.png"
    results = E.main([*more, "--seeds", "2", "--out", str(out), "--device", "cpu"])
    assert out.is_file() and all(len(x) == (10 if "--test" in more else 2) for x in results.values())
