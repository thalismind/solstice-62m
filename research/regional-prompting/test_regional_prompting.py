"""research/regional-prompting on the CPU with a toy model: one prompt everywhere is the ordinary sampler, each part follows its
own prompt, cells without seams are ordinary sprites, and the command draws a sheet. No downloads, no GPU.

    python -m pytest research/regional-prompting/test_regional_prompting.py -q
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "research/regional-prompting")]
import generate as G  # noqa: E402
import regions as R  # noqa: E402
from test_train_lora_slider import TOY, toy_model  # noqa: E402

spec = importlib.util.spec_from_file_location("regions_draw", ROOT / "research/regional-prompting/draw.py")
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
def scene():
    prompts, empty = D.encode(Encoder(), ["a", "b", "c", "d"])
    return Backend(), prompts, empty


def test_one_prompt_everywhere_is_the_ordinary_sampler(scene):
    backend, (a, *_), empty = scene
    want = G.sample(backend, a, empty, 4, 4.0, 0, "heun", 2)
    start = R.noise([0, 1], 32, 32, backend.device)
    everywhere = torch.ones(1, 1, 32, 32)
    halves = [(a, R.part("left")), (a, R.part("right"))]
    for parts in (R.Parts(backend, [(a, everywhere)]), R.Parts(backend, halves), R.Parts(backend, halves, a)):
        assert torch.allclose(parts.sample(start, empty), want, atol=1e-3)


def test_each_part_follows_its_prompt(scene):
    backend, (a, b, *_), empty = scene
    x = torch.randn(1, 4, 32, 32)
    v = R.Parts(backend, [(a, R.part("top")), (b, R.part("bottom"))]).call(x, 0.9, None, 4.0)
    assert torch.allclose(v[:, :, :10], backend.call(x, 0.9, a, 4.0)[:, :, :10], atol=1e-4)
    assert torch.allclose(v[:, :, 14:], backend.call(x, 0.9, b, 4.0)[:, :, 14:], atol=1e-4)


def test_masks_fill_the_sprite():
    for one, two in (("top", "bottom"), ("left", "right")):
        assert torch.allclose(R.part(one) + R.part(two), torch.ones(1, 1, 32, 32))
    assert R.part("top")[0, 0, :10].min() == 1 and R.part("left")[0, 0, :, 20:].max() == 0


def test_cells_without_seams_are_ordinary_sprites(scene):
    backend, prompts, empty = scene
    grid = R.Grid(backend, prompts, 2, seam=0)
    start = R.noise([5], grid.height, grid.width, backend.device)
    canvas = grid.sample(start, empty)
    cell = R.Parts(backend, [(prompts[1], torch.ones(1, 1, 32, 32))]).sample(start[:, :, :32, 32:], empty)
    assert canvas.shape == (1, 4, 64, 64) and torch.allclose(canvas[:, :, :32, 32:], cell, atol=1e-3)


def test_windows_and_their_prompts(scene):
    backend, prompts, _ = scene
    grid = R.Grid(backend, prompts, 2)
    assert grid.corners == [(y, x) for y in (0, 16, 32) for x in (0, 16, 32)]
    assert torch.equal(grid.prompts[0][0], prompts[0][0])
    assert torch.allclose(grid.prompts[1][0], (prompts[0][0] + prompts[1][0]) / 2)       # across two cells
    assert torch.allclose(grid.prompts[4][2], sum(p[2] for p in prompts) / 4)            # the middle: all four
    with pytest.raises(ValueError):
        R.Grid(backend, prompts[:3], 2)


def test_seams_keep_a_flat_answer(scene):
    """Windows that all say the same are fused to exactly that."""
    backend, prompts, _ = scene
    grid = R.Grid(backend, prompts, 4)
    grid.base = SimpleNamespace(call=lambda x, *_: torch.full_like(x, 0.25))
    assert torch.allclose(grid.call(torch.zeros(2, 4, 32, 128), 0.5, None, 4.0), torch.tensor(0.25))


def test_command(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "TorchBackend", Backend)
    monkeypatch.setattr(G, "TextEncoder", Encoder)
    monkeypatch.setattr(D.G, "solstice_hub", SimpleNamespace(checkpoint=str, DEFAULT_CHECKPOINT="toy"))
    out = tmp_path / "sheet.png"
    common = ["--seeds", "2", "--out", str(out), "--device", "cpu"]
    blocks = D.main(["parts", "slime", "--left", "red slime", "--right", "blue slime", *common])
    assert out.is_file() and len(blocks[0][1]) == 3
    blocks = D.main(["grid", "spring", "summer", "--columns", "2", *common])
    assert [tuple(x.shape) for x in blocks[0][1].values()] == [(2, 4, 32, 64)] * 2
    for task, folder in (("parts", "parts.txt"), ("grid", "grids.txt")):
        tests = D.read(ROOT / "research/regional-prompting" / folder, task)
        assert tests and all(len(t[1]) >= 2 for t in tests)
    with pytest.raises(SystemExit):
        D.main(["parts", "slime", "--left", "red slime", "--top", "hat", *common])
