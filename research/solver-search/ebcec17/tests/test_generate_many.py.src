"""generate.py many-prompt batching (--prompts-file, generate_many) and the --compile option, on the CPU with
stand-in backends: a packed pass draws each sprite as its own batch-1 run would, prompts come back in order with
their seeds, the last pass is padded only for static shapes, and the option conflicts are plain errors.

    python -m pytest tests/test_generate_many.py -q
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate as G  # noqa: E402


class RowBackend:
    """A guided student whose x0 depends on each row's own prompt (tokens of that row only)."""

    def __init__(self, static=False):
        self.device = torch.device("cpu")
        self.guided = True
        self.self_cond = False
        self.steps, self.sampler = 5, "euler"
        self.engine = None   # static shapes come from compile / cuda_graph in these tests
        self.batches = []

    def call(self, x, t, condition, guidance, sc=None):
        self.batches.append(x.shape[0])
        tokens, _, _ = condition
        shift = tokens.mean(dim=(1, 2)).view(-1, 1, 1, 1)
        x0 = torch.tanh(0.6 * x + shift)
        return (x - x0) / max(t, 0.05)


class FakeEncoder:
    """Prompt -> a row of tokens filled with a value from the prompt's length (distinct per test prompt)."""

    def __init__(self, *args, **kwargs):
        pass

    @staticmethod
    def _row(prompt):
        v = (len(prompt) % 17) / 17.0
        return torch.full((1, 4, 8), v), torch.ones(1, 4, dtype=torch.bool), torch.full((1, 8), v)

    def encode(self, prompt):
        return self._row(prompt), self._row("")

    def encode_many(self, prompts):
        rows = [self._row(p) for p in prompts]
        return tuple(torch.cat([r[k] for r in rows]) for k in range(3)), self._row("")


PROMPTS = ["red potion", "orange cat wearing black sunglasses", "green dragon", "a knight", "blue slime"]


def single(prompt, seed):
    c, u = FakeEncoder().encode(prompt)
    return G.sample(RowBackend(), c, u, 5, 4.0, seed)


def test_packed_rows_match_single_runs():
    enc = FakeEncoder()
    cond, uncond = enc.encode_many(PROMPTS)
    seeds = [3, 9, 3, 100, 7]
    packed = G.sample(RowBackend(), cond, uncond, 5, 4.0, 0, batch=len(PROMPTS), seeds=seeds)
    for i, (p, s) in enumerate(zip(PROMPTS, seeds)):
        assert torch.allclose(packed[i:i + 1], single(p, s), atol=1e-6)


def test_one_row_condition_still_shared_and_seed_plus_i():
    c, u = FakeEncoder().encode("a knight")
    a = G.sample(RowBackend(), c, u, 5, 4.0, 4, batch=3)
    b = G.sample(RowBackend(), c, u, 5, 4.0, 0, batch=3, seeds=[4, 5, 6])
    assert torch.equal(a, b)


def test_bad_rows_are_errors():
    cond, uncond = FakeEncoder().encode_many(PROMPTS[:2])
    with pytest.raises(ValueError):
        G.sample(RowBackend(), cond, uncond, 5, 4.0, 0, batch=3)
    with pytest.raises(ValueError):
        G.sample(RowBackend(), cond, uncond, 5, 4.0, 0, batch=2, seeds=[1])


@pytest.fixture
def fakes(monkeypatch):
    made = []

    def backend(*args, **kwargs):
        b = RowBackend(static=bool(kwargs.get("static")))
        made.append(b)
        return b

    monkeypatch.setattr(G, "make_backend", lambda checkpoint, device, lora, lora_strength, cuda_graph, engine, compile:
                        backend(static=bool(cuda_graph or compile)))
    monkeypatch.setattr(G, "TextEncoder", FakeEncoder)
    return made


@pytest.mark.parametrize("pack", [1, 2, 4, 32])
def test_generate_many_order_seeds_and_pixels(fakes, pack):
    out = G.generate_many(PROMPTS, "x.safetensors", seed=10, per_prompt=2, pack=pack, device="cpu")
    assert [(i, p, s) for i, p, s, _ in out] == [(i, p, 10 + k) for i, p in enumerate(PROMPTS) for k in range(2)]
    for i, p, s, image in out:
        assert image.tobytes() == G.to_image(single(p, s)).tobytes()
    batches = fakes[0].batches[::5]   # 5 steps per pass
    assert batches == [min(pack, 10 - k) for k in range(0, 10, pack)]


def test_static_shapes_pad_the_last_pass(fakes):
    out = G.generate_many(PROMPTS, "x.safetensors", pack=4, device="cpu", compile="default")
    assert len(out) == len(PROMPTS)
    assert set(fakes[0].batches) == {4}
    for i, p, s, image in out:
        assert image.tobytes() == G.to_image(single(p, s)).tobytes()


def test_cli_writes_files_and_index(fakes, tmp_path, monkeypatch, capsys):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("# a comment\nred potion\n\n  green dragon  \n")
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["generate.py", "x.safetensors", "--prompts-file", str(prompts),
                                      "--output", str(out), "--seed", "5", "--batch", "2", "--device", "cpu"])
    G.main()
    rows = [json.loads(line) for line in (out / "prompts.jsonl").read_text().splitlines()]
    assert [(r["prompt"], r["seed"]) for r in rows] == [("red potion", 5), ("red potion", 6),
                                                         ("green dragon", 5), ("green dragon", 6)]
    assert [r["file"] for r in rows][0] == "1-red-potion-5.png"
    assert all((out / r["file"]).exists() for r in rows)
    assert "Saved 4 sprites for 2 prompts" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [["--prompt", "a cat"], ["--init-image", "x.png"]])
def test_cli_conflicts(tmp_path, monkeypatch, extra):
    prompts = tmp_path / "p.txt"
    prompts.write_text("a cat\n")
    monkeypatch.setattr(sys, "argv", ["generate.py", "x.safetensors", "--prompts-file", str(prompts),
                                      "--output", str(tmp_path / "o")] + extra)
    with pytest.raises(SystemExit):
        G.main()


def test_compile_option_errors(tmp_path):
    with pytest.raises(ValueError, match="ONNX"):
        G.make_backend(tmp_path / "m.onnx", torch.device("cpu"), compile="default")


def test_read_prompts_and_slug(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text("a cat\n# skip\n\n   b dog  \n")
    assert G.read_prompts(f) == ["a cat", "b dog"]
    assert G._slug("Orange cat, wearing BLACK sunglasses!") == "orange-cat-wearing-black-sunglasses"
    assert G._slug("!!!") == "sprite"
    assert G._slug("red health potion in a round glass bottle") == "red-health-potion-in-a-round-glass"
