"""The diffusers pipeline (solstice_pipeline.py, transformer/, scheduler/, model_index.json) against generate.py.

    pip install diffusers accelerate
    python -m pytest tests/test_diffusers_pipeline.py -q

The copied code and configs are always checked. The sprite tests run on the CPU with the real Turbo 20-step weights
and a stand-in for the text encoder; they are skipped when the weights or diffusers are missing.
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import generate as G  # noqa: E402

WEIGHTS = ROOT / "pytorch/d62-1224/student-20-step.safetensors"
COPIED = ("_OPEN", "_split_groups", "_weighted_pieces", "parse_weights", "prompt_token_weights",
          "apply_token_weights")


def top_level(path):
    source = path.read_text(encoding="utf-8")
    out = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = ast.get_source_segment(source, node)
        elif isinstance(node, ast.Assign):
            target = node.targets[0]
            name = target.elts[0].id if isinstance(target, ast.Tuple) else target.id
            out[name] = ast.get_source_segment(source, node)
    return out


def test_copies_match():
    assert (ROOT / "transformer/solstice_model.py").read_bytes() == (ROOT / "model.py").read_bytes()
    ours, reference = top_level(ROOT / "solstice_pipeline.py"), top_level(ROOT / "generate.py")
    for name in COPIED:
        assert ours[name] == reference[name], name
    encoders = ast.literal_eval(ours["TEXT_ENCODERS"].split("=", 1)[1].strip())
    assert encoders == {k: G.TEXT_ENCODERS[k] for k in encoders}


def test_config_matches_release():
    config = json.loads((ROOT / "transformer/config.json").read_text())
    release = json.loads((ROOT / f"configs/{config['release']}.json").read_text())
    assert config["constructor"] == dict(release["constructor"], guidance=True)
    assert ROOT / config["weights"] == WEIGHTS
    assert f"-{config['sampling_steps']}-step" in config["weights"]


def fake_condition(prompts):
    """Prompt -> random conditioning of the right shapes, the same for the same prompt; "" is all zeros."""
    rows = []
    for p in prompts:
        g = torch.Generator().manual_seed(sum(map(ord, p)))
        mask = torch.arange(64)[None] < min(len(p), 64)
        tokens = torch.randn(1, 64, 2304, generator=g) * mask[..., None]
        rows.append((tokens, mask, tokens.sum(1) / mask.sum().clamp(min=1)))
    return tuple(torch.cat(c) for c in zip(*rows))


@pytest.fixture(scope="module")
def pipe():
    diffusers = pytest.importorskip("diffusers")
    if not WEIGHTS.is_file() or WEIGHTS.stat().st_size < 1_000_000:   # missing, or a Git LFS pointer
        pytest.skip("needs the Turbo 20-step weights")
    pipe = diffusers.DiffusionPipeline.from_pretrained(str(ROOT), trust_remote_code=True)
    pipe.set_progress_bar_config(disable=True)
    pipe.encode_prompt = lambda prompts, device=None: (fake_condition(prompts), fake_condition([""]))
    return pipe


def reference(prompt, seed, checkpoint=WEIGHTS, steps=None, **kwargs):
    backend = G.TorchBackend(checkpoint, torch.device("cpu"), **kwargs)
    x = G.sample(backend, fake_condition([prompt]), fake_condition([""]), steps or backend.steps, 4.0, seed,
                 backend.sampler)
    return np.asarray(G.to_image(x))


def test_same_sprites_as_generate(pipe):
    images = pipe(["red potion", "blue slime"], num_images_per_prompt=1,
                  generator=[torch.Generator().manual_seed(s) for s in (3, 4)]).images
    for image, prompt, seed in zip(images, ("red potion", "blue slime"), (3, 4)):
        assert image.size == (32, 32) and image.mode == "RGBA"
        # batched rounding may move a value by one step
        assert np.abs(np.asarray(image).astype(int) - reference(prompt, seed).astype(int)).max() <= 1


def test_lora_merge_and_unload(pipe, tmp_path):
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(0)
    name = "bottleneck.0.self_attn.qkv"
    rows, cols = dict(pipe.transformer.named_modules())[name].weight.shape
    save_file({f"{name}.A": torch.randn(4, cols, generator=g) * 0.1, f"{name}.B": torch.randn(rows, 4, generator=g) * 0.1},
              str(tmp_path / "test.safetensors"), metadata={"rank": "4", "alpha": "2", "base": "d62-1224 teacher"})

    def draw():
        return np.asarray(pipe("red potion", generator=torch.Generator().manual_seed(3)).images[0])

    before = draw()
    pipe.load_lora_weights(str(tmp_path), strength=0.5)
    merged = draw()
    pipe.unload_lora_weights()
    expected = reference("red potion", 3, lora=tmp_path / "test.safetensors", lora_strength=0.5)
    assert (merged == expected).all() and (merged != before).any()
    assert (draw() == before).all()


def test_regular_model(pipe):
    teacher = ROOT / "pytorch/d62-1224/teacher.safetensors"
    if not teacher.is_file() or teacher.stat().st_size < 1_000_000:
        pytest.skip("needs the Regular model's weights")
    turbo = pipe.transformer
    try:
        pipe.load_checkpoint("teacher")
        assert (pipe.transformer.config.sampling_steps, pipe.transformer.config.sampler) == (30, "heun")
        image = pipe("red potion", num_inference_steps=6, generator=torch.Generator().manual_seed(3)).images[0]
        assert (np.asarray(image) == reference("red potion", 3, teacher, steps=6)).all()
    finally:
        pipe.register_modules(transformer=turbo)


def test_refuses_other_sizes(pipe):
    with pytest.raises(ValueError, match="32x32"):
        pipe("red potion", height=64, width=64)
