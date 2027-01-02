"""Draw with a 16 px head: native 16x16 sprites straight from text, around the frozen Regular model.

    python generate.py --head --prompt "red apple with a green leaf" --output apple16.png              # the downscale head
    python generate.py --head 16px-atlas --prompt "red apple with a green leaf" --output apple16.png   # the Atlas head

Two heads can be picked by name. Both come from https://huggingface.co/ThalisAI/solstice-62m-head16 and download on first
use. They have the same layers and size and differ in what they were trained on:

    16px        32 px sprites reduced to 16 px (the downscale head, the default)
    16px-atlas  sprites drawn at 16 px from the start, from Pixel Art Atlas

A head file of your own (train_head.py --size 16) works too: give its path. Each sprite is drawn on its own, so a seed
draws the same pixels as sample16.py in the head's repository, whatever --batch and --pack are.
"""
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = "ThalisAI/solstice-62m-head16"
DEFAULT = "16px"
# name -> (file in REPO, pinned revision)
HEADS = {
    "16px": ("head16.safetensors", "c14cfc088acf090a55c8e6d2a2c740857e0dbede"),
    "16px-atlas": ("head16-atlas.safetensors", "579219a21aa7ca659baf28dc25363121b8487dc5"),
}
TEACHER = "pytorch/d62-1224/teacher.safetensors"
SIZE = 16


def head_file(name=DEFAULT):
    """The file of a head: one of HEADS, downloaded on first use, or a path of your own."""
    if str(name) not in HEADS:
        if Path(name).is_file():
            return Path(name)
        raise FileNotFoundError(f"no head {name}: pick {' or '.join(HEADS)}, or give the path of a head file")
    from huggingface_hub import hf_hub_download
    file, revision = HEADS[str(name)]
    try:
        return Path(hf_hub_download(REPO, file, revision=revision))
    except Exception as e:   # noqa: BLE001 - offline, no disk space: one message for all of them
        raise FileNotFoundError(f"{file} could not be downloaded from {REPO} "
                                f"({type(e).__name__}: {str(e).strip().splitlines()[0]})") from e


def regular(checkpoint=None):
    """The checkpoint a head draws with: the Regular model unless another one is given."""
    import solstice_hub
    return TEACHER if checkpoint is None or str(checkpoint) == solstice_hub.DEFAULT_CHECKPOINT else checkpoint


def check_options(sampler=None, scheduler="uniform", engine=None, **others):
    """Refuse what the heads were not made for, before anything loads."""
    if sampler not in (None, "heun") or scheduler != "uniform":
        raise ValueError("a head draws with the Regular model's own sampler (heun, uniform)")
    if engine not in (None, "torch"):
        raise ValueError("a head runs with --engine torch")
    used = [k for k, v in others.items() if v]
    if used:
        raise ValueError(f"--head does not work with {', '.join('--' + k.replace('_', '-') for k in used)}")


def load(checkpoint, head, device, lora=None, lora_strength=1.0):
    """The head module around its frozen model, ready to draw."""
    import generate as G
    import solstice_hub
    import solstice_metadata as SM
    import train_head as H
    path = head_file(head)
    meta = SM.read_header(path)[0].get("__metadata__") or {}
    state, size, width, blocks = H.read_head(path)
    if size != SIZE:
        raise ValueError(f"{path.name} draws {size}x{size} sprites: --head takes 16 px heads")
    checkpoint = solstice_hub.checkpoint(regular(checkpoint))
    if Path(checkpoint).suffix != ".safetensors":
        raise ValueError("a head needs the Regular .safetensors model, not an ONNX file")
    base = SM.read_header(checkpoint)[0].get("__metadata__") or {}
    if base.get("guidance_distilled") == "true":
        raise ValueError(f"a head needs the Regular model ({TEACHER}), not a Turbo or Guidance model")
    release = str(meta.get("modelspec.architecture", "")).split("/")[0].removeprefix("solstice-")
    if release and base.get("checkpoint") and release != base["checkpoint"]:
        raise ValueError(f"{path.name} was trained on {release}; this model is {base['checkpoint']}")
    backend = G.TorchBackend(checkpoint, device, lora, lora_strength)
    model = H.HEADS[SIZE](H.check_trunk(backend.model), width, blocks)
    H.load_head(model, state, path)
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def draw(model, condition, uncondition, seed, guidance=4.0, steps=None):
    """One sprite, RGBA uint8 [16, 16, 4], near-duplicate colours merged."""
    import train_head as H
    device = next(model.parameters()).device
    text = SimpleNamespace(get=lambda ids: condition if ids.any() else uncondition)
    x = H.sample(model, text, torch.ones(1, dtype=torch.long), [seed], device, guidance, steps=steps)
    return H.merge_colours(H.to_rgba(x)[0])


def iter_generate(prompts, checkpoint=None, head=DEFAULT, seed=0, per_prompt=1, steps=None, guidance=4.0, device="auto",
                  text_encoder=None, text_encoder_dtype=None, lora=None, lora_strength=1.0, settings=None):
    """Yields (index, prompt, seed, 16x16 PIL image) in prompt order, seeds seed..seed+per_prompt-1 for each prompt."""
    from PIL import Image
    import generate as G
    if per_prompt < 1 or (steps is not None and steps < 1):
        raise ValueError("sprites per prompt and steps must be positive")
    device = G.resolve_device(device)
    model = load(checkpoint, head, device, lora, lora_strength)
    steps = steps or G.teacher_sampling(G.CONFIG)[0]
    if settings is not None:
        settings.update(steps=steps, sampler="heun", scheduler="uniform")
    encoder = G.TextEncoder(text_encoder or G.DEFAULT_TEXT_ENCODER, device, text_encoder_dtype)
    for i, prompt in enumerate(prompts):
        condition, uncondition = encoder.encode(prompt)
        for s in range(seed, seed + per_prompt):
            yield i, prompt, s, Image.fromarray(draw(model, condition, uncondition, s, guidance, steps), "RGBA")
