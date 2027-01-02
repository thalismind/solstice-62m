"""Draw 64x64 sprites with the experimental 64 px fine-tune of the Regular model.

    python generate.py --size64 --prompt "red apple with a green leaf" --output apple64.png         # straight at 64x64
    python generate.py --size64 hires --prompt "red apple with a green leaf" --output apple64.png   # from a 32x32 sprite

The model is https://huggingface.co/ThalisAI/solstice-62m-64px-experimental, downloaded on first use. It has the layers and
size of the Regular model, with its positions stretched over the larger canvas (model.py, resize).

    direct  the sprite is drawn at 64x64 from noise
    hires   the released Regular model draws the 32x32 sprite, which is doubled (Scale2x) and partly drawn again at 64x64:
            noise is mixed in up to t = 0.6, and the 64 px model takes the last 60% of the steps

A 64 px model of your own (train_model.py --size 64) works too: give its path as the checkpoint. Each sprite is drawn on its
own, so a seed draws the same pixels whatever --batch and --pack are.
"""
from pathlib import Path

import numpy as np
import torch

REPO = "ThalisAI/solstice-62m-64px-experimental"
FILE = "pytorch/d62-1224-64px/teacher.safetensors"
REVISION = "f9b6480dea78026b88f2277bf4832bc56ebfb3da"
REGULAR = "pytorch/d62-1224/teacher.safetensors"
METHODS = ("direct", "hires")
SIZE = 64
LEVEL = 0.6   # hires: the noise level at which the 64 px model takes over
MERGE = 24    # hires: colours closer than this in RGB become one before the doubling


def model_file(checkpoint=None):
    """The 64 px model: the released one, downloaded on first use, or a path of your own."""
    import solstice_hub
    if checkpoint is not None and str(checkpoint) != solstice_hub.DEFAULT_CHECKPOINT:
        import solstice_metadata as SM
        path = solstice_hub.checkpoint(checkpoint)
        size = (SM.read_header(path)[0].get("__metadata__") or {}).get("image_size") if Path(path).suffix == ".safetensors" else None
        if size != str(SIZE):
            raise ValueError(f"{path} is not a 64 px model: leave the checkpoint out to use the one from {REPO}")
        return Path(path)
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(REPO, FILE, revision=REVISION))
    except Exception as e:   # noqa: BLE001 - offline, no disk space: one message for all of them
        raise FileNotFoundError(f"{FILE} could not be downloaded from {REPO} "
                                f"({type(e).__name__}: {str(e).strip().splitlines()[0]})") from e


def check_options(method, sampler=None, scheduler="uniform", engine=None, **others):
    """Refuse what the 64 px model was not made for, before anything loads."""
    if method not in METHODS:
        raise ValueError(f"--size64 takes {' or '.join(METHODS)}, not {method}")
    if sampler not in (None, "heun") or scheduler != "uniform":
        raise ValueError("--size64 draws with the Regular model's own sampler (heun, uniform)")
    if engine not in (None, "torch"):
        raise ValueError("--size64 runs with --engine torch")
    used = [k for k, v in others.items() if v]
    if used:
        raise ValueError(f"--size64 does not work with {', '.join('--' + k.replace('_', '-') for k in used)}")


def merge_colours(sprite, distance=MERGE):
    """Turn each colour into a more common one closer than `distance`. The model's pixels are nearly all slightly different,
    and Scale2x only acts where neighbours are equal."""
    sprite, inside = sprite.copy(), sprite[..., 3] > 0
    sprite[~inside] = 0
    if not inside.any():
        return sprite
    colours, index, counts = np.unique(sprite[inside][:, :3], axis=0, return_inverse=True, return_counts=True)
    kept, becomes = [], np.arange(len(colours))
    for i in np.argsort(-counts, kind="stable"):
        away = np.linalg.norm(colours[kept].astype(float) - colours[i], axis=1) if kept else np.array([np.inf])
        if away.min() < distance:
            becomes[i] = kept[away.argmin()]
        else:
            kept.append(i)
    sprite[inside, :3] = colours[becomes[index.ravel()]]
    return sprite


def scale2x(sprite):
    """RGBA uint8 [H, W, 4] -> [2H, 2W, 4] by the Scale2x rules, https://www.scale2x.it/algorithm"""
    p = np.pad(sprite, ((1, 1), (1, 1), (0, 0)), mode="edge")
    b, d, f, h = p[:-2, 1:-1], p[1:-1, :-2], p[1:-1, 2:], p[2:, 1:-1]

    def same(u, v):
        return (u == v).all(-1)
    edge = ~same(b, h) & ~same(d, f)
    out = np.repeat(np.repeat(sprite, 2, 0), 2, 1)
    for y, x, where, colour in ((0, 0, same(d, b), d), (0, 1, same(b, f), f), (1, 0, same(d, h), d), (1, 1, same(h, f), f)):
        out[y::2, x::2][where & edge] = colour[where & edge]
    return out


def to_model_space(sprite):
    """RGBA uint8 [H, W, 4] -> x [1, 4, H, W] in [-1, 1], transparent pixels at colour 0."""
    a = torch.from_numpy(sprite).float() / 255
    opaque = (a[..., 3:] > 0.5).float()
    return torch.cat([(a[..., :3] * 2 - 1) * opaque, opaque * 2 - 1], -1).permute(2, 0, 1)[None].contiguous()   # a permuted input rounds differently


def draw(large, small, condition, uncondition, seed, guidance=4.0, steps=30):
    """One 64x64 PIL RGBA sprite. large: the 64 px backend; small: the Regular 32 px backend for hires, or None for direct."""
    import generate as G
    if small is None:
        return G.to_image(G.sample(large, condition, uncondition, steps, guidance, seed, "heun"))
    sprite = G.to_image(G.sample(small, condition, uncondition, steps, guidance, seed, "heun"))
    start = to_model_space(scale2x(merge_colours(np.array(sprite))))
    return G.to_image(G.sample(large, condition, uncondition, steps, guidance, seed, "heun", init=start, strength=LEVEL))


def iter_generate(prompts, checkpoint=None, method="direct", seed=0, per_prompt=1, steps=None, guidance=4.0, device="auto",
                  text_encoder=None, text_encoder_dtype=None, settings=None):
    """Yields (index, prompt, seed, 64x64 PIL image) in prompt order, seeds seed..seed+per_prompt-1 for each prompt."""
    import generate as G
    import solstice_hub
    if per_prompt < 1 or (steps is not None and steps < 1):
        raise ValueError("sprites per prompt and steps must be positive")
    device = G.resolve_device(device)
    large = G.TorchBackend(model_file(checkpoint), device)
    small = G.TorchBackend(solstice_hub.checkpoint(REGULAR), device) if method == "hires" else None
    steps = steps or large.steps
    if settings is not None:
        settings.update(steps=steps, sampler="heun", scheduler="uniform", size=(SIZE, SIZE))
    encoder = G.TextEncoder(text_encoder or G.DEFAULT_TEXT_ENCODER, device, text_encoder_dtype)
    for i, prompt in enumerate(prompts):
        condition, uncondition = encoder.encode(prompt)
        for s in range(seed, seed + per_prompt):
            yield i, prompt, s, draw(large, small, condition, uncondition, s, guidance, steps)
