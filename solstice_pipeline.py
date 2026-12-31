"""Solstice 62M as a diffusers pipeline: text to 32x32 RGBA pixel-art sprites.

    import torch
    from diffusers import DiffusionPipeline

    pipe = DiffusionPipeline.from_pretrained("ThalisAI/solstice-62m-pixel-art", trust_remote_code=True)
    pipe("a red potion bottle", generator=torch.Generator().manual_seed(0)).images[0].save("potion.png")

It draws the Turbo 20-step model with the Solstice Prism 60M text encoder, and samples like generate.py: the same
prompt template, prompt weights, noise, guidance and Euler (or Heun) steps, so the same seed on the same device gives
the same sprite. generate.py has the options this pipeline leaves out (image to image, palette lock, tilesets, ONNX).

Dependencies: torch diffusers transformers accelerate safetensors numpy pillow
"""
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import DiffusionPipeline
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
from diffusers.utils import logging
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

logger = logging.get_logger("diffusers.solstice_pipeline")

PROMPT_TEMPLATE = "pixel art, 32px, <caption>"
SIZE = 32
GUIDANCE_END = 0.75   # models without distilled guidance (the Regular model) get CFG at t <= 0.75
# text encoder aliases: (repository, revision), as in generate.py. Prism runs its repository's own model code, so the
# revision is pinned
TEXT_ENCODERS = {
    "prism-60m": ("ThalisAI/solstice-prism-60m-t5gemma2b", "6a290b0490f7b3dfd824d860019b177c57fa646a"),
    "prism-140m": ("ThalisAI/solstice-prism-140m-t5gemma2b", "d65f573553f0fd1a320fa0ce66d54e41c07b2a8b"),
    "t5gemma": ("google/t5gemma-2b-2b-ul2", None),
}


# ---- prompt weights: copied from generate.py (tests/test_diffusers_pipeline.py checks that they match) ----

_OPEN, _CLOSE = "", ""   # stand-ins for escaped brackets while parsing


def _split_groups(text):
    """Top-level pieces of `text`: plain runs and bracket groups, split the way ComfyUI splits them."""
    pieces, piece, depth = [], "", 0
    for ch in text:
        if ch == "(" and depth == 0:
            if piece:
                pieces.append(piece)
            piece = ch
            depth = 1
        elif ch == "(":
            piece += ch
            depth += 1
        elif ch == ")":
            depth -= 1
            piece += ch
            if depth == 0:
                pieces.append(piece)
                piece = ""
        else:
            piece += ch
    if piece:
        pieces.append(piece)
    return pieces


def _weighted_pieces(text, weight):
    out = []
    for piece in _split_groups(text):
        if len(piece) < 2 or piece[0] != "(" or piece[-1] != ")":
            out.append((piece, weight))
            continue
        inner, inner_weight = piece[1:-1], weight * 1.1
        colon = inner.rfind(":")
        if colon > 0:
            try:
                inner_weight = float(inner[colon + 1:])
                inner = inner[:colon]
            except ValueError:
                pass
        out += _weighted_pieces(inner, inner_weight)
    return out


def parse_weights(prompt):
    """ComfyUI weight syntax -> [(text, weight)] in order; joining the texts gives the prompt without the syntax."""
    text = prompt.replace("\\(", _OPEN).replace("\\)", _CLOSE)
    return [(t.replace(_OPEN, "(").replace(_CLOSE, ")"), w) for t, w in _weighted_pieces(text, 1.0)]


def prompt_token_weights(tokenizer, template, prompts, length=64):
    """(plain prompts, weights [N, length] or None). Plain prompts have the weight syntax removed and are what the
    encoder reads; weights belong to the tokens of template.replace("<caption>", plain), padded and truncated to
    `length` like the encoder's input. The template, padding and anything after truncation weigh 1.0; a token takes
    the weight of its first non-space character. None when every weight is 1.0 (the unweighted path, unchanged)."""
    parsed = [parse_weights(p) for p in prompts]
    plain = ["".join(t for t, _ in pieces) for pieces in parsed]
    if all(w == 1.0 for pieces in parsed for _, w in pieces):
        return plain, None
    head = template.index("<caption>")
    weights = torch.ones(len(prompts), length)
    batch = tokenizer([template.replace("<caption>", p) for p in plain], padding="max_length", max_length=length,
                      truncation=True, return_offsets_mapping=True)
    for row, (pieces, offsets, mask) in enumerate(zip(parsed, batch["offset_mapping"], batch["attention_mask"])):
        chars = [1.0] * head
        for text, w in pieces:
            chars += [w] * len(text)
        text = template.replace("<caption>", plain[row])
        chars += [1.0] * (len(text) - len(chars))   # any template text after the caption
        for col, ((start, end), keep) in enumerate(zip(offsets, mask)):
            first = next((i for i in range(start, end) if not text[i].isspace()), None) if keep else None
            if first is not None:
                weights[row, col] = chars[first]
    return plain, weights


def apply_token_weights(condition, weights):
    """Weighted (tokens, mask, pool). ComfyUI moves each weighted token along z - z_empty, but Solstice's empty prompt
    is all zeros and the model RMS-normalises every text token, so that is a pure rescale the model never sees. Here
    the reference is the prompt's own mean token (its pool), z = (z - pool) * w + pool, which changes direction and
    survives the norm, and the pool becomes the weight-averaged mean of the weighted tokens."""
    if weights is None:
        return condition
    tokens, mask, pool = condition
    w = weights.to(tokens.device, tokens.dtype)[..., None]
    m = mask[..., None].to(tokens.dtype)
    ref = pool[:, None]
    tokens = torch.where(w != 1.0, (tokens - ref) * w + ref, tokens) * m
    pool = (tokens * w * m).sum(1) / (w * m).sum(1).clamp(min=1e-6)
    return tokens, mask, pool


class SolsticePipeline(DiffusionPipeline):
    """transformer: SolsticeTransformer. scheduler: FlowMatchEulerDiscreteScheduler (shift 1).
    text_encoder: "prism-60m" (default), "prism-140m", "t5gemma" (gated), or a repository id or folder of either kind;
    it downloads on the first prompt. It is not a registered component, so save_pretrained leaves it out."""

    def __init__(self, transformer, scheduler, text_encoder: str = "prism-60m"):
        super().__init__()
        self.register_modules(transformer=transformer, scheduler=scheduler)
        self.set_text_encoder(text_encoder)
        self._unmerged = {}   # layer name -> its weight before any LoRA

    # ---- text ----

    def set_text_encoder(self, name):
        """Use another text encoder from the next prompt on."""
        self._encoder_name, self._encoder, self._tokenizer = name, None, None

    def _load_text_encoder(self, device):
        if self._encoder is None:
            from transformers import AutoModel, AutoTokenizer, T5GemmaEncoderModel
            from transformers.utils import logging as transformers_logging

            name, revision = TEXT_ENCODERS.get(self._encoder_name, (self._encoder_name, None))
            if (Path(name) / "config.json").is_file():
                config = Path(name) / "config.json"
            else:
                from huggingface_hub import hf_hub_download

                config = hf_hub_download(name, "config.json", revision=revision)
            prism = json.loads(Path(config).read_text()).get("model_type") == "solstice_prism"
            # a plain Gemma tokenizer: no repository code needed (and no "model of type solstice_prism" warning)
            level = transformers_logging.get_verbosity()
            transformers_logging.set_verbosity_error()
            try:
                tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False)
            finally:
                transformers_logging.set_verbosity(level)
            tokenizer.padding_side = "right"
            if prism:
                encoder = AutoModel.from_pretrained(name, revision=revision, trust_remote_code=True).float()
            else:
                encoder = T5GemmaEncoderModel.from_pretrained(
                    name, revision=revision, is_encoder_decoder=False,
                    dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
            self._encoder, self._tokenizer = encoder.eval().requires_grad_(False), tokenizer
        return self._encoder.to(device), self._tokenizer

    @torch.no_grad()
    def encode_prompt(self, prompts, device=None):
        """(condition, uncondition), each (tokens [N, 64, 2304], mask [N, 64], pool [N, 2304]); uncondition has one
        row, the empty prompt, which gets no template. (word:1.3) weights work as in generate.py and ComfyUI."""
        device = torch.device(device or self._execution_device)
        encoder, tokenizer = self._load_text_encoder(device)
        plain, weights = prompt_token_weights(tokenizer, PROMPT_TEMPLATE, list(prompts))
        batch = tokenizer([PROMPT_TEMPLATE.replace("<caption>", p) for p in plain] + [""], padding="max_length",
                          max_length=64, truncation=True, return_tensors="pt").to(device)
        mask = batch.attention_mask.bool()
        out = encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
        if hasattr(out, "pool"):   # Prism returns Solstice's conditioning directly
            tokens, pool = out.tokens.float(), out.pool.float()
        else:
            tokens = torch.where(mask[..., None], out.last_hidden_state.float(), 0.0)
            pool = tokens.sum(1) / mask.sum(1).clamp(min=1)[:, None]
        n = len(plain)
        condition = apply_token_weights((tokens[:n], mask[:n], pool[:n]), weights)
        return condition, (tokens[n:], mask[n:], pool[n:])

    # ---- checkpoints and LoRAs ----

    def load_checkpoint(self, name):
        """Switch to another Solstice checkpoint: "student-8-step", "student-4-step", "student-2-step" (Turbo),
        "guidance-40-step", "teacher" (the Regular model), or a path under pytorch/. Loaded LoRAs are dropped."""
        self.register_modules(transformer=self.transformer.other_checkpoint(name))
        self._unmerged = {}

    def load_lora_weights(self, pretrained_model_name_or_path, weight_name=None, strength=1.0):
        """Merge a Solstice LoRA (a .safetensors file, a folder or a repository id) into the model:
        W += strength * alpha / rank * B @ A. Calls add up; unload_lora_weights() restores the model."""
        from safetensors import safe_open

        source = Path(pretrained_model_name_or_path)
        if source.is_file():
            path = source
        else:
            local = source.is_dir()
            if weight_name is None:
                from huggingface_hub import list_repo_files

                files = [p.name for p in source.iterdir()] if local else list_repo_files(str(source))
                files = [f for f in files if "/" not in f and f.endswith(".safetensors")
                         and not f.endswith(".bf16.safetensors")]
                if len(files) != 1:
                    raise ValueError(f"pass weight_name=: found {sorted(files) or 'no .safetensors file'} in {source}")
                weight_name = files[0]
            if local:
                path = source / weight_name
            else:
                from huggingface_hub import hf_hub_download

                path = hf_hub_download(str(source), weight_name)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            release, base = self.transformer.config.release, (meta.get("base") or "").split(" ")[0]
            if base and base != release:
                logger.warning(f"this LoRA was trained on {base}, not {release}: a LoRA fits only its own release")
            scale = strength * float(meta.get("alpha", 16)) / float(meta.get("rank", 16))
            modules = dict(self.transformer.named_modules())
            names = sorted({k.rsplit(".", 1)[0] for k in f.keys()})
            unknown = [n for n in names if n not in modules]
            if unknown:
                raise ValueError(f"not a LoRA for this model: no layer {unknown[0]}")
            for name in names:
                weight = modules[name].weight
                a, b = f.get_tensor(f"{name}.A").float(), f.get_tensor(f"{name}.B").float()
                self._unmerged.setdefault(name, weight.data.clone())
                weight.data += (scale * (b @ a)).to(weight)

    def unload_lora_weights(self):
        """Remove every merged LoRA."""
        modules = dict(self.transformer.named_modules())
        for name, weight in self._unmerged.items():
            modules[name].weight.data.copy_(weight)
        self._unmerged = {}

    # ---- sampling ----

    @torch.no_grad()
    def __call__(self, prompt, height=SIZE, width=SIZE, num_inference_steps=None, guidance_scale=4.0,
                 num_images_per_prompt=1, generator=None, output_type="pil", return_dict=True):
        """Draw 32x32 RGBA sprites with binary transparency.

        prompt: a string or a list. The template "pixel art, 32px, <prompt>" is added for you.
        num_inference_steps: default the checkpoint's own (20 for Turbo 20-step).
        generator: a torch.Generator, or a list with one per image. One generator per image, seeded seed, seed + 1,
        ..., gives the sprites generate.py --batch draws.
        output_type: "pil" (RGBA images), "np" ([N, 32, 32, 4] in 0..1), "pt" ([N, 4, 32, 32] in 0..1) or "latent"
        (the raw sample in about -1..1, alpha not yet binary)."""
        if (height, width) != (SIZE, SIZE):
            raise ValueError("Solstice 62M draws 32x32 sprites only; upscale the result with nearest neighbour")
        if output_type not in ("pil", "np", "pt", "latent"):
            raise ValueError("output_type must be pil, np, pt or latent")
        if self.transformer.dtype == torch.float16:
            raise ValueError("Solstice 62M runs in fp32 or bf16, not fp16: use dtype=torch.bfloat16 or leave it out")
        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        model, device = self.transformer, self._execution_device
        n = len(prompts) * num_images_per_prompt
        condition, uncondition = self.encode_prompt(prompts, device)
        condition = tuple(c.repeat_interleave(num_images_per_prompt, 0) for c in condition)
        uncondition = tuple(c.expand(n, *c.shape[1:]) for c in uncondition)
        guided = model.w_mlp is not None   # guidance-distilled: the scale is an input, with no second pass
        self_cond = model.self_cond and not guided
        heun = model.config.sampler == "heun"
        w = torch.full((n,), float(guidance_scale), device=device) if guided else None
        # as generate.py: bf16 autocast on CUDA, fp32 on the CPU
        autocast = device.type == "cuda" or model.dtype != torch.float32
        state = {"sc": None}   # self-conditioning: the previous evaluation's estimate of the sprite

        def evaluate(x, t, condition):
            tokens, mask, pool = condition
            with torch.autocast(device.type, torch.bfloat16, enabled=autocast):
                return model(x, t.expand(n), pool, tokens, mask, w, sc=state["sc"]).float()

        def velocity(x, t):
            v = evaluate(x, t, condition)
            if not guided and guidance_scale != 1.0 and t <= GUIDANCE_END + 1e-5:
                unconditional = evaluate(x, t, uncondition)
                v = unconditional + guidance_scale * (v - unconditional)
            if self_cond:
                state["sc"] = (x - t * v).clamp(-1, 1)
            return v

        x = randn_tensor((n, model.channels, SIZE, SIZE), generator=generator, device=device,
                         dtype=torch.float32)
        steps = num_inference_steps or model.config.sampling_steps
        # the uniform grid 1, ..., 1 / steps, 0 the models are distilled on; the scheduler's own default ends at 0.001
        self.scheduler.set_timesteps(sigmas=torch.linspace(1, 0, steps + 1)[:-1].tolist(), device=device)
        sigmas = self.scheduler.sigmas
        with self.progress_bar(total=steps) as progress:
            for i, timestep in enumerate(self.scheduler.timesteps):
                v = velocity(x, sigmas[i])
                if heun and i < steps - 1:   # average with the velocity at the Euler step's end point
                    v = 0.5 * (v + velocity(x + (sigmas[i + 1] - sigmas[i]) * v, sigmas[i + 1]))
                x = self.scheduler.step(v, timestep, x).prev_sample
                progress.update()
        self.maybe_free_model_hooks()
        images = x if output_type == "latent" else self._decode(x, output_type)
        return ImagePipelineOutput(images=images) if return_dict else (images,)

    @staticmethod
    def _decode(x, output_type="pil"):
        """RGBA with alpha 0 or 255 (opaque where the alpha channel is above 0); hidden pixels are black."""
        x = x.float().clamp(-1, 1).cpu()
        opaque = (x[:, 3:] > 0).float()
        rgba = torch.cat([((x[:, :3] + 1) * 127.5).round().clamp(0, 255) * opaque, opaque * 255], 1)
        if output_type == "pt":
            return rgba / 255
        rgba = rgba.permute(0, 2, 3, 1)
        if output_type == "np":
            return (rgba / 255).numpy()
        return [Image.fromarray(a) for a in rgba.numpy().astype(np.uint8)]
