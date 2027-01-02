"""Generate one 32x32 RGBA sprite from a Safetensors checkpoint or ONNX export.

r80-1202 (pytorch/r80-1202, onnx/r80-1202) uses config.json: r80 sizes, x0 prediction and
self-conditioning, sampled by default with 30 Heun steps. s80-1201 files (pytorch/s80-1201,
pytorch/s80-1201-100k, onnx/s80-1201) use configs/s80-1201.json and Euler sampling. A Safetensors
file names its config in its metadata; files without that entry are s80-1201 files. An ONNX
export with an `sc` input is the r80-1202 teacher.

Dependencies: torch transformers safetensors numpy pillow
ONNX also needs onnxruntime (CPU) or onnxruntime-gpu (CUDA).
The checkpoint and the text encoder are downloaded from Hugging Face on first use (solstice_hub.py): the checkpoint
defaults to Turbo 20-step of Solstice 62M 1.0, and a file of your own is used as it is. Text encoders: T5Gemma-2b (the encoder Solstice was trained with,
gated: accept its terms and log in first) or a Solstice Prism encoder (prism-60m / prism-140m), a small distilled
stand-in with the same output, loaded with its repository's own model code from a pinned revision.

    python generate.py --prompt "golden crown" --output crown.png
    python generate.py pytorch/d62-1224/teacher.safetensors --prompt "golden crown" --output crown.png --batch 8

The command line and generate() use Prism 60M unless --text-encoder / text_encoder= says otherwise.
"""

import argparse
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).absolute().parent
# python puts the *real* folder of a symlinked script on sys.path; keep the visible one, so the sibling modules
# resolve inside a Hugging Face cache snapshot (files there are symlinks into blobs/)
import os as _os
import sys as _sys
if _os.path.dirname(_os.path.abspath(__file__)) not in _sys.path:
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import solstice_hub

CONFIG = json.loads((ROOT / "config.json").read_text())
S80_CONFIG = "configs/s80-1201.json"
SAMPLERS = ("euler", "heun", "fireflow", "bns")
SCHEDULERS = ("uniform", "fitted")
REGULAR_SHA256 = "cef2731f5db023e5be5b1e8d8e72ba494abaa4b709bbb14e1bee16dc442514ef"
REGULAR_CALLS = {11: 19, 9: 15}
TEXT_ENCODER = "google/t5gemma-2b-2b-ul2"   # the encoder Solstice was trained with (training uses it directly)
DEFAULT_TEXT_ENCODER = "prism-60m"           # what generate(), iter_generate_many() and the command line draw with
# --text-encoder aliases: (repo, revision). Prism runs its repository's own model code (trust_remote_code), so
# the alias pins the reviewed revision; a repo id or folder given directly loads as is.
TEXT_ENCODERS = {
    "t5gemma": (TEXT_ENCODER, None),
    "prism-60m": ("ThalisAI/solstice-prism-60m-t5gemma2b", "6a290b0490f7b3dfd824d860019b177c57fa646a"),
    "prism-140m": ("ThalisAI/solstice-prism-140m-t5gemma2b", "d65f573553f0fd1a320fa0ce66d54e41c07b2a8b"),
    # pre-quantised fp8 encoders (model_fp8.safetensors): always loaded in fp8, downloaded whole (no ONNX files there)
    "t5gemma-fp8": ("ThalisAI/solstice-t5gemma-2b-encoder-fp8", "d2dee676834f70f443647ce7444cc81828431115"),
    "prism-60m-fp8": ("ThalisAI/solstice-prism-60m-t5gemma2b-fp8", "294a867649743b828ba807c3229eace391e45d42"),
    "prism-140m-fp8": ("ThalisAI/solstice-prism-140m-t5gemma2b-fp8", "6a17d5326aea41e73896b578335cdda66709f12c"),
}
FP8_ENCODERS = ("t5gemma-fp8", "prism-60m-fp8", "prism-140m-fp8")


def load_config(name):
    return json.loads((ROOT / name).read_text())


def teacher_sampling(config):
    """(steps, sampler) a teacher uses by default."""
    sampling = config["sampling"]
    return int(sampling["teacher_steps"]), sampling.get("solver", "euler")


def resolve_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available to PyTorch")
    return torch.device(name)


FP8_FILE = "model_fp8.safetensors"   # a pre-quantised encoder, next to its config.json and tokenizer
FP8_FORMAT = "solstice-fp8-rows"
FP8_LAYOUT = ("<module>.weight float8_e4m3fn [out, in] and <module>.weight_scale bfloat16 [out, 1] for every Linear and "
              "Embedding, weight = weight.float() * weight_scale; every other tensor as stored")


# Weight-only fp8 generator files (release_model.py fp8, pytorch/<release>/fp8/): metadata weight_dtype=FP8_WEIGHTS,
# the FP8_LAYOUT tensors for Linear and Conv2d weights (a conv's scale is [out, 1, 1, 1]), every other tensor as in the
# bf16 file. They load dequantised to the model's fp32 weights, so they halve the file, not the memory in use.
FP8_WEIGHTS = "fp8_e4m3fn_rowscale"


def need_float8(what="fp8 weights"):
    """Refuse clearly when this PyTorch has no float8_e4m3fn dtype (added in PyTorch 2.1)."""
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError(f"{what} need PyTorch 2.1 or newer (torch.float8_e4m3fn); this is PyTorch "
                           f"{torch.__version__}. Use the bf16 or fp32 file instead.")


def _fp8_rows(weight):
    """float8_e4m3fn weights with one bf16 scale per row (per output channel / per token), shaped to broadcast: [out, 1]
    for a matrix, [out, 1, 1, 1] for a conv kernel. The scale is rounded to bf16 before dividing, so dequantising with
    the stored scale gives back exactly the quantised values."""
    need_float8()
    fmax = torch.finfo(torch.float8_e4m3fn).max
    amax = weight.float().abs().flatten(1).amax(1).view(-1, *[1] * (weight.dim() - 1))
    scale = (amax / fmax).clamp(min=1e-12).to(torch.bfloat16)
    return (weight.float() / scale.float()).clamp(-fmax, fmax).to(torch.float8_e4m3fn), scale


def dequantise_fp8(state, dtype=torch.float32):
    """A plain state dict from a weight-only fp8 one: <name>.weight = weight.float() * weight_scale in `dtype`, the
    <name>.weight_scale entries dropped, every other tensor unchanged."""
    out = {}
    for key, value in state.items():
        if key.endswith(".weight_scale"):
            if key[:-len("_scale")] not in state:
                raise ValueError(f"{key} has no {key[:-len('_scale')]}")
            continue
        if value.dtype == torch.float8_e4m3fn:
            scale = state.get(f"{key}_scale")
            if scale is None:
                raise ValueError(f"{key} is float8_e4m3fn but the file has no {key}_scale")
            value = (value.float() * scale.float()).to(dtype)
        out[key] = value
    return out


def load_generator_state(path, metadata=None):
    """The state dict of a generator .safetensors file (fp32, bf16 or weight-only fp8, which is dequantised to fp32)."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    if metadata is None:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
    if metadata.get("weight_dtype") == FP8_WEIGHTS:
        need_float8(f"{Path(path).name} (weight-only fp8)")
        return dequantise_fp8(load_file(str(path)))
    if metadata.get("weight_dtype"):
        raise ValueError(f"{Path(path).name}: unknown weight_dtype {metadata['weight_dtype']!r} (this generate.py reads "
                         f"{FP8_WEIGHTS}); update generate.py or use the bf16 or fp32 file")
    return load_file(str(path))


class _Fp8Linear(torch.nn.Module):
    """Weight-only fp8 Linear: stored as fp8, dequantised to the activation dtype on use."""

    def __init__(self, linear, quantised=None):
        super().__init__()
        weight, scale = quantised or _fp8_rows(linear.weight.data)
        self.register_buffer("weight8", weight)
        self.register_buffer("scale", scale)
        self.bias = linear.bias

    def forward(self, x):
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return torch.nn.functional.linear(x, self.weight8.to(x.dtype) * self.scale.to(x.dtype), bias)


class _Fp8Embedding(torch.nn.Module):
    """Weight-only fp8 embedding table (Gemma's is 256k x 2304, about a fifth of the encoder)."""

    def __init__(self, embedding, quantised=None, dtype=torch.bfloat16):
        super().__init__()
        weight, scale = quantised or _fp8_rows(embedding.weight.data)
        self.register_buffer("weight8", weight)
        self.register_buffer("scale", scale)
        self.padding_idx, self.embedding_dim = embedding.padding_idx, embedding.embedding_dim
        self.num_embeddings = embedding.num_embeddings
        self.dtype = dtype   # the encoder's compute dtype

    @property
    def weight(self):
        return self.weight8

    def forward(self, ids):
        return self.weight8[ids].to(self.dtype) * self.scale[ids].to(self.dtype)


def to_fp8(module):
    """Swap every Linear and Embedding for its weight-only fp8 form (halves bf16 memory: 4.9 GB -> 2.4 GB)."""
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(parent, name, _Fp8Linear(child))
            elif isinstance(child, torch.nn.Embedding):
                setattr(parent, name, _Fp8Embedding(child))
    return module


def _empty(build):
    """Run build() with every new parameter on the meta device (buffers stay real): no random init of weights that
    load_fp8 replaces anyway."""
    register = torch.nn.Module.register_parameter

    def meta(self, name, param):
        register(self, name, None if param is None else torch.nn.Parameter(param.to("meta"), param.requires_grad))

    torch.nn.Module.register_parameter = meta
    try:
        return build()
    finally:
        torch.nn.Module.register_parameter = register


def load_fp8(module, path, dtype):
    """Fill a module built by _empty from a pre-quantised file (FP8_LAYOUT): each Linear / Embedding with a
    <name>.weight_scale becomes its fp8 form, every other tensor loads cast to the compute dtype."""
    from safetensors.torch import load_file

    state = load_file(str(path))
    fp8 = set()
    for prefix, parent in list(module.named_modules()):
        for name, child in list(parent.named_children()):
            key = f"{prefix}.{name}" if prefix else name
            if f"{key}.weight_scale" not in state:
                continue
            quantised = state.pop(f"{key}.weight"), state.pop(f"{key}.weight_scale")
            if isinstance(child, torch.nn.Linear):
                setattr(parent, name, _Fp8Linear(child, quantised))
            elif isinstance(child, torch.nn.Embedding):
                setattr(parent, name, _Fp8Embedding(child, quantised, dtype))
            else:
                raise ValueError(f"{path}: {key} has fp8 weights but is a {type(child).__name__}")
            fp8 |= {f"{key}.weight8", f"{key}.scale"}
    state = {k: v.to(dtype) if v.is_floating_point() else v for k, v in state.items()}
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in missing if k not in fp8]
    if missing or unexpected or any(p.is_meta for p in module.parameters()):
        raise ValueError(f"{path} does not match the encoder: missing {missing[:3]}, unexpected {unexpected[:3]}")
    return module.eval().requires_grad_(False)


def _fp8_file(name):
    """The pre-quantised encoder file for a local folder (or the file itself), or None."""
    path = Path(name)
    if path.suffix == ".safetensors" and path.is_file():
        return path
    return path / FP8_FILE if (path / FP8_FILE).is_file() else None


def _is_prism(name, revision=None):
    """True if `name` (repo id or folder) is a Solstice Prism encoder, by its config's model_type."""
    path = Path(name)
    if path.is_dir():
        config = path / "config.json"
    else:
        from huggingface_hub import hf_hub_download
        config = Path(hf_hub_download(name, "config.json", revision=revision))
    return json.loads(config.read_text()).get("model_type") == "solstice_prism"


# Prompt weights in ComfyUI's syntax: (word) x1.1, ((word)) x1.21, (word:1.3) sets 1.3, \( and \) are literal
# brackets; [word] is plain text, as in ComfyUI. Written to match ComfyUI's token_weights (comfy/sd1_clip.py)
# exactly, including its handling of unmatched brackets, and tested against it.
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


class TextEncoder:
    """Frozen text encoder giving Solstice's conditioning: token states [B, 64, 2304] with padding zeroed, mask, and
    pool = masked mean. `name` is an alias from TEXT_ENCODERS, a repo id or a local folder.

    T5Gemma-2b dtype: "bf16" (default on CUDA, 4.9 GB), "fp8" (CUDA, weight-only, 2.4 GB) or "fp32" (default on
    CPU, 10.5 GB). Solstice Prism dtype: "fp32" (default; 290 MB for 60M, 638 MB for 140M) or "bf16".
    "fp8" with a folder (or file) holding a pre-quantised model_fp8.safetensors loads it directly, for T5Gemma or Prism,
    on CUDA (bf16 compute) or the CPU (fp32 compute): no upstream weights and no conversion at load. The aliases
    t5gemma-fp8 (2.6 GB, ungated), prism-60m-fp8 and prism-140m-fp8 download such a repo and always load in fp8."""

    def __init__(self, name, device, dtype=None):
        from transformers import AutoTokenizer, T5GemmaEncoderModel

        if name in FP8_ENCODERS:   # a pre-quantised repo: fetch its pinned revision, then load it as a local folder
            if dtype not in (None, "fp8"):
                raise ValueError(f"{name} is an fp8 encoder; leave --text-encoder-dtype unset or use fp8")
            from huggingface_hub import snapshot_download
            repo, revision = TEXT_ENCODERS[name]
            name, dtype = snapshot_download(repo, revision=revision, ignore_patterns=["assets/*"]), "fp8"
        name, revision = TEXT_ENCODERS.get(name, (name, None))
        fp8_file = _fp8_file(name) if dtype == "fp8" else None
        if fp8_file is not None:
            name = str(fp8_file.parent)
        self.device = device
        self.prism = _is_prism(name, revision)
        # the tokenizer is a plain Gemma tokenizer: never run repository code for it (and skip the harmless
        # "model of type solstice_prism" warning that reading a Prism config prints)
        from transformers.utils import logging as hf_logging
        level = hf_logging.get_verbosity(); hf_logging.set_verbosity_error()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False)
        finally:
            hf_logging.set_verbosity(level)
        self.tokenizer.padding_side = "right"
        if fp8_file is not None:   # pre-quantised: no upstream weights, no conversion; on the CPU it computes in fp32
            from transformers import AutoConfig, AutoModel

            compute = torch.bfloat16 if device.type == "cuda" else torch.float32
            config = AutoConfig.from_pretrained(name, trust_remote_code=self.prism)
            if self.prism:
                encoder = _empty(lambda: AutoModel.from_config(config, trust_remote_code=True))
            else:
                config.is_encoder_decoder = False
                encoder = _empty(lambda: T5GemmaEncoderModel(config))
            self.encoder = load_fp8(encoder, fp8_file, compute).to(device)
            return
        if self.prism:
            from transformers import AutoModel

            dtype = dtype or "fp32"
            if dtype not in ("fp32", "bf16"):
                raise ValueError(f"Solstice Prism runs in fp32 or bf16, or fp8 from a folder with {FP8_FILE}")
            model = AutoModel.from_pretrained(name, revision=revision, trust_remote_code=True)
            self.encoder = model.to(device, torch.float32 if dtype == "fp32" else torch.bfloat16).eval()
            self.encoder.requires_grad_(False)
            return
        dtype = dtype or ("bf16" if device.type == "cuda" else "fp32")
        if dtype not in ("fp32", "bf16", "fp8"):
            raise ValueError("text encoder dtype must be fp32, bf16 or fp8")
        if dtype == "fp8" and device.type != "cuda":
            raise ValueError(f"converting T5Gemma to fp8 at load needs a CUDA device; a folder with {FP8_FILE} "
                             "also runs on the CPU")
        torch_dtype = torch.float32 if dtype == "fp32" else torch.bfloat16
        encoder = T5GemmaEncoderModel.from_pretrained(name, dtype=torch_dtype, is_encoder_decoder=False)
        if dtype == "fp8":   # converted on the CPU, so the GPU never holds the bf16 copy
            encoder = to_fp8(encoder)
        self.encoder = encoder.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, prompt):
        """(condition, uncondition) for one prompt, each (tokens [1, 64, 2304], mask [1, 64], pool [1, 2304]).
        ComfyUI weight syntax in the prompt (see parse_weights) moves its tokens' states (apply_token_weights)."""
        (prompt,), weights = prompt_token_weights(self.tokenizer, CONFIG["text_encoder"]["prompt_template"], [prompt])
        condition, uncondition = self._encode(prompt)
        if weights is not None:
            condition = apply_token_weights(condition, weights)
        return condition, uncondition

    def _encode(self, prompt):
        if self.prism:   # the Prism model applies the same template and leaves "" unprefixed
            out = self.encoder.encode([prompt, ""], self.tokenizer)
            batch = self.tokenizer([CONFIG["text_encoder"]["prompt_template"].replace("<caption>", prompt), ""],
                                   padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            condition = (out.tokens.float(), batch.attention_mask.bool().to(self.device), out.pool.float())
            return tuple(x[0:1] for x in condition), tuple(x[1:2] for x in condition)
        # The empty string is deliberately unprefixed: it is the unconditional prompt.
        strings = [CONFIG["text_encoder"]["prompt_template"].replace("<caption>", prompt), ""]
        batch = self.tokenizer(
            strings, padding="max_length", max_length=64, truncation=True, return_tensors="pt"
        ).to(self.device)
        mask = batch.attention_mask.bool()
        hidden = self.encoder(**batch).last_hidden_state.float()
        hidden = torch.where(mask[..., None], hidden, 0.0)
        pool = hidden.sum(1) / mask.sum(1).clamp(min=1)[:, None]
        condition = (hidden, mask, pool)
        return tuple(x[0:1] for x in condition), tuple(x[1:2] for x in condition)

    @torch.inference_mode()
    def encode_many(self, prompts):
        """(condition, uncondition) for several prompts in one encoder pass: condition rows [N, ...] in prompt order,
        uncondition [1, ...] (the empty prompt, shared). Row i matches encode(prompts[i]) up to batched rounding."""
        template = CONFIG["text_encoder"]["prompt_template"]
        prompts, weights = prompt_token_weights(self.tokenizer, template, list(prompts))
        if self.prism:
            out = self.encoder.encode(prompts + [""], self.tokenizer)
            batch = self.tokenizer([template.replace("<caption>", p) for p in prompts] + [""],
                                   padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            rows = (out.tokens.float(), batch.attention_mask.bool().to(self.device), out.pool.float())
        else:
            batch = self.tokenizer([template.replace("<caption>", p) for p in prompts] + [""],
                                   padding="max_length", max_length=64, truncation=True, return_tensors="pt"
                                   ).to(self.device)
            mask = batch.attention_mask.bool()
            hidden = self.encoder(**batch).last_hidden_state.float()
            hidden = torch.where(mask[..., None], hidden, 0.0)
            pool = hidden.sum(1) / mask.sum(1).clamp(min=1)[:, None]
            rows = (hidden, mask, pool)
        n = len(prompts)
        condition, uncondition = tuple(x[:n] for x in rows), tuple(x[n:n + 1] for x in rows)
        if weights is not None:
            condition = apply_token_weights(condition, weights)
        return condition, uncondition


def merge_lora(model, path, strength=1.0):
    """Add a LoRA (loras/<release>/*/lora.safetensors) into the model's linear weights: W += s * alpha/rank * B @ A.

    LoRAs are trained on a release's teacher and also work on its students (the Turbo models).
    """
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        scale = strength * float(meta.get("alpha", 16)) / float(meta.get("rank", 16))
        modules = dict(model.named_modules())
        names = sorted({k.rsplit(".", 1)[0] for k in f.keys()})
        for name in names:
            linear = modules[name]
            a, b = f.get_tensor(f"{name}.A").float(), f.get_tensor(f"{name}.B").float()
            linear.weight.data += (scale * (b @ a)).to(linear.weight.dtype)
    return meta


def flare_engine(model, device, steps):
    """-> (a solstice_flare.Engine for this model, None) or (None, why it cannot be used). --engine flare: the Solstice 62M
    Flare sampler (github.com/thalismind/solstice-62m-flare), fused Triton kernels and CUDA graphs for the Turbo and
    Guidance models on NVIDIA Blackwell and newer cards under Linux. LoRAs are merged into the model before this."""
    import sys
    if sys.platform != "linux":
        return None, "Flare runs on Linux only"
    if device.type != "cuda":
        return None, "Flare needs a CUDA device"
    try:
        from solstice_flare import Engine
        from solstice_flare.engine import unsupported
    except ImportError:
        return None, ("the solstice_flare package is not installed "
                      "(pip install git+https://github.com/thalismind/solstice-62m-flare)")
    reason = unsupported(model, device)
    if reason:
        return None, reason
    try:
        return Engine(model, steps=steps), None
    except Exception as e:     # the engine refuses a model or card it cannot run; the standard sampler still can
        return None, f"the engine could not be built ({e})"


ENGINES = ("torch", "onnx", "flare")   # --engine: what runs the image model
FILE_ENGINES = {".safetensors": ("torch", "flare"), ".onnx": ("onnx",)}


def pick_engine(checkpoint, engine=None):
    """--engine: torch (PyTorch) or flare (Solstice 62M Flare) for a .safetensors file, onnx (ONNX Runtime) for an
    .onnx export. None picks from the file: torch for .safetensors, onnx for .onnx."""
    suffix = Path(checkpoint).suffix
    if suffix not in FILE_ENGINES:
        raise ValueError("Choose a .safetensors or .onnx model")
    if engine is None:
        return FILE_ENGINES[suffix][0]
    if engine not in ENGINES:
        raise ValueError(f"--engine must be one of {', '.join(ENGINES)}")
    if engine not in FILE_ENGINES[suffix]:
        allowed = " or ".join(f"--engine {e}" for e in FILE_ENGINES[suffix])
        raise ValueError(f"--engine {engine} cannot run a {suffix} file ({Path(checkpoint).name}); a {suffix} file "
                         f"takes {allowed}" + (" (the .safetensors file of the same model runs with --engine torch "
                                                "or flare)" if suffix == ".onnx" else
                                                " (ONNX exports are the .onnx files under onnx/)"))
    return engine


COMPILE_MODES = ("default", "reduce-overhead", "max-autotune")


class TorchBackend:
    """A Safetensors checkpoint run in PyTorch (bf16 autocast on CUDA).

    cuda_graph=True replays each forward from a CUDA graph captured on first use (one per batch size and input set),
    with the same output as eager mode. One eager forward of these models is mostly kernel launch overhead (about
    66 ms of CPU time against under 9 ms on the GPU, measured on an RTX PRO 5000), so graphs make a batch-1 sprite
    about 8x faster and batch 64 about 1.3x. Capture takes a few extra forwards and some GPU memory per shape.
    """

    def __init__(self, checkpoint, device, lora=None, lora_strength=1.0, cuda_graph=False, engine="torch",
                 compile=None):
        from safetensors import safe_open
        from model import SolsticeGenerator

        with safe_open(checkpoint, framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
        self.profile_checkpoint = checkpoint if engine == "torch" and lora is None else None
        self.guided = metadata.get("guidance_distilled") == "true"
        self.steps = int(metadata.get("sampling_steps", 40))
        # Distilled students are Euler-step models; teachers name their sampler (s80-1201 files: Euler).
        self.sampler = "euler" if self.guided else metadata.get("sampler", "euler")
        config = load_config(metadata.get("config", S80_CONFIG))
        kwargs = dict(config["constructor"], guidance=self.guided)
        # Self-conditioning feeds the previous step's x0 estimate back in (zeros on the first step).
        self.self_cond = bool(kwargs.get("self_cond")) and not self.guided
        # Distilled students keep the teacher's self-conditioning input layer (fed zeros while distilling), so they
        # take a reference picture there too (sample(reference=...)).
        self.sc_input = bool(kwargs.get("self_cond"))
        self.model = SolsticeGenerator(**kwargs)
        self.model.load_state_dict(load_generator_state(checkpoint, metadata), strict=True)
        self.size = int(metadata.get("image_size", 32))   # written by train_model.py --size
        if self.size != 32:
            if lora or engine != "torch":
                raise ValueError(f"this is a {self.size}x{self.size} model: it draws text to image with the torch engine, without LoRAs")
            self.model.resize(self.size)
        if lora:
            merge_lora(self.model, lora, lora_strength)
        self.model = self.model.to(device).eval().requires_grad_(False)
        self.device = device
        if cuda_graph and device.type != "cuda":
            raise ValueError("CUDA graphs need a CUDA device")
        self.cuda_graph = cuda_graph
        self.graphs = {}
        # engine="flare": steps without a reference picture run through the Flare engine when it supports this model
        # and card; otherwise a note says why and the torch engine (with --cuda-graph if given) runs as before.
        if engine not in FILE_ENGINES[".safetensors"]:
            raise ValueError(f"a .safetensors file runs with --engine torch or flare, not {engine}")
        self.engine = None
        if engine == "flare":
            self.engine, why = flare_engine(self.model, device, self.steps)
            if why:
                print(f"--engine flare: {why}; using the torch engine")
            elif cuda_graph:
                print("--engine flare: Flare replays its own CUDA graphs; --cuda-graph applies only to steps it does not cover")
        # compile: torch.compile the image model ("default", "reduce-overhead" or "max-autotune"). The first pass at
        # each batch size compiles (about 1-1.5 min on a desktop GPU; later runs reuse the on-disk cache in ~10 s),
        # so it pays off only for hundreds of sprites per run. reduce-overhead replays CUDA graphs itself, so it and
        # --cuda-graph are alternatives.
        if compile:
            if compile not in COMPILE_MODES:
                raise ValueError(f"compile mode must be one of {', '.join(COMPILE_MODES)}")
            if cuda_graph:
                raise ValueError("--compile and --cuda-graph are alternatives (compile reduce-overhead replays CUDA graphs itself)")
            self.model = torch.compile(self.model, mode=compile, dynamic=False)
        self.compiled = bool(compile)

    def _forward(self, x, tt, pool, tokens, mask, w, sc):
        with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda"):
            return self.model(x, tt, pool, tokens, mask, w, sc=sc).float()

    def call(self, x, t, condition, guidance, sc=None):
        if self.engine is not None and sc is None:
            return self.engine.call(x, t, condition, guidance)
        tokens, mask, pool = condition
        tt = torch.full((x.shape[0],), t, device=self.device)
        w = torch.full((x.shape[0],), guidance, device=self.device) if self.guided else None
        if not self.cuda_graph:
            return self._forward(x, tt, pool, tokens, mask, w, sc)
        inputs = [x, tt, pool, tokens, mask, w, sc]
        key = tuple(None if v is None else (tuple(v.shape), v.dtype) for v in inputs)
        if key not in self.graphs:
            static = [None if v is None else v.detach().clone().contiguous() for v in inputs]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):     # warm up off the default stream, as capture requires
                for _ in range(2):
                    self._forward(*static)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._forward(*static)
            self.graphs[key] = (graph, static, out)
        graph, static, out = self.graphs[key]
        for dst, src in zip(static, inputs):
            if dst is not None:
                dst.copy_(src)
        graph.replay()
        return out.clone()   # the next replay overwrites `out`; Heun keeps one velocity while computing the next


class OnnxBackend:
    def __init__(self, checkpoint, device):
        import onnxruntime as ort

        requested = "CUDAExecutionProvider" if device.type == "cuda" else "CPUExecutionProvider"
        if requested == "CUDAExecutionProvider":
            try:   # onnxruntime-gpu can use the CUDA/cuDNN libraries that pip installs with torch (ORT >= 1.21)
                ort.preload_dlls()
            except Exception:
                pass
        if requested not in ort.get_available_providers():
            raise RuntimeError(f"{requested} is not available; install the matching ONNX Runtime package")
        self.session = ort.InferenceSession(str(checkpoint), providers=[requested])
        # ONNX Runtime falls back to the CPU without an error when the CUDA provider fails to load (missing CUDA/cuDNN
        # libraries): say so instead of quietly running slow
        if requested == "CUDAExecutionProvider" and "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("the CUDA execution provider failed to load (check the CUDA and cuDNN libraries that "
                               "onnxruntime-gpu needs); use --device cpu to run on the CPU")
        self.inputs = {x.name for x in self.session.get_inputs()}
        # older exports may fix the batch at 1: those run a batch one row at a time
        self.dynamic_batch = not isinstance(self.session.get_inputs()[0].shape[0], int)
        self.guided = "w" in self.inputs
        # The r80-1202 teacher export takes the previous x0 estimate as input `sc`.
        self.self_cond = "sc" in self.inputs
        self.sc_input = self.self_cond   # the student exports have no `sc` input
        if self.self_cond:
            self.steps, self.sampler = teacher_sampling(CONFIG)
        else:
            self.steps, self.sampler = steps_from_path(checkpoint), "euler"
        self.device = torch.device("cpu")

    def call(self, x, t, condition, guidance, sc=None):
        if x.shape[0] > 1 and not self.dynamic_batch:
            return torch.cat([self.call(x[i:i + 1], t, tuple(c[i:i + 1] for c in condition), guidance,
                                        None if sc is None else sc[i:i + 1]) for i in range(x.shape[0])])
        tokens, mask, pool = condition
        b = x.shape[0]
        feed = {
            "x": x.numpy().astype(np.float32),
            "t": np.full((b,), t, np.float32),
            "pool": pool.cpu().numpy().astype(np.float32),
            "tokens": tokens.cpu().numpy().astype(np.float32),
            "mask": mask.cpu().numpy().astype(bool),
        }
        if self.guided:
            feed["w"] = np.full((b,), guidance, np.float32)
        if self.self_cond:
            feed["sc"] = (torch.zeros_like(x) if sc is None else sc).numpy().astype(np.float32)
        return torch.from_numpy(self.session.run(None, feed)[0])


def steps_from_path(path):
    for part in Path(path).parts:
        match = re.search(r"(?:student|guidance)-(\d+)-step", part)
        if match:
            return int(match.group(1))
    return 40


def add_sampling_options(parser):
    parser.add_argument("--steps", type=int, help="default: the checkpoint's own; BNS and fitted need 11 or 9")
    parser.add_argument("--sampler", choices=SAMPLERS,
                        help="default: the checkpoint's own; bns is for Regular CFG 4, fireflow is experimental")
    parser.add_argument("--scheduler", choices=SCHEDULERS, default="uniform",
                        help="time grid (default: uniform); fitted requires Regular CFG 4 and --sampler euler or bns")


def uses_profile(sampler, scheduler):
    if scheduler not in SCHEDULERS:
        raise ValueError(f"scheduler must be one of {', '.join(SCHEDULERS)}")
    return sampler == "bns" or scheduler == "fitted"


@lru_cache(maxsize=None, typed=True)
def regular_profile(steps, sampler, scheduler, device="cpu"):
    """Resolve an exact fixed grid and its own BNS rows once per device, never interpolate."""
    if sampler not in ("euler", "bns"):
        raise ValueError("--scheduler fitted requires --sampler euler or bns (not the Regular Heun default)")
    if type(steps) is not int or steps not in REGULAR_CALLS:
        raise ValueError("BNS and fitted require --steps 11 or 9 (19 or 15 model calls)")
    try:
        profile = load_config("regular_sampling.json")[str(steps)][scheduler]
        times = profile["timesteps"]
        rows = profile["rows"] if sampler == "bns" else []
    except (KeyError, TypeError, ValueError, OSError) as e:
        raise ValueError(f"No usable {steps}-step {sampler}/{scheduler} profile in regular_sampling.json") from e
    if (not isinstance(times, list) or len(times) != steps + 1
            or any(type(t) not in (int, float) or not 0 <= t <= 1 for t in times)
            or times[0] != 1 or times[-1] != 0 or not (np.diff(np.asarray(times, dtype=np.float32)) < 0).all()
            or steps + sum(t <= 0.75 + 1e-5 for t in times[:-1]) != REGULAR_CALLS[steps]
            or (scheduler == "uniform" and times != torch.linspace(1, 0, steps + 1, dtype=torch.float32).tolist())):
        raise ValueError(f"Invalid {steps}-step {scheduler} timesteps in regular_sampling.json")
    if sampler == "bns":
        if not isinstance(rows, list) or len(rows) != steps - 1:
            raise ValueError("BNS requires one coefficient row per nonterminal step")
        for i, row in enumerate(rows):
            if (not isinstance(row, list) or len(row) != i + 2
                    or any(type(c) not in (int, float) or not abs(c) <= float(np.finfo(np.float32).max) for c in row)):
                raise ValueError(f"Invalid BNS row {i} in regular_sampling.json")
    return tuple(times), tuple(torch.tensor(row, device=device, dtype=torch.float32) for row in rows)


def check_regular_checkpoint(checkpoint):
    if checkpoint is None or file_sha256(checkpoint) != REGULAR_SHA256:
        raise ValueError("BNS and fitted require the unmodified Regular pytorch/d62-1224/teacher.safetensors")


def validate_sampling(checkpoint, steps, sampler, scheduler, guidance, text_encoder, text_encoder_dtype=None,
                      engine=None, lora=None, palette=None, init=None, reference=None, tileset=None,
                      cuda_graph=False, compile=None, control=None):
    """Reject incompatible profiles before loading models or creating output files."""
    if not uses_profile(sampler, scheduler):
        return
    regular_profile(steps, sampler, scheduler)
    if guidance != 4.0:
        raise ValueError("BNS and fitted require --guidance 4")
    encoder = DEFAULT_TEXT_ENCODER if text_encoder is None else text_encoder
    if (encoder != "prism-60m" or text_encoder_dtype is not None
            or TEXT_ENCODERS["prism-60m"][1] != "6a290b0490f7b3dfd824d860019b177c57fa646a"):
        raise ValueError("BNS and fitted require --text-encoder prism-60m with its default dtype")
    if any(x is not None for x in (lora, palette, init, reference, tileset, control)):
        raise ValueError("BNS and fitted require plain text to image (no LoRA, palette, init, reference, tileset or ControlNet)")
    if cuda_graph or compile:
        raise ValueError("BNS and fitted require eager torch without --cuda-graph or --compile")
    if (checkpoint is None or str(checkpoint) == solstice_hub.DEFAULT_CHECKPOINT
            or pick_engine(checkpoint, engine) != "torch"):
        raise ValueError("BNS and fitted require pytorch/d62-1224/teacher.safetensors with --engine torch")
    check_regular_checkpoint(solstice_hub.checkpoint(checkpoint))


def resolve_sampling(backend, steps, sampler, scheduler, settings=None):
    steps = backend.steps if steps is None else steps
    sampler = backend.sampler if sampler is None else sampler
    if steps < 1:
        raise ValueError("steps must be positive")
    if sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {', '.join(SAMPLERS)}")
    if settings is not None:
        settings.update(steps=steps, sampler=sampler, scheduler=scheduler)
        if getattr(backend, "size", 32) != 32:
            settings["size"] = (backend.size, backend.size)
    return steps, sampler


@torch.inference_mode()
def sample(backend, condition, uncondition, steps, guidance, seed, sampler="euler", batch=1, palette=None,
           init=None, strength=1.0, reference=None, reference_until=1.0, seeds=None, source_condition=None,
           scheduler="uniform"):
    """Integrate from t = 1 to 0 on a uniform (default) or fitted grid. Returns x [batch, 4, 32, 32].

    batch > 1 draws that many sprites of the same prompt in one pass; row i starts from the noise of seed + i, so it
    is the batch-1 sprite for that seed up to rounding (batched bf16 kernels can flip a few pixels).

    Several prompts in one pass: condition with `batch` rows (TextEncoder.encode_many, one row per sprite) and
    seeds, a list of `batch` seeds. Row i is then the batch-1 sprite of its own prompt and seed, up to the same
    rounding. A condition with one row is shared by every row, as before; uncondition may have one row or `batch`.

    euler: one evaluation per step. heun: two per step (the second at the Euler predictor's
    endpoint), except the last step, which is an Euler step to t = 0; 2 * steps - 1 evaluations.
    fireflow: one initial evaluation and one midpoint per step, including the last (steps + 1).
    bns: Regular only, one evaluation per step, fixed-grid coefficients and a final Euler step.
    For bns or fitted, supply unmodified Prism 60M conditioning as in generate().
    Teachers get classifier-free guidance on t <= 0.75. A self-conditioning model gets the previous
    evaluation's x0 estimate (x - t * v).clamp(-1, 1) from the guided velocity, zeros at the first;
    within a Heun step the second evaluation sees the first one's estimate.

    palette: a palette.PaletteHook (palette lock or colour guidance) or None. Every evaluation's guided x0 estimate
    goes through the hook and the velocity is recomputed from the edited estimate, v = (x - x0') / t (the self-
    conditioning input is the edited estimate); the result is finished by the hook (lock: every opaque pixel snapped
    to the palette). None leaves sampling unchanged.

    Image to image (SDEdit): with init [1 or batch, 4, 32, 32] in [-1, 1] (init_from_image) and strength s < 1,
    sampling starts at t = s from x = (1 - s) * init + s * noise and takes round(steps * s) steps on the same grid
    spacing down to 0, so s = 1 is a plain text-to-image run and a small s stays close to the init. reference (same
    shape) is fed to a self-conditioning model as its `sc` input instead of its own estimate while
    t >= reference_until: the picture becomes a hint the model refines (a doodle or sketch). Distilled
    students (PyTorch, backend.sc_input) take it the same way and get zeros there afterwards, as in distillation.
    With source_condition, invert init from 0 to strength under the source prompt (guidance 1) instead of
    adding random noise. Return on the same grid with the target condition and fresh solver and self-conditioning
    state. Seeds have no effect; palette and reference apply only on the return leg.
    """
    if sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {', '.join(SAMPLERS)}")
    if steps < 1:
        raise ValueError("steps must be positive")
    if uses_profile(sampler, scheduler):
        if (backend.guided or not backend.self_cond or guidance != 4.0 or init is not None or reference is not None
                or getattr(backend, "cuda_graph", False) or getattr(backend, "compiled", False)
                or source_condition is not None or palette is not None or getattr(backend, "engine", None) is not None):
            raise ValueError("BNS and fitted require plain Regular torch text to image at CFG 4")
        check_regular_checkpoint(getattr(backend, "profile_checkpoint", None))
        schedule, bns_rows = regular_profile(steps, sampler, scheduler, backend.device)
    else:
        schedule, bns_rows = None, ()
    if seeds is not None and len(seeds) != batch:
        raise ValueError("seeds needs one seed per row")
    size = getattr(backend, "size", 32)
    if size != 32 and (reference is not None or init is not None and init.shape[-1] != size):
        raise ValueError(f"a {size}x{size} model takes no reference picture, and an init picture of its own size only")

    def rows(c):
        if c.shape[0] == batch:
            return c
        if c.shape[0] != 1:
            raise ValueError(f"a condition has {c.shape[0]} rows for a batch of {batch}")
        return c.expand(batch, *c.shape[1:])

    condition = tuple(rows(c) for c in condition)
    uncondition = tuple(rows(c) for c in uncondition)
    if source_condition is not None and init is None:
        raise ValueError("source_condition needs an init image")
    if init is not None and (strength < 1.0 or source_condition is not None):
        if not 0.0 < strength <= 1.0:
            raise ValueError("strength must be in (0, 1]")
        init = init.to(backend.device, torch.get_default_dtype()).expand(batch, -1, -1, -1)
        steps = max(1, round(steps * strength))
        schedule = torch.linspace(strength, 0, steps + 1).tolist()
    elif schedule is None:
        schedule = torch.linspace(1, 0, steps + 1).tolist()
    if reference is not None:
        if not getattr(backend, "sc_input", backend.self_cond):
            raise ValueError("a reference picture needs a model with a self-conditioning input (a .safetensors "
                             "Regular or Turbo model, or the Regular ONNX export)")
        reference = reference.to(backend.device, torch.get_default_dtype()).expand(batch, -1, -1, -1)
    if source_condition is not None:
        source_condition = tuple(rows(c) for c in source_condition)
        x = _integrate(backend, init, schedule[::-1], sampler, source_condition, uncondition, 1.0)
    else:
        noise = []
        for i in range(batch):
            generator = torch.Generator(device=backend.device).manual_seed(seed + i if seeds is None else seeds[i])
            noise.append(torch.randn((1, 4, size, size), generator=generator, device=backend.device))
        x = torch.cat(noise)
        if init is not None and strength < 1.0:
            x = (1 - strength) * init + strength * x
    if (getattr(backend, "engine", None) is not None and backend.guided and sampler == "euler" and palette is None
            and reference is None):
        # Flare: the whole Euler loop of a guidance-distilled model in one CUDA graph replay (text to image and image
        # to image alike: the schedule is passed as is)
        tokens, mask, pool = condition
        return backend.engine.sample(x, tokens, mask, pool, guidance, times=schedule)
    x = _integrate(backend, x, schedule, sampler, condition, uncondition, guidance, palette, reference,
                   reference_until, bns_rows)
    return x if palette is None else palette.finish(x)


def _integrate(backend, x, schedule, sampler, condition, uncondition, guidance, palette=None, reference=None,
               reference_until=1.0, bns_rows=()):
    """One leg, in either direction. No velocity or self-conditioning history crosses the turnaround."""
    state = {"sc": None}  # self-conditioning input: the previous evaluation's x0 estimate

    def velocity(x, t):
        sc = reference if reference is not None and t >= reference_until - 1e-6 else state["sc"]
        conditional = backend.call(x, t, condition, guidance, sc)
        if backend.guided or guidance == 1.0 or t > 0.75 + 1e-5:
            v = conditional
        else:
            unconditional = backend.call(x, t, uncondition, guidance, sc)
            v = unconditional + guidance * (conditional - unconditional)
        if palette is not None and t > 0:   # the edited x0 estimate gives the velocity (and the next sc input)
            v = (x - palette(x - t * v, t)) / t
        if backend.self_cond:
            state["sc"] = (x - t * v).clamp(-1, 1)
        return v

    if sampler == "bns":
        # Shaul et al., Eq. 11: absolute coefficients on the initial noise and guided velocities,
        # not increments on the current state. Self-conditioning still sees each unmixed velocity.
        if len(bns_rows) != len(schedule) - 2:
            raise ValueError("BNS needs coefficients matching the grid")
        history = [x]
        for i, row in enumerate(bns_rows):
            history.append(velocity(x, schedule[i]))
            x = row[0] * history[0]
            for j in range(1, len(history)):
                x = x + row[j] * history[j]
        t = schedule[-2]
        return x + (schedule[-1] - t) * velocity(x, t)

    # Deng et al., FireFlow (arXiv:2412.07517): after the first step the previous midpoint velocity
    # predicts the next midpoint. Only the newly evaluated midpoint advances the full step.
    midpoint = None
    for i, (t0, t1) in enumerate(zip(schedule, schedule[1:])):
        dt = t1 - t0
        if sampler == "fireflow":
            predictor = velocity(x, t0) if midpoint is None else midpoint
            midpoint = velocity(x + (dt / 2) * predictor, t0 + dt / 2)
            v = midpoint
        else:
            v = velocity(x, t0)
            if sampler == "heun" and i < len(schedule) - 2:
                v = 0.5 * (v + velocity(x + dt * v, t1))
        x = x + dt * v
    return x


euler_sample = sample  # the previous name


def init_from_image(image, cells=28, alpha_cut=0.5):
    """Any picture -> x [1, 4, 32, 32] on the sprite grid, for sample(init=..., reference=...).

    A picture up to 32x32 is used pixel for pixel, centred. A larger one is cropped to its visible part and
    box-averaged so its long side spans `cells` pixels (default 28, a margin like the training sprites), centred:
    colour is the alpha-weighted mean of each cell, and a cell is opaque when more than alpha_cut of it is covered.
    Cut the subject out first (transparent background); an opaque picture becomes a filled rectangle."""
    image = image.convert("RGBA")
    big = max(image.size) > 32
    box = image.getbbox()
    if big and box:
        image = image.crop(box)
    t = torch.from_numpy(np.asarray(image, np.float32) / 255).permute(2, 0, 1)
    if big:
        k = cells / max(image.size)
        h, w = max(1, round(image.height * k)), max(1, round(image.width * k))
        premultiplied = torch.cat([t[:3] * t[3:], t[3:]])[None]
        small = torch.nn.functional.interpolate(premultiplied, size=(h, w), mode="area")[0]
        cover = small[3]
        rgb = torch.where(cover > 0, small[:3] / cover.clamp(min=1e-6), torch.zeros_like(small[:3]))
    else:
        h, w = image.height, image.width
        rgb, cover = t[:3], t[3]
    opaque = (cover > alpha_cut).float()
    x = torch.zeros(4, 32, 32)
    x[3] = -1
    y0, x0 = (32 - h) // 2, (32 - w) // 2
    x[:3, y0:y0 + h, x0:x0 + w] = (rgb * 2 - 1) * opaque
    x[3, y0:y0 + h, x0:x0 + w] = opaque * 2 - 1
    return x[None]


def to_images(x):
    """x [B, 4, 32, 32] -> B PIL RGBA images (alpha is binary: opaque where channel 3 > 0)."""
    x = x.float().clamp(-1, 1).cpu()
    rgb = ((x[:, :3] + 1) * 127.5).round().clamp(0, 255)
    opaque = x[:, 3] > 0
    alpha = opaque.float() * 255
    rgba = torch.cat([rgb * opaque[:, None], alpha[:, None]], 1)
    return [Image.fromarray(a, "RGBA") for a in rgba.permute(0, 2, 3, 1).to(torch.uint8).numpy()]


def to_image(x):
    return to_images(x[:1])[0]


def generate(prompt, checkpoint=None, seed=0, steps=None, guidance=4.0, device="auto", text_encoder=None,
             sampler=None, lora=None, lora_strength=1.0, text_encoder_dtype=None, batch=1, cuda_graph=False,
             palette=None, init_image=None, strength=1.0, reference_image=None, reference_until=0.5, engine=None,
             compile=None, settings=None, source_prompt=None, scheduler="uniform", control=None, head=None,
             size64=None):
    """Return a 32x32 PIL RGBA image, or a list of `batch` images (seeds seed, seed + 1, ...) when batch > 1.
    Checkpoint may be .safetensors or .onnx; None is Turbo 20-step. Released checkpoints that are not on this computer
    are downloaded on first use (solstice_hub.checkpoint).

    text_encoder: "prism-60m" (default), "prism-140m", "t5gemma", the fp8 encoders "t5gemma-fp8", "prism-60m-fp8",
    "prism-140m-fp8", or a repo id / folder of either kind.
    text_encoder_dtype: T5Gemma "bf16" (default on CUDA), "fp8" (CUDA, half the encoder memory) or "fp32" (default
    on CPU); Prism "fp32" (default) or "bf16".
    cuda_graph: replay the image model from CUDA graphs (Safetensors on CUDA only; same output, much faster at small
    batches).
    engine: None (default) picks from the file: "torch" (PyTorch) for .safetensors, "onnx" (ONNX Runtime) for .onnx.
    "flare" samples a .safetensors file with Solstice 62M Flare when it is installed and covers the model and card
    (Turbo and Guidance models, NVIDIA Blackwell and newer, Linux; a few pixels differ from torch), otherwise it says
    why and uses torch. An engine that cannot run the file type (onnx with .safetensors, torch or flare with .onnx)
    is an error. See pick_engine() and flare_engine().
    compile: torch.compile the image model ("default", "reduce-overhead" or "max-autotune"; torch engine). The first
    pass at each batch size compiles, which takes a minute or more, so it pays off only for hundreds of sprites in one
    process: use it with generate_many(). Not with cuda_graph.
    palette: a palette.PaletteHook (see palette.py and make_palette), e.g. make_palette("pico8"); None (default) samples
    as before.

    steps and sampler default to the checkpoint's own: 30 Heun steps for the
    r80-1202 teacher, Euler at the distilled step count for students, 40 Euler for s80-1201 teachers.
    sampler="bns" or scheduler="fitted" require the original d62-1224 teacher, Prism 60M, guidance 4,
    steps=11 or 9 and plain text to image. Fitted grids support Euler and BNS. Default scheduler: uniform.

    init_image (a PIL image or path) with strength < 1: image to image from that picture put on the sprite grid
    (init_from_image), starting at t = strength. reference_image: a picture fed as the self-conditioning input while
    t >= reference_until (Safetensors models and the Regular ONNX export). With source_prompt and init_image,
    invert the picture under source_prompt and resample under prompt, even at strength 1. See sample().

    control: a ControlNet and what it reads, from solstice_control.make_control: an inpaint net with a sprite and the area to
    redraw, a net that follows a sprite's edges, depth, parts, scribble or pose, or a palette net (.safetensors with the
    torch engine). Or a list of them, to use several at once.

    head: draw a native 16x16 sprite with a head around the Regular model instead: "16px", "16px-atlas" or a head file
    (solstice_head.py). None (default) draws 32x32 as before.

    size64: draw a 64x64 sprite with the experimental 64 px model instead: "direct" (straight at 64x64) or "hires" (from the
    Regular model's 32x32 sprite); see solstice_64.py. checkpoint is then None or a 64 px model of your own.

    settings: a dict to receive the steps, sampler and scheduler actually used (defaults filled in), e.g.
    for a1111_parameters().
    """
    if head is not None:
        import solstice_head
        solstice_head.check_options(sampler, scheduler, engine, palette=palette, init_image=init_image,
                                    reference_image=reference_image, source_prompt=source_prompt, control=control,
                                    cuda_graph=cuda_graph, compile=compile)
        images = [x[3] for x in solstice_head.iter_generate(
            [prompt], checkpoint, head, seed, batch, steps, guidance, device, text_encoder, text_encoder_dtype, lora,
            lora_strength, settings)]
        return images if batch > 1 else images[0]
    if size64 is not None:
        import solstice_64
        solstice_64.check_options(size64, sampler, scheduler, engine, palette=palette, init_image=init_image,
                                  reference_image=reference_image, source_prompt=source_prompt, control=control, lora=lora,
                                  cuda_graph=cuda_graph, compile=compile)
        images = [x[3] for x in solstice_64.iter_generate(
            [prompt], checkpoint, size64, seed, batch, steps, guidance, device, text_encoder, text_encoder_dtype, settings)]
        return images if batch > 1 else images[0]
    if source_prompt is not None and init_image is None:
        raise ValueError("source_prompt needs init_image")
    validate_sampling(checkpoint, steps, sampler, scheduler, guidance, text_encoder, text_encoder_dtype,
                      engine, lora, palette, init_image, reference_image, cuda_graph=cuda_graph, compile=compile, control=control)
    device = resolve_device(device)
    backend = make_backend(checkpoint, device, lora, lora_strength, cuda_graph, engine, compile)
    palette = attach_control(backend, control, palette)
    steps, sampler = resolve_sampling(backend, steps, sampler, scheduler, settings)
    if batch < 1:
        raise ValueError("batch must be positive")
    encoder = TextEncoder(text_encoder or DEFAULT_TEXT_ENCODER, device, text_encoder_dtype)
    condition, uncondition = encoder.encode(prompt)
    source_condition = None
    if source_prompt is not None:
        source_condition = condition if source_prompt == prompt else encoder.encode(source_prompt)[0]
    del encoder
    if init_image is None and reference_image is None:
        result = sample(backend, condition, uncondition, steps, guidance, seed, sampler, batch, palette,
                        scheduler=scheduler)
    else:
        def grid(image):
            if image is None:
                return None
            return init_from_image(image if isinstance(image, Image.Image) else Image.open(image))
        result = sample(backend, condition, uncondition, steps, guidance, seed, sampler, batch,
                        palette=palette, init=grid(init_image), strength=strength if init_image is not None else 1.0,
                        reference=grid(reference_image), reference_until=reference_until, source_condition=source_condition)
    images = to_images(result)
    return images if batch > 1 else images[0]


def attach_control(backend, control, palette=None):
    """Put a ControlNet (solstice_control.make_control, a list of them, or None) on a backend -> the hook for
    sample(palette=...)."""
    if not control:
        return palette
    if getattr(backend, "size", 32) != 32:
        raise ValueError("ControlNets draw 32x32 sprites only")
    import solstice_control
    return solstice_control.attach(backend, control, palette)


def make_backend(checkpoint, device, lora=None, lora_strength=1.0, cuda_graph=False, engine=None, compile=None):
    """The backend generate() and generate_many() sample with: ONNX Runtime for .onnx, else PyTorch (with Flare,
    CUDA graphs or torch.compile when asked)."""
    checkpoint = solstice_hub.checkpoint(checkpoint)
    engine = pick_engine(checkpoint, engine)
    if engine == "onnx":
        if lora:
            raise ValueError("LoRAs apply to .safetensors checkpoints, not ONNX exports")
        if cuda_graph:
            raise ValueError("--cuda-graph is a torch-engine option; it does not apply to ONNX exports")
        if compile:
            raise ValueError("--compile is a torch-engine option; it does not apply to ONNX exports")
        return OnnxBackend(checkpoint, device)
    return TorchBackend(checkpoint, device, lora, lora_strength, cuda_graph, engine, compile)


def iter_generate_many(prompts, checkpoint=None, seed=0, per_prompt=1, pack=32, steps=None, guidance=4.0, device="auto",
                       text_encoder=None, sampler=None, lora=None, lora_strength=1.0, text_encoder_dtype=None,
                       cuda_graph=False, palette=None, engine=None, compile=None, settings=None, scheduler="uniform",
                       control=None, head=None, size64=None):
    """Many prompts, drawn `pack` sprites per pass: yields (index, prompt, seed, image) in prompt order, a pass at
    a time. Each prompt gets `per_prompt` sprites, seeds seed..seed+per_prompt-1, and each sprite is the one
    generate(prompt, seed=s) draws, up to batched rounding (a few pixels in bf16). The model and text encoder load
    once; prompts are encoded a pass at a time. With CUDA graphs, compile or Flare the last pass is padded to
    `pack` rows, so every pass has one shape (no extra capture or compile). settings: a dict to receive the steps
    and sampling options actually used, filled before the first sprite is yielded. control, head and size64: as in
    generate(), one for all sprites (a head and the 64 px model draw one sprite at a time)."""
    prompts = [p for p in prompts]
    if not prompts:
        return
    if pack < 1 or per_prompt < 1:
        raise ValueError("pack and per_prompt must be positive")
    if head is not None:
        import solstice_head
        solstice_head.check_options(sampler, scheduler, engine, palette=palette, control=control, cuda_graph=cuda_graph,
                                    compile=compile)
        yield from solstice_head.iter_generate(prompts, checkpoint, head, seed, per_prompt, steps, guidance, device,
                                               text_encoder, text_encoder_dtype, lora, lora_strength, settings)
        return
    if size64 is not None:
        import solstice_64
        solstice_64.check_options(size64, sampler, scheduler, engine, palette=palette, control=control, lora=lora,
                                  cuda_graph=cuda_graph, compile=compile)
        yield from solstice_64.iter_generate(prompts, checkpoint, size64, seed, per_prompt, steps, guidance, device,
                                             text_encoder, text_encoder_dtype, settings)
        return
    validate_sampling(checkpoint, steps, sampler, scheduler, guidance, text_encoder, text_encoder_dtype,
                      engine, lora, palette, cuda_graph=cuda_graph, compile=compile, control=control)
    device = resolve_device(device)
    backend = make_backend(checkpoint, device, lora, lora_strength, cuda_graph, engine, compile)
    palette = attach_control(backend, control, palette)
    steps, sampler = resolve_sampling(backend, steps, sampler, scheduler, settings)
    encoder = TextEncoder(text_encoder or DEFAULT_TEXT_ENCODER, device, text_encoder_dtype)
    jobs = [(i, p, seed + k) for i, p in enumerate(prompts) for k in range(per_prompt)]
    static = cuda_graph or compile or getattr(backend, "engine", None) is not None
    for start in range(0, len(jobs), pack):
        chunk = jobs[start:start + pack]
        rows = chunk + [chunk[-1]] * (pack - len(chunk)) if static and len(jobs) > pack else chunk
        unique = list(dict.fromkeys(p for _, p, _ in rows))
        cond, uncond = encoder.encode_many(unique)
        where = torch.tensor([unique.index(p) for _, p, _ in rows], device=cond[0].device)
        cond = tuple(c.index_select(0, where.to(c.device)) for c in cond)
        x = sample(backend, cond, uncond, steps, guidance, seed, sampler, len(rows), palette,
                   seeds=[s for _, _, s in rows], scheduler=scheduler)
        for (i, p, s), image in zip(chunk, to_images(x[:len(chunk)])):
            yield i, p, s, image


def generate_many(prompts, checkpoint=None, **kwargs):
    """List of (index, prompt, seed, image) for many prompts; see iter_generate_many for the options."""
    return list(iter_generate_many(prompts, checkpoint, **kwargs))


def read_prompts(path):
    """One prompt per line; blank lines and lines starting with # are skipped."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def _slug(text, n=40):
    """File-name words from a prompt: lowercase, dashes, cut at a whole word within n characters."""
    words = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if len(words) > n:
        words = words[:n + 1].rsplit("-", 1)[0] if "-" in words[:n + 1] else words[:n]
    return words or "sprite"


def make_palette(spec, mode="lock", strength=None, start=None, max_colors=0, outline=0.0, dither=0.0, match="auto"):
    """A palette.PaletteHook from a preset name or hex list, with each mode's defaults for strength and start."""
    import palette as P
    defaults = P.DEFAULTS[mode]
    return P.PaletteHook(P.parse_palette(spec), mode, defaults[0] if strength is None else strength,
                         defaults[1] if start is None else start, max_colors, outline, dither, match)


# ---------------------------------------------------------------- A1111 / Forge "parameters" PNG metadata
#
# Every PNG generate.py saves carries the text chunk AUTOMATIC1111 and Forge write and read back in PNG Info, and
# that Civitai reads to link an uploaded image to its model and LoRA files:
#
#     <prompt> <lora:name:strength>
#     Steps: 20, Sampler: Euler, CFG scale: 4.0, Seed: 0, Size: 32x32, Model hash: 0123456789, Model: ...,
#     Lora hashes: "name: 0123456789", Text encoder: prism-60m, Version: solstice-62m d62-1224
#
# (one details line). Hashes are AutoV2: the first 10 hex characters of the SHA-256 of the whole file, the short
# hash A1111 shows for checkpoints and one of the hashes Civitai stores for every uploaded file. Civitai only reads
# the chunk when it has `Steps:`, and only links a model when both `Model` and `Model hash` are present. Names are
# file names (with the release folder), never paths.

A1111_SAMPLERS = {"euler": "Euler", "heun": "Heun", "fireflow": "FireFlow", "bns": "BNS"}
HASH_CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "solstice-62m" / "file-hashes.json"
_RELEASE_DIR = re.compile(r"^[a-z]+\d+-\d{4}")   # d62-1224, l62-1204, s80-1201-100k, ...
_LORA_TAG_NAME = re.compile(r"^[a-zA-Z0-9_.-]+$")  # what Civitai's <lora:name:weight> pattern accepts
_HASH_MEMO = {}   # (absolute path, size, mtime_ns) -> SHA-256, for this process


class ControlOption(argparse.Action):
    """Collects --control and its options in args.control_given, in the order of the command line."""

    def __call__(self, parser, args, value, option=None):
        args.control_given = [*(getattr(args, "control_given", None) or []), (self.dest, True if self.nargs == 0 else value)]


def control_from_args(args):
    """The ControlNets of --control, a list, or None. The options after a --control belong to it; with a single one, they may
    also come before it."""
    given = getattr(args, "control_given", None) or []
    nets = [value for name, value in given if name == "control"]
    if not nets:
        if given:
            raise ValueError("the --control-... options need --control")
        return None
    if len(nets) > 1 and given[0][0] != "control":
        raise ValueError("with more than one --control, put each net's options after its own --control")
    options = [{} for _ in nets]
    n = -1
    for name, value in given:
        if name == "control":
            n += 1
        elif name in options[max(n, 0)]:
            raise ValueError(f"--{name.replace('_', '-')} is given twice for {nets[max(n, 0)]}: put each net's options after its own --control")
        else:
            options[max(n, 0)][name] = value
    import solstice_control
    return solstice_control.settle([solstice_control.make_control(net, **{k.removeprefix("control_"): v for k, v in more.items()})
                                    for net, more in zip(nets, options)])


def file_sha256(path, cache=HASH_CACHE):
    """SHA-256 (hex) of a whole file, cached by absolute path, size and modification time so each file is read
    once. cache=None skips the cache. The cache is a local JSON file; nothing from it goes into images."""
    path = Path(path)
    st = path.stat()
    key = str(path.resolve())
    memo = (key, st.st_size, st.st_mtime_ns)
    if memo in _HASH_MEMO:
        return _HASH_MEMO[memo]
    entries = {}
    if cache is not None:
        try:
            entries = json.loads(Path(cache).read_text())
        except (OSError, ValueError):
            entries = {}
        hit = entries.get(key)
        if isinstance(hit, dict) and hit.get("size") == st.st_size and hit.get("mtime_ns") == st.st_mtime_ns:
            _HASH_MEMO[memo] = hit["sha256"]
            return hit["sha256"]
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    sha = digest.hexdigest()
    _HASH_MEMO[memo] = sha
    if cache is not None:
        entries[key] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha}
        try:
            cache = Path(cache)
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(entries, indent=1))
            os.replace(tmp, cache)
        except OSError:
            pass   # a read-only cache folder only costs a re-hash next time
    return sha


def autov2(path, cache=HASH_CACHE):
    """Civitai's AutoV2 hash (A1111's short checkpoint hash): the first 10 hex characters of the file's SHA-256."""
    return file_sha256(path, cache)[:10]


def _try_autov2(path, cache):
    """AutoV2, or None when the file cannot be read (a stand-in path, a removed file): the image is still saved."""
    try:
        return autov2(path, cache)
    except OSError:
        return None


def _safe_name(text):
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", text).strip("_") or "model"


def model_name(path):
    """A display name from the file name and its release folder, never the path: pytorch/d62-1224/teacher.safetensors
    -> d62-1224-teacher, onnx/d62-1224/student-20-step/bf16w.onnx -> d62-1224-student-20-step-bf16w. A file
    outside a release folder is named by its stem."""
    path = Path(path)
    parts = list(path.parent.parts)
    for i in range(len(parts) - 1, -1, -1):
        if _RELEASE_DIR.match(parts[i]) and len(parts) - i <= 3:
            return _safe_name("-".join(parts[i:] + [path.stem]))
    return _safe_name(path.stem)


def release_of(path):
    """The release folder a file sits in (d62-1224), or None."""
    return next((p for p in reversed(Path(path).parent.parts) if _RELEASE_DIR.match(p)), None)


def text_encoder_name(name):
    """The --text-encoder alias, or the last part of a repo id / folder (no local paths)."""
    name = str(name or "t5gemma")
    if name in TEXT_ENCODERS:
        return name
    if name == TEXT_ENCODER:
        return "t5gemma"
    return _safe_name(name.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1])


def a1111_quote(value):
    """A1111's quote(): JSON-quote a value holding a comma, colon, quote or newline."""
    value = str(value)
    return json.dumps(value, ensure_ascii=False) if re.search(r'[,\n:"]', value) else value


def a1111_parameters(prompt, *, steps, sampler, guidance, seed, checkpoint=None, loras=(), size=(32, 32),
                     negative=None, denoise=None, text_encoder=None, extra=None, hash_cache=HASH_CACHE):
    """The A1111 infotext for one image. loras: (path, strength) pairs; extra: more (key, value) details.

    LoRAs go into `Lora hashes` (name: AutoV2), which is what Civitai links by, and as <lora:name:strength> tags at
    the end of the prompt line, as A1111 writes them; Civitai's parser takes the strengths from those tags (a
    negative strength gets no tag, since its pattern cannot express one)."""
    sampler_name = A1111_SAMPLERS.get(str(sampler).lower(), str(sampler).title())
    prompt = " ".join(str(prompt).split())
    tags, lora_hashes = [], []
    for path, strength in loras:
        name = _safe_name(Path(path).stem)
        digest = _try_autov2(path, hash_cache)
        if digest:
            lora_hashes.append(f"{name.replace(':', '').replace(',', '')}: {digest}")
        if strength is not None and strength >= 0 and _LORA_TAG_NAME.match(name):
            tags.append(f"<lora:{name}:{strength:g}>")
    details = [("Steps", int(steps)), ("Sampler", sampler_name), ("CFG scale", str(float(guidance))),
               ("Seed", int(seed)), ("Size", f"{size[0]}x{size[1]}")]
    if checkpoint is not None:
        digest = _try_autov2(checkpoint, hash_cache)
        details += ([("Model hash", digest)] if digest else []) + [("Model", model_name(checkpoint))]
    if denoise is not None:
        details.append(("Denoising strength", str(float(denoise))))
    if lora_hashes:
        details.append(("Lora hashes", ", ".join(lora_hashes)))
    if text_encoder is not None:
        details.append(("Text encoder", text_encoder_name(text_encoder)))
    details += list(extra or ())
    release = release_of(checkpoint) if checkpoint is not None else None
    details.append(("Version", f"solstice-62m {release}" if release else "solstice-62m"))
    lines = [" ".join([prompt] + tags)]
    if negative:
        lines.append(f"Negative prompt: {' '.join(str(negative).split())}")
    lines.append(", ".join(f"{k}: {a1111_quote(v)}" for k, v in details))
    return "\n".join(lines)


def parse_a1111_parameters(text):
    """Infotext -> {"prompt", "negative_prompt", details...}; nested `Lora hashes` come back as a dict. A small
    reader in the style of A1111's parse_generation_parameters, for tests and checks."""
    lines = text.strip().split("\n")
    details_line = lines.pop() if lines and lines[-1].startswith("Steps: ") else ""
    prompt, negative, in_negative = [], [], False
    for line in lines:
        if line.startswith("Negative prompt:"):
            in_negative, line = True, line[len("Negative prompt:"):].strip()
        (negative if in_negative else prompt).append(line)
    out = {"prompt": "\n".join(prompt), "negative_prompt": "\n".join(negative)}
    for key, value in re.findall(r'\s*(\w[\w \-/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)', details_line):
        value = value.strip()
        if value.startswith('"'):
            value = json.loads(value)
        if key.strip() == "Lora hashes":
            value = dict(item.split(": ", 1) for item in value.split(", ") if ": " in item)
        out[key.strip()] = value
    return out


def save_image(image, path, parameters=None):
    """Save a PIL image; a .png gets `parameters` as its A1111 text chunk (tEXt, or iTXt for non-Latin-1 text, as
    Pillow and A1111 write it), keeping any text the image already carries. Other formats are saved as before."""
    path = Path(path)
    if parameters is None or path.suffix.lower() != ".png":
        image.save(path)
        return
    from PIL.PngImagePlugin import PngInfo
    info = PngInfo()
    for key, value in (getattr(image, "text", None) or {}).items():
        if key != "parameters":
            info.add_text(key, value)
    info.add_text("parameters", parameters)
    image.save(path, pnginfo=info)


def cli_parameters(args, settings, prompt, seed, extra=()):
    """The A1111 infotext for one sprite of a generate.py run, or None with --no-metadata."""
    if getattr(args, "no_metadata", False):
        return None
    extra = list(extra)
    if settings.get("scheduler") == "fitted" or settings["sampler"] == "bns":
        extra.append(("Scheduler", settings["scheduler"]))
    if getattr(args, "source_prompt", None) is not None:
        extra.append(("Source prompt", args.source_prompt))
    if getattr(args, "palette", None):
        extra.append(("Palette", f"{args.palette} ({args.palette_mode})"))
    if getattr(args, "control_spec", None):
        extra.append(("ControlNet", " + ".join(
            f"{'all-in-one ' if c.union else ''}{c.kind} {c.strength:g}" + (f" ({c.start:g} to {c.end:g})" if (c.start, c.end) != (0, 1) else "") for c in args.control_spec)))
    head = getattr(args, "head", None)
    if head:
        extra.append(("Head", head if head in args.head_names else Path(head).stem))
    if getattr(args, "size64", None):
        extra.append(("64 px", args.size64))
    return a1111_parameters(
        prompt, steps=settings["steps"], sampler=settings["sampler"], guidance=args.guidance, seed=seed,
        checkpoint=args.checkpoint, loras=[(args.lora, args.lora_strength)] if args.lora else [],
        denoise=args.strength if getattr(args, "init_image", None) else None,
        text_encoder=args.text_encoder, extra=extra, size=(16, 16) if head else settings.get("size", (32, 32)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default=solstice_hub.DEFAULT_CHECKPOINT,
                        help=".safetensors (fp32, bf16 or weight-only fp8) or .onnx model: your own file, or a path in "
                             # (not %(default)s: parse_intermixed_args hides a positional's default while --help prints)
                             f"the model repository, downloaded on first use (default: {solstice_hub.DEFAULT_CHECKPOINT})")
    parser.add_argument("--prompt", help="the sprite prompt (not needed with --tileset or --prompts-file); "
                        "ComfyUI weights work: (word) x1.1, (word:1.4), \\( for a literal bracket")
    parser.add_argument("--prompts-file", type=Path,
                        help="many prompts, one per line (# comments and blank lines skipped), drawn --pack sprites "
                             "per pass with the model loaded once; --output is a folder; --batch sprites per prompt")
    parser.add_argument("--pack", type=int, default=32,
                        help="with --prompts-file: sprites drawn in one pass (default 32; more is faster per sprite "
                             "until the GPU is full)")
    parser.add_argument("--compile", choices=COMPILE_MODES,
                        help="torch engine: torch.compile the image model. The first pass at each batch size compiles "
                             "(a minute or more; cached on disk after that), so use it for hundreds of sprites, e.g. "
                             "with --prompts-file. Not with --cuda-graph")
    parser.add_argument("--output", type=Path,
                        help="default: sprite.png, or the folder sprites/ with --prompts-file, tileset/ with --tileset")
    parser.add_argument("--seed", type=int, default=0)
    add_sampling_options(parser)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--text-encoder", default=DEFAULT_TEXT_ENCODER,
                        help="prism-60m (default: small, ungated), prism-140m, t5gemma (the gated encoder Solstice was "
                             "trained with), the pre-quantised fp8 encoders t5gemma-fp8 (2.6 GB, "
                             "ungated), prism-60m-fp8 and prism-140m-fp8, or a repo id / folder of either kind")
    parser.add_argument("--text-encoder-dtype", choices=("bf16", "fp8", "fp32"),
                        help="T5Gemma default: bf16 on CUDA, fp32 on CPU; fp8 halves its memory (CUDA only). "
                             "Prism: fp32 (default) or bf16. fp8 with a --text-encoder folder holding "
                             "model_fp8.safetensors loads that pre-quantised file (T5Gemma or Prism, CUDA or CPU)")
    parser.add_argument("--batch", type=int, default=1,
                        help="sprites to draw in one pass, seeds seed..seed+batch-1 (each near-identical to its batch-1 run); "
                             "saved as <output>-<seed>.png")
    parser.add_argument("--cuda-graph", action="store_true",
                        help="torch engine: replay the image model from CUDA graphs (Safetensors on CUDA; same output, about 8x "
                             "faster at batch 1, 1.3x at batch 64)")
    parser.add_argument("--engine", choices=ENGINES,
                        help="what runs the model. Default: from the file, torch (PyTorch; see --cuda-graph) for "
                             ".safetensors, onnx (ONNX Runtime) for .onnx. flare: Solstice 62M Flare for .safetensors "
                             "Turbo and Guidance models (pip install git+https://github.com/thalismind/solstice-62m-flare; "
                             "NVIDIA Blackwell and newer, Linux; a few pixels differ from torch), falling back to torch "
                             "with a note when it does not apply")
    parser.add_argument("--lora", type=Path, help="a LoRA from loras/<release> for a .safetensors checkpoint of that release (Regular or Turbo)")
    parser.add_argument("--lora-strength", type=float, default=1.0)
    parser.add_argument("--init-image", type=Path,
                        help="image to image: start from this picture (a doodle, sketch, sprite or cut-out photo with "
                             "a transparent background), put on the 32x32 grid; see --strength")
    parser.add_argument("--source-prompt", help="with --init-image: invert the picture under this prompt at guidance 1 "
                        "instead of adding random noise, then redraw under --prompt (seed ignored)")
    parser.add_argument("--strength", type=float,
                        help="with --init-image: how much is redrawn (default 0.7; 1.0 ignores it). With --source-prompt: "
                             "how far to invert (default 1.0, full inversion)")
    parser.add_argument("--reference-image", type=Path,
                        help="feed this picture as the self-conditioning input while t >= "
                             "--reference-until, a hint the model refines (works with or without --init-image)")
    parser.add_argument("--reference-until", type=float, default=0.5)
    parser.add_argument("--control", type=Path, action=ControlOption,
                        help="a ControlNet file from https://huggingface.co/ThalisAI/solstice-62m-controlnet: inpaint, edge, "
                             "depth, segmentation, scribble, pose, palette or rough (see solstice_control.py). Give it again for a second "
                             "net, each followed by its own options: they add up. all-in-one reads all of these but palette; "
                             "give it again for a second map, and it reads both in one pass")
    parser.add_argument("--control-kind", action=ControlOption,
                        help="all-in-one: which kind of map this is: edge, scribble, depth, segmentation, pose, inpaint or rough")
    parser.add_argument("--control-image", type=Path, action=ControlOption,
                        help="the 32x32 sprite, with a transparent background, that the net follows or repaints; for a "
                             "rough net, your placeholder in flat colours; for a palette net, a sprite to take the colours from")
    parser.add_argument("--control-map", type=Path, action=ControlOption,
                        help="a finished map instead of --control-image: a 32x32 PNG in the layout the net reads")
    parser.add_argument("--control-lines", nargs=0, action=ControlOption,
                        help="edge and scribble: the control image is a line drawing, dark lines on white or transparent; "
                             "what they close off is filled before the map is made")
    parser.add_argument("--control-mask", type=Path, action=ControlOption,
                        help="inpaint: a 32x32 picture, white where the sprite is redrawn; the rest stays as it is")
    parser.add_argument("--control-box", type=int, nargs=4, action=ControlOption, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="inpaint: redraw this box instead of a mask, in pixels")
    parser.add_argument("--control-colours", action=ControlOption, help="palette: 4 to 16 colours, a preset or \"#rrggbb,#rrggbb,...\"")
    parser.add_argument("--control-strength", type=float, action=ControlOption,
                        help="default: the one recommended for the kind of net (0.6 for inpaint, edge and depth, 1.2 for "
                             "segmentation, scribble, palette and rough, 1.0 for pose). All-in-one: 0.6 for edge, 0.8 for inpaint and "
                             "depth, 1.0 for rough, 1.2 for the others; one strength for two maps, 1.0, or 1.2 with a pose")
    parser.add_argument("--control-start", type=float, action=ControlOption,
                        help="the net joins in after this part of the drawing, 0 to 1 (default 0: from the start)")
    parser.add_argument("--control-end", type=float, action=ControlOption,
                        help="the net stops after this part of the drawing, 0 to 1 (default 1: never)")
    parser.add_argument("--head", nargs="?", const="16px", metavar="NAME",
                        help="draw a native 16x16 sprite with a head around the Regular model, downloaded on first use. "
                             "16px (default when no name is given): trained on 32 px sprites reduced to 16 px; "
                             "16px-atlas: trained on sprites drawn at 16 px, from Pixel Art Atlas; or your own head "
                             "file. See solstice_head.py")
    parser.add_argument("--size64", nargs="?", const="direct", choices=("direct", "hires"), metavar="METHOD",
                        help="draw a 64x64 sprite with the experimental 64 px model, downloaded on first use. direct (default "
                             "when no method is given): straight at 64x64; hires: the Regular model draws the 32x32 sprite, "
                             "which is doubled and partly drawn again at 64x64. See solstice_64.py")
    parser.add_argument("--tileset", nargs=2, metavar=("FIRST", "SECOND"),
                        help="draw a 16-tile Wang tileset with the Solstice Tileset LoRA (pass it with --lora): FIRST "
                             "fills the corners set in each tile's number, SECOND the rest; --output is a folder "
                             "(tile0..15.png, sheet.png, map.png). See tileset.py")
    parser.add_argument("--tileset-mode", choices=("sheet", "compose", "plain"), default="sheet",
                        help="sheet (default): the 16 tiles sampled together on one seamless sheet; compose: one "
                             "batch, tile0 / tile15 periodic, mixed tiles rebuilt from their pixels; plain: one "
                             "batch, each tile as the adapter draws it")
    parser.add_argument("--tileset-seam", type=int, default=4,
                        help="sheet: pixels on each side of a tile edge shared by every edge of the same type, so "
                             "tiles join in any map (0 turns it off)")
    parser.add_argument("--tileset-tries", type=int, default=3,
                        help="compose: seeds to try when tile0 or tile15 does not match the other tiles")
    parser.add_argument("--palette",
                        help="draw inside a palette: pico8, gb, nes, endesga32 or \"#rrggbb,#rrggbb,...\" (see palette.py)")
    parser.add_argument("--palette-mode", choices=("lock", "guide", "scheme", "snap"), default="lock",
                        help="lock (default): pulled toward the palette while sampling, then every opaque pixel snapped "
                             "to it; guide: a soft pull, no snap; scheme: --palette gives 2-4 colours whose hues the "
                             "sprite leans to (no snap); snap: plain sampling, then nearest colour")
    parser.add_argument("--palette-strength", type=float,
                        help="pull weight (default: lock 1.0, guide 0.3, scheme 0.6)")
    parser.add_argument("--palette-start", type=float,
                        help="the pull starts below this t (1 = noise, 0 = done; default: lock 0.5, guide and scheme 0.6)")
    parser.add_argument("--palette-max-colors", type=int, default=0,
                        help="lock: each sprite keeps only this many palette entries, the ones it uses most (0 = all)")
    parser.add_argument("--palette-outline", type=float, default=0.0,
                        help="opaque pixels darker than this OKLab lightness become black (e.g. 0.2 keeps black "
                             "outlines in a palette with no black); 0 = off")
    parser.add_argument("--palette-match", choices=("auto", "colour", "tone"), default="auto",
                        help="colour: nearest colour; tone: each sprite's light-to-dark range spread over the "
                             "palette's (Game Boy, two-colour sets); auto (default): tone for two-colour and "
                             "single-hue palettes")
    parser.add_argument("--palette-dither", type=float, default=0.0,
                        help="snap mode: ordered dithering amount (OKLab lightness, e.g. 0.08)")
    parser.add_argument("--no-metadata", action="store_true",
                        help="save PNGs without the A1111-style `parameters` text chunk (prompt, settings, seed and "
                             "the model / LoRA AutoV2 hashes that Civitai and A1111's PNG Info read)")
    args = parser.parse_intermixed_args()   # the checkpoint may come before or after the options
    if args.source_prompt is not None and (args.init_image is None or args.tileset or args.prompts_file):
        parser.error("--source-prompt needs --init-image and a single --prompt")
    if args.strength is None:
        args.strength = 1.0 if args.source_prompt is not None else 0.7
    if args.source_prompt is not None and not 0 < args.strength <= 1:
        parser.error("inversion needs --strength in (0, 1]")
    try:
        args.control_spec = control_from_args(args)
        if args.control_spec and args.tileset:
            raise ValueError("--tileset does not take a ControlNet")
        if args.head:
            import solstice_head
            solstice_head.check_options(args.sampler, args.scheduler, args.engine, **{k: getattr(args, k) for k in (
                "palette", "init_image", "reference_image", "control", "tileset", "cuda_graph", "compile")})
            args.head_names = tuple(solstice_head.HEADS)
            solstice_head.head_file(args.head)
            args.checkpoint = solstice_head.regular(args.checkpoint)
        if args.size64:
            import solstice_64
            solstice_64.check_options(args.size64, args.sampler, args.scheduler, args.engine, **{k: getattr(args, k) for k in (
                "palette", "init_image", "reference_image", "control", "tileset", "lora", "head", "cuda_graph", "compile")})
            args.checkpoint = solstice_64.model_file(args.checkpoint)
        validate_sampling(args.checkpoint, args.steps, args.sampler, args.scheduler, args.guidance, args.text_encoder,
                          args.text_encoder_dtype, args.engine, args.lora, args.palette, args.init_image,
                          args.reference_image, args.tileset, args.cuda_graph, args.compile, args.control_spec)
        args.checkpoint = solstice_hub.checkpoint(args.checkpoint)
    except (ValueError, OSError) as e:
        parser.error(str(e))
    if args.tileset and args.sampler == "fireflow":
        parser.error("--tileset does not support --sampler fireflow")
    if args.output is None:
        args.output = Path("tileset" if args.tileset else "sprites" if args.prompts_file else "sprite.png")
    if args.tileset:
        return main_tileset(args)
    if args.prompts_file:
        if args.prompt:
            parser.error("use --prompt or --prompts-file, not both")
        if args.init_image or args.reference_image:
            parser.error("--prompts-file draws text to image; --init-image and --reference-image take one --prompt")
        return main_many(args, parser)
    if not args.prompt:
        parser.error("--prompt is required (or use --prompts-file or --tileset)")
    try:
        pick_engine(args.checkpoint, args.engine)
    except ValueError as e:
        parser.error(str(e))
    settings = {}
    images = generate(
        args.prompt, args.checkpoint, args.seed, args.steps, args.guidance,
        args.device, args.text_encoder, args.sampler, args.lora, args.lora_strength, args.text_encoder_dtype,
        args.batch, args.cuda_graph,
        make_palette(args.palette, args.palette_mode, args.palette_strength, args.palette_start,
                     args.palette_max_colors, args.palette_outline, args.palette_dither, args.palette_match)
        if args.palette else None,
        args.init_image, args.strength, args.reference_image, args.reference_until, args.engine, args.compile,
        settings=settings, source_prompt=args.source_prompt, scheduler=args.scheduler, control=args.control_spec,
        head=args.head, size64=args.size64,
    )
    if args.batch == 1:
        save_image(images, args.output, cli_parameters(args, settings, args.prompt, args.seed))
        print(f"Saved {args.output} ({images.width}x{images.height})")
        return
    for i, image in enumerate(images):
        path = args.output.with_name(f"{args.output.stem}-{args.seed + i}{args.output.suffix}")
        save_image(image, path, cli_parameters(args, settings, args.prompt, args.seed + i))
    print(f"Saved {len(images)} sprites as {args.output.stem}-<seed>{args.output.suffix} (seeds {args.seed}..{args.seed + args.batch - 1})")


def main_many(args, parser):
    """--prompts-file: every prompt in one process, --pack sprites per pass. Files are
    <output>/<line>-<prompt words>-<seed>.png, with prompts.jsonl listing prompt, seed and file for each."""
    import time
    try:
        pick_engine(args.checkpoint, args.engine)
        prompts = read_prompts(args.prompts_file)
    except (ValueError, OSError) as e:
        parser.error(str(e))
    if not prompts:
        parser.error(f"{args.prompts_file} has no prompts")
    args.output.mkdir(parents=True, exist_ok=True)
    palette = (make_palette(args.palette, args.palette_mode, args.palette_strength, args.palette_start,
                            args.palette_max_colors, args.palette_outline, args.palette_dither, args.palette_match)
               if args.palette else None)
    width = len(str(len(prompts)))
    start = time.perf_counter()
    count = 0
    settings = {}
    with open(args.output / "prompts.jsonl", "w", encoding="utf-8") as index:
        for i, prompt, seed, image in iter_generate_many(
                prompts, args.checkpoint, seed=args.seed, per_prompt=args.batch, pack=args.pack, steps=args.steps,
                guidance=args.guidance, device=args.device, text_encoder=args.text_encoder, sampler=args.sampler,
                lora=args.lora, lora_strength=args.lora_strength, text_encoder_dtype=args.text_encoder_dtype,
                cuda_graph=args.cuda_graph, palette=palette, engine=args.engine, compile=args.compile,
                settings=settings, scheduler=getattr(args, "scheduler", "uniform"),
                control=getattr(args, "control_spec", None), head=getattr(args, "head", None),
                size64=getattr(args, "size64", None)):
            name = f"{i + 1:0{width}d}-{_slug(prompt)}-{seed}.png"
            save_image(image, args.output / name, cli_parameters(args, settings, prompt, seed))
            index.write(json.dumps({"prompt": prompt, "seed": seed, "file": name}) + "\n")
            count += 1
    print(f"Saved {count} sprites for {len(prompts)} prompts to {args.output}/ in {time.perf_counter() - start:.1f} s "
          f"(prompts.jsonl lists each file)")


def main_tileset(args):
    """--tileset: one 16-tile set (tileset.py), at parity with ComfyUI's PixelArtTilesetSampler."""
    import tileset
    if args.checkpoint.suffix != ".safetensors" or not args.lora:
        raise SystemExit("--tileset needs a .safetensors checkpoint and the tileset adapter as --lora")
    if args.engine == "onnx":
        raise SystemExit("--tileset runs with --engine torch or flare (LoRAs apply to .safetensors files)")
    device = resolve_device(args.device)
    backend = TorchBackend(args.checkpoint, device, args.lora, args.lora_strength, args.cuda_graph,
                           args.engine or "torch", args.compile)
    encoder = TextEncoder(args.text_encoder or DEFAULT_TEXT_ENCODER, device, args.text_encoder_dtype)
    tiles, seed = tileset.generate_tileset(backend, encoder, args.tileset[0], args.tileset[1], args.seed, args.steps,
                                           args.guidance, args.tileset_mode, args.tileset_tries, args.tileset_seam,
                                           args.sampler)
    settings = {"steps": args.steps or backend.steps, "sampler": args.sampler or backend.sampler}
    parameters = cli_parameters(args, settings, f"{args.tileset[0]} on {args.tileset[1]}", seed,
                                [("Tileset mode", args.tileset_mode)])
    tileset.save_set(tiles, args.output, seed, parameters)
    print(f"Saved a 16-tile set to {args.output}/ (tile0..15.png, sheet.png, map.png), seed {seed}")


if __name__ == "__main__":
    main()
