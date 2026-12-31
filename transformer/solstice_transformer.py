"""The Solstice 62M image model as a diffusers component (see ../solstice_pipeline.py).

solstice_model.py is a byte-identical copy of ../model.py: diffusers only loads a component's code from the component's
own folder. The weights are not copied: config.json names one of the checkpoints under pytorch/ ("weights"), which is
read from the same local folder, or downloaded from the same repository and revision, when the pipeline loads. A folder
with its own diffusion_pytorch_model.safetensors (written by save_pretrained) loads the standard diffusers way.
"""
import json
from pathlib import Path

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin

from .solstice_model import SolsticeGenerator

RELEASE = "d62-1224"   # the release that short checkpoint names ("student-8-step") refer to


def repo_file(root, name):
    """A file of this repository: from `root` when it is there, else, when `root` is a Hugging Face cache snapshot,
    downloaded into the same snapshot (same repository and revision)."""
    root = Path(root).absolute()
    if (root / name).is_file():
        return root / name
    snapshots, repo = root.parent, root.parent.parent
    if snapshots.name == "snapshots" and repo.name.startswith("models--"):
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo.name[len("models--"):].replace("--", "/"), name, revision=root.name,
                                    cache_dir=repo.parent))
    raise FileNotFoundError(f"{name} is not in {root}; download it from the model repository into that folder")


class SolsticeTransformer(ModelMixin, SolsticeGenerator, ConfigMixin):   # nn.Module before ConfigMixin, as in diffusers
    """SolsticeGenerator with a diffusers config; parameter names are the checkpoints' own.

    forward(x, t, pool, tokens, mask, w=None, sc=None) returns the velocity. t runs from 1 (noise) to 0; w is the
    guidance scale of the guidance-distilled models (Turbo and Guidance), sc the self-conditioning input."""

    config_name = "config.json"

    @register_to_config
    def __init__(self, constructor, weights=None, release=RELEASE, sampling_steps=20, sampler="euler"):
        # the model's arguments stay in one dict, as in configs/<release>.json: a top-level config key hides the layer
        # of the same name (pix_blocks)
        SolsticeGenerator.__init__(self, **constructor)
        self.root = None   # the repository folder other checkpoints are read from

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        folder = Path(path)
        if kwargs.get("subfolder"):
            folder = folder / kwargs["subfolder"]
        config = json.loads((folder / cls.config_name).read_text()) if (folder / cls.config_name).is_file() else {}
        if not config.get("weights") or (folder / "diffusion_pytorch_model.safetensors").is_file():
            return super().from_pretrained(path, **kwargs)
        if kwargs.get("quantization_config") is not None:
            raise ValueError("quantization_config is not supported: the model is only 62M parameters")
        device = kwargs.get("device_map")
        if isinstance(device, dict):
            if set(device) != {""}:
                raise ValueError("this model is not split across devices; use device_map='cuda' or .to('cuda')")
            device = device[""]
        model = cls._load(folder.absolute().parent, config["weights"], config,
                          kwargs.get("dtype") or kwargs.get("torch_dtype"))
        return model if device is None else model.to(device)

    @classmethod
    def _load(cls, root, weights, config, dtype=None):
        from safetensors.torch import load_file

        model = cls.from_config({k: v for k, v in config.items() if not k.startswith("_")})
        model.load_state_dict(load_file(str(repo_file(root, weights))), strict=True)
        model.root = str(root)
        torch.nn.Module.to(model, dtype or torch.float32)   # ModelMixin.to warns about any dtype
        return model.eval().requires_grad_(False)

    def other_checkpoint(self, name):
        """A new model from another checkpoint of the repository: "teacher", "guidance-40-step", "student-8-step", ...
        of 1.0, "bf16/student-8-step", or a path such as "pytorch/d62-1211/teacher.safetensors"."""
        from safetensors import safe_open

        if self.root is None:
            raise ValueError("this model was not loaded from the model repository, so it has no other checkpoints")
        weights = name if name.endswith(".safetensors") else f"pytorch/{RELEASE}/{name}.safetensors"
        with safe_open(str(repo_file(self.root, weights)), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
        if metadata.get("weight_dtype") or "config" not in metadata:
            raise ValueError(f"{weights} cannot be loaded here (fp8 files and s80-1201 are for generate.py)")
        release = json.loads(repo_file(self.root, metadata["config"]).read_text())
        guided = metadata.get("guidance_distilled") == "true"
        config = dict(constructor=dict(release["constructor"], guidance=guided), weights=weights,
                      release=release["release"], sampling_steps=int(metadata.get("sampling_steps", 40)),
                      sampler="euler" if guided else metadata.get("sampler", "euler"))
        return self._load(self.root, weights, config, self.dtype).to(self.device)
