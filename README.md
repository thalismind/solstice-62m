<img src="images/logo.png" alt="Solstice 62M logo: a gold pixel-art sun" width="112" align="right">

# Solstice 62M

[![Model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-62m-pixel-art)
[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/ThalisAI/solstice-62m-webgpu)
[![All Solstice LoRAs on Hugging Face](https://img.shields.io/badge/Hugging%20Face-LoRAs-FFD21E?logo=huggingface)](https://huggingface.co/models?other=base_model:adapter:ThalisAI/solstice-62m-pixel-art)
[![Join the Thalis AI Discord](https://img.shields.io/badge/Discord-Join%20Thalis%20AI-5865F2?logo=discord&logoColor=white)](https://discord.gg/jnnJCNwfhY)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-2e8b57)](LICENSE)

**Text in, 32×32 pixel-art sprite out, from 62M parameters.** This is the code for Solstice 62M: inference, training, distillation, export and research. It draws RGBA sprites at their real size with binary transparency, with no downscaling and no background removal.

The weights and the model card are on [Hugging Face](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). The scripts download what they need on first use.

![36 everyday sprites from the Solstice 62M 1.0 Turbo 20-step model](images/showcase-d62-1224-everyday.png)

*Turbo 20-step, seed 42 for every prompt, nothing cherry-picked. Prompts: [`prompts/everyday-36.txt`](prompts/everyday-36.txt).*

**[News](#news) · [Install](#install) · [Quick start](#quick-start) · [Models](#models) · [Training](#training) · [Results](#results) · [Research](#research) · [Code map](#code-map) · [Documentation](docs/README.md) · [Related projects](#related-projects) · [Citation](#citation)**

## News

- **2027-01-02: [an experimental 64 px model](https://huggingface.co/ThalisAI/solstice-62m-64px-experimental)** draws 64×64 sprites straight from text. In [`generate.py --size64`](docs/usage.md#64-px-sprites) and the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#the-64-px-model)\*.
- **2027-01-02: [an all-in-one ControlNet](https://huggingface.co/ThalisAI/solstice-62m-controlnet#all-in-one).** One file reads seven kinds of map, and two of them in one pass, such as the lines of one picture and the colours of another. It is [about level with the separate nets](research/controlnet#all-in-one-one-net-for-seven-kinds-of-map), which stay. In [`generate.py --control`](docs/usage.md#controlnet) and the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#the-all-in-one-net)\*.
- **2027-01-01: [ControlNets](https://huggingface.co/ThalisAI/solstice-62m-controlnet).** Draw a new sprite after the edges, depth, parts, scribble or pose of another one, erase an area and [draw something new there](research/controlnet#inpaint), turn a flat placeholder into a [finished sprite](research/controlnet#rough-art), or give it a palette. Edges, depth and inpainting did best in our scored tests, and [most poses carry over](research/controlnet#pose) to another character. They run in [`generate.py --control`](docs/usage.md#controlnet) and the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#controlnet)\*, and you can [train your own](research/controlnet).
- **2027-01-01: [48×48 and 64×64 sprites](research/stretched-position-encoding)** from the same 32 px model, with no extra training or download. In the ComfyUI nodes as [Pixel Art Large Sampler](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#48-px-sprites)\*.
- **2026-12-31: edit a finished sprite** in the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes) and keep the rest:
  - [FlowEdit](research/flowedit) swaps or recolours something when you change a few words of the prompt.
  - [Factorized Diffusion](research/factorized-diffusion) gives a sprite new colours with the same outline and shading. The same page covers new materials in the same shape.
  - [RF-Inversion](research/rf-edit) adds or swaps a part.
- **2026-12-31: more control while drawing,** also in the ComfyUI nodes: the [symmetry guide](research/symmetry-guide) for front views, [item sets](research/shared-attention) that look like they belong together, and [palette guidance](research/palette-guidance), which is in [`generate.py --palette`](docs/usage.md#palette-lock) too.
- **2026-12-31: [find wrong captions](research/finding-wrong-captions-by-loss) in your training set.** The LoRA trainer's [`--score-images`](docs/fine-tuning.md#experimental-hard-example-mining) measures the loss of every image, and a caption that belongs to another picture nearly always stands out.
- **2026-12-29:** a [diffusers](docs/usage.md#using-diffusers) pipeline, and LoRA training on [several text encoders at once](docs/fine-tuning.md#train-on-several-text-encoders).
- **2026-12-26:** Solstice 62M 1.0, the Christmas edition (`d62-1224`): the same architecture, trained again from scratch on a larger and cleaner set of sprites.

\* In the nodes' GitHub version, not in release 0.7.0. Every experiment, including those that didn't work, is in the [research index](research/README.md).

## Install

```sh
git clone https://github.com/thalismind/solstice-62m.git
cd solstice-62m
pip install -r requirements.txt
```

Tested with Python 3.12. For an NVIDIA or AMD card, install the PyTorch build for it first ([pytorch.org](https://pytorch.org/get-started/locally/)). Everything here also runs on the CPU. `pip install -r requirements-dev.txt` adds the packages for ONNX, diffusers and the tests.

## Quick start

```sh
python generate.py --prompt "orange cat wearing black sunglasses, sitting, front view, facing the viewer" --output cat.png
```

This draws one sprite with the **Turbo 20-step** model and the small **Prism 60M** text encoder. Both download the first time, with no sign-up. From Python:

```python
from generate import generate

image = generate("orange cat wearing black sunglasses, sitting, front view, facing the viewer", seed=0, device="cuda")
image.save("cat.png")  # a 32×32 RGBA Pillow image
```

More to try:

```sh
python generate.py pytorch/d62-1224/student-4-step.safetensors --prompt "a red potion" --batch 8 --output potions   # another model
python generate.py --prompts-file prompts/everyday-36.txt --output everyday      # many prompts in one run
python generate.py onnx/d62-1224/student-20-step/fp32.onnx --prompt "corgi"      # ONNX (pip install onnxruntime)
```

Give a model by its path on Hugging Face, or give a file of your own. [Using generate.py](docs/usage.md) has every option: pictures and doodles to sprites, palette lock, LoRAs, tilesets, faster engines. The [prompting guide](docs/prompting.md) shows how to word a prompt.

You can also draw [in the browser](https://huggingface.co/spaces/ThalisAI/solstice-62m-webgpu), or in [ComfyUI](https://github.com/thalismind/comfyui-pixel-art-nodes).

## Models

One Regular model and the models distilled from it. Files are fp32 Safetensors on Hugging Face; bf16, fp8 and ONNX versions are on the [model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art#pick-a-model).

| Model | Use it for | Sampler | One sprite | File |
|---|---|---|---:|---|
| **Turbo 20-step** | **Balance: start here** | 20 Euler steps | 1.28 s | [`student-20-step`](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1224/student-20-step.safetensors) |
| Regular | Best quality | 30 Heun steps, CFG 4 | 6.56 s | [`teacher`](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1224/teacher.safetensors) |
| Guidance 40-step | The step between Regular and Turbo | 40 Euler steps | 2.71 s | [`guidance-40-step`](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1224/guidance-40-step.safetensors) |
| Turbo 8-step | Quick iteration | 8 Euler steps | 0.54 s | [`student-8-step`](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1224/student-8-step.safetensors) |
| Turbo 4-step | Previews | 4 Euler steps | 0.26 s | [`student-4-step`](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1224/student-4-step.safetensors) |
| Turbo 2-step | Bulk drafts | 2 Euler steps | 0.13 s | [`student-2-step`](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1224/student-2-step.safetensors) |

*Times: one sprite in PyTorch (bf16, eager) on an RTX PRO 5000 Blackwell. `--cuda-graph` is about 7× faster at batch 1 with identical sprites. All timings: [Speed](docs/speed.md).*

Text encoders: [Prism 60M](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b) (the default here), [Prism 140M](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b), and [T5Gemma-2b](https://huggingface.co/google/t5gemma-2b-2b-ul2) (gated), the frozen encoder Solstice was trained with. Older releases: [`docs/older-releases.md`](docs/older-releases.md).

## Training

**A LoRA** from a folder of captioned 32×32 sprites, or from a dataset on Hugging Face:

```sh
python train_lora.py train --data hf:ThalisAI/solstice-gold-lora-dataset --blocks all+pix --out runs/gold
python generate.py --lora runs/gold/lora.safetensors --prompt "solid gold, teapot" --output gold.png
```

By default this trains on T5Gemma-2b (an ungated fp8 copy) and both Prism encoders, so the LoRA works with any of them. Start with [Train your own LoRA](docs/lora-quickstart.md): data, captions, triggers, time, and setups down to a 4 GB card.

**The rest of the model:**

| What | Script | Guide |
|---|---|---|
| Fine-tune, or train from scratch | [`build_pack.py`](build_pack.py), [`build_text_cache.py`](build_text_cache.py), [`train_model.py`](train_model.py) | [Train your own Solstice](docs/train-your-own.md) |
| Distil Guidance and Turbo models | [`distill.py`](distill.py) | [Distillation](docs/fine-tuning.md#distillation-the-guidance-and-turbo-models) |
| Distil a Prism text encoder | [`train_prism.py`](train_prism.py) | [Prism text encoders](docs/fine-tuning.md#prism-text-encoders) |
| Release files and ONNX | [`release_model.py`](release_model.py), [`export_onnx.py`](export_onnx.py) | [ONNX export](docs/fine-tuning.md#onnx-export) |

Training states of 1.0, one every 6,000 steps, are in [solstice-62m-d62-1224-states](https://huggingface.co/ThalisAI/solstice-62m-d62-1224-states). [Training from scratch](docs/training-from-scratch.md) has the hardware, memory, time and the architectures we tested. [The training data](docs/dataset.md) covers the sprites and captions.

## Results

![Solstice 62M 1.0 architecture](images/architecture-d62-1224.png)

Solstice is a rectified-flow hourglass diffusion transformer that works directly on 32×32 RGBA pixels. Its 8 core blocks run three times per forward and its 4 decoder blocks run twice, with shared weights. See [How it works](docs/how-it-works.md).

| | Solstice 62M 1.0 |
|---|---|
| Parameters | 61.56M, plus the text encoder |
| One forward | 28.8 GFLOP |
| Training | 336,000 steps at batch 256, about 50 hours on one RTX PRO 5000 Blackwell |
| Blind test against the beta | preferred in 58% of the verdicts that were not ties (four vision models, 144 sprite pairs) |
| Held-out loss against the beta | 0.0803 against 0.0945, on the 1.0 split |
| Speed, Turbo 20-step | 49 sprites per second at batch 64 with `--cuda-graph` on an RTX PRO 5000 Blackwell |

Counts of four or more are still weak, and readable text is not in scope. The training data includes some artistic nudity of adults, and outputs are not filtered. Methods, full tables and limits: [Evaluation](docs/evaluation.md). To measure your own card, run [`benchmark.py`](benchmark.py).

![144 sprites from the Solstice 62M 1.0 Turbo 20-step model](images/gallery-d62-1224-student-20-step.png)

*144 sprites from Turbo 20-step, seed 42, nothing cherry-picked. Prompts: [`prompts/gallery-144.txt`](prompts/gallery-144.txt). More: [Gallery](docs/gallery.md).*

## Research

Experiments on the public weights, with their code and results: [`research/`](research/README.md).

## Code map

| Where | What |
|---|---|
| [`generate.py`](generate.py), [`showcase.py`](showcase.py), [`tileset.py`](tileset.py), [`palette.py`](palette.py), [`solstice_head.py`](solstice_head.py) | inference: sprites, sheets, tilesets, palette lock, 16 px sprites |
| [`solstice_pipeline.py`](solstice_pipeline.py), [`transformer/`](transformer), [`scheduler/`](scheduler) | the diffusers pipeline |
| [`model.py`](model.py), [`configs/`](configs) | the network, and the settings of each release |
| [`train_lora.py`](train_lora.py), [`train_model.py`](train_model.py), [`distill.py`](distill.py), [`train_prism.py`](train_prism.py), [`train_head.py`](train_head.py) | training: LoRAs, the base model, distillation, text encoders, [heads for other sizes](docs/training-heads.md) |
| [`solstice_hub.py`](solstice_hub.py) | finds weights: a local file first, then a pinned download |
| [`research/`](research) | one folder per project: results, code and test |
| [`docs/`](docs/README.md), [`prompts/`](prompts) | guides, and the prompts behind the sheets |
| [`tests/`](tests), [`tools/`](tools) | CPU tests, and repository upkeep |

The scripts sit at the top level, as they do on Hugging Face, so a command from the docs works in both places. Tests need no weights and no GPU:

```sh
pip install -r requirements-dev.txt
python -m pytest
```

## Related projects

- [ComfyUI Pixel Art Nodes](https://github.com/thalismind/comfyui-pixel-art-nodes): Solstice in ComfyUI, with LoRAs and tilesets.
- [Flare](https://github.com/thalismind/solstice-62m-flare): a faster inference engine for NVIDIA cards.
- [Solstice AI Toolkit](https://github.com/thalismind/solstice-ai-toolkit): LoRA training in AI Toolkit.
- [Prompt Library](https://thalismind.github.io/solstice-prompt-library/), [Embedding Atlas](https://thalismind.github.io/solstice-embedding-atlas/) and [LoRA Atlas](https://thalismind.github.io/solstice-lora-atlas/): explore what the model knows.
- [Solstice Sieve](https://huggingface.co/ThalisAI/solstice-sieve): scores sprites, for redrawing bad ones with [`generate_sieved.py`](generate_sieved.py).
- Output heads for other sizes: two [16 px heads](https://huggingface.co/ThalisAI/solstice-62m-head16), downscale and Atlas ([pick one by name](docs/usage.md#16-px-sprites)), and an experimental [64 px](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental).
- A whole model for 64×64 sprites straight from text, also experimental: [Solstice 62M 64 px](https://huggingface.co/ThalisAI/solstice-62m-64px-experimental) ([how to use it](docs/usage.md#64-px-sprites)).

## Citation

```bibtex
@software{solstice62m,
  title   = {Solstice 62M: a small diffusion transformer for native 32x32 pixel art},
  author  = {{Thalis AI}},
  year    = {2026},
  version = {1.0},
  url     = {https://huggingface.co/ThalisAI/solstice-62m-pixel-art}
}
```

## Licence and acknowledgements

Code and Solstice weights are under the [Apache License 2.0](LICENSE). Text encoders have their own terms: T5Gemma-2b, and the Prism encoders distilled from it, fall under the [Gemma terms](https://ai.google.dev/gemma/terms).

- The architecture started from [Bhoidy/nyx-image-36m](https://huggingface.co/Bhoidy/nyx-image-36m).
- The text encoder is [google/t5gemma-2b-2b-ul2](https://huggingface.co/google/t5gemma-2b-2b-ul2).
- The training sprites are Krea 2 renders made with our own [pixel-art LoRAs](https://huggingface.co/ThalisAI/Krea-2-Pixel-Art-LoRAs), and the MIT-licensed [azygod/pixelart-172k](https://huggingface.co/datasets/azygod/pixelart-172k). The model was trained on adults.

Questions and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md), or ask in the [Discord](https://discord.gg/jnnJCNwfhY).
