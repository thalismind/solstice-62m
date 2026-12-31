# Speed

*Part of the [Solstice 62M model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). More pages: [docs index](README.md).*

Per-step and per-batch timings for every Solstice 62M 1.0 model in PyTorch and ONNX, the Flare engine, many prompts in one run, the whole chain with each text encoder, and text encoder memory.

Measured on an NVIDIA RTX PRO 5000 Blackwell (48 GB, driver 595.91) with PyTorch 2.15, CUDA 13.2 and ONNX Runtime 1.32's CUDA execution provider, with no other GPU or heavy CPU jobs on the machine apart from two video decoders that share the card. The text encoder runs once per prompt and is not included. [`benchmark.py`](../benchmark.py) reproduces every table in this section and writes the raw figures to `timings.json`.

**PyTorch (Safetensors, bf16 autocast):**

| Model | One sprite, batch 1 | Sprites per second, batch 16 | Sprites per second, batch 64 |
|---|---:|---:|---:|
| Regular (30 Heun steps, CFG) | 6.56 s (0.94 s) | 2.3 (7.6) | 8.6 (9.2) |
| Guidance 40-step | 2.71 s (0.37 s) | 6.0 (20) | 22 (24) |
| Turbo 20-step | 1.28 s (0.18 s) | 12 (40) | 44 (49) |
| Turbo 8-step | 0.54 s (0.074 s) | 28 (98) | 108 (120) |
| Turbo 4-step | 0.26 s (0.037 s) | 57 (194) | 214 (241) |
| Turbo 2-step | 0.13 s (0.018 s) | 120 (392) | 419 (487) |

Batch 1 is `generate.py`'s own sampler, one warm-up then the median of five sprites; `--cuda-graph` in brackets. Batches 16 and 64 use the same sampler with one prompt for the whole batch, one warm-up then the median of three passes. Measured 2026-12-26 on the 1.0 files. The Turbo 2-step row is the 2-step distilled from the 4-step.

**ONNX:** one sprite at batch 1 · sprites per second at batch 16 · sprites per second at batch 64 (same sampler and timing as above).

| Model | fp32 (CUDA) | bf16 (CUDA) | int8 (CPU) |
|---|---:|---:|---:|
| Regular (30 Heun steps, CFG) | 2.45 s · 4.7 · 4.8 | 2.81 s · 4.0 · 5.1 | — |
| Guidance 40-step | 0.95 s · 12 · 12 | 1.10 s · 10 · 13 | — |
| Turbo 20-step | 0.49 s · 24 · 24 | 0.53 s · 21 · 26 | — |
| Turbo 8-step | 0.18 s · 59 · 61 | 0.21 s · 51 · 67 | — |
| Turbo 4-step | 0.094 s · 118 · 122 | 0.11 s · 103 · 132 | — |
| Turbo 2-step | 0.047 s · 239 · 241 | 0.054 s · 206 · 265 | — |

With Turbo 20-step, fp32 ONNX takes 0.49 s per sprite versus 1.28 s in PyTorch without CUDA graphs. At batch 64, bf16 ONNX draws 26 sprites per second versus 24 in fp32.

**Flare (NVIDIA Blackwell and newer, Linux):** [Solstice 62M Flare](https://github.com/thalismind/solstice-62m-flare) is a separate sampler for the Turbo and Guidance models, built from fused Triton kernels and one CUDA graph per sprite. It loads these Safetensors files as they are. On this card (sampler only, Turbo 5-step) a sprite takes 13 ms at batch 1, and a batch of 64 takes 100 ms, about 640 sprites per second; its README has the timings on seven cards and what differs from the standard sampler. Install it with `pip install git+https://github.com/thalismind/solstice-62m-flare` and add `--engine flare` to a `generate.py` command (or `engine="flare"` in `generate()`). Plain Euler runs, including image to image, go through its single-graph sampler; palette hooks and Heun go step by step through the same kernels, and steps with a reference picture use PyTorch. LoRAs are merged before the engine is built. It covers the Turbo and Guidance models only: with the Regular model, an older release, a card below compute capability 10.0, Windows or the CPU, `generate.py` says why and uses the torch engine. A few pixels differ from PyTorch (bf16 rounding in another order). It is pre-release, and the ComfyUI nodes do not use it yet.

Flare on one RTX 5090 at batch 64, sampler only ([Flare README](https://github.com/thalismind/solstice-62m-flare)):

| Model | Sprites per second |
|---|---|
| Turbo 2-step | 2,010 |
| Turbo 5-step | 808 |
| Turbo 20-step | 203 |

## Many prompts at once

**Load once, not once per sprite.** Each `generate.py` call loads PyTorch, the image model and the text encoder before it draws anything, which takes several seconds (5-7 s on the machines we measured); a one-sprite call is mostly loading. For more than a handful of sprites, use `--prompts-file`, or call `generate_many()` from Python:

```python
from generate import generate_many, read_prompts

for index, prompt, seed, image in generate_many(read_prompts("prompts.txt"),
                                                "pytorch/d62-1224/student-4-step.safetensors", pack=32):
    image.save(f"sprite-{index}-{seed}.png")
```

**Different prompts share a pass.** `--prompts-file` stacks up to `--pack` sprites (default 32), each with its own prompt and seed, into one batch. Each sprite is the one a single `--prompt` call with that seed draws: on the CPU (fp32) 0.02% of pixels differed; on a GPU in bf16 colours shift by about 0.1 of 255 on average, no more than ordinary `--batch` already does. With `--cuda-graph`, `--compile` or `--engine flare`, the last pass is padded to the full pack size, so no extra capture or compile is needed for it.

Steady-state time per sprite, Turbo models, T5Gemma-2b, sampler only, one prompt per row (`--pack N`). Timings:

| Hardware | Model | Pack 1 | Pack 4 | Pack 8 | Pack 16 | Pack 32 | Pack 64 |
|---|---|---:|---:|---:|---:|---:|---:|
| AMD Radeon 8060S (Ryzen AI Max+ 395, ROCm 7.13 build of PyTorch 2.12) | Turbo 5-step | 150 ms | 81 ms | 62 ms | 53 ms | **51 ms** (20/s) | 52 ms |
| AMD Radeon 8060S | Turbo 20-step | 602 ms | 325 ms | 251 ms | 214 ms | **203 ms** (4.9/s) | 210 ms |
| AMD Ryzen 9 7940HS CPU (8 cores, fp32) | Turbo 5-step | 660 ms | **367 ms** | 368 ms | 400 ms | 439 ms | — |

- **On a GPU, pack 32 is the sweet spot:** 3-4× faster per sprite than one at a time, with nothing gained past 32 on this GPU. On the CPU, packs of 4-8 help and larger ones are slower.
- **A community test on an AMD RX 7900 XTX** (ROCm, PyTorch 2.16 dev, Turbo 20-step, Prism 60M) drew 32 distinct prompts in 1.60 s per pass (20 sprites per second) and 64 in 2.58 s (25 per second) with `--cuda-graph`; 32 prompts took 11.3 s end to end, loading included, against about 400 s as one CLI call per prompt. Peak GPU memory stayed under 1.2 GB at pack 64.
- **`--cuda-graph` on AMD:** it worked on the RX 7900 XTX (0.54 s per Turbo 20-step sprite instead of 1.40 s), but on the Radeon 8060S (gfx1151, ROCm 7.13) it gave no speed-up at batch 1 and blank sprites at batch 4. Check a few sprites before relying on it on AMD.

**`--compile`** runs the image model through `torch.compile`. The first pass at each batch size compiles, which takes about a minute (35-45 s on the 7940HS CPU, 80-90 s on the RX 7900 XTX); later runs reuse the on-disk cache in about 10 s. It is worth it only for hundreds of sprites in one run. Measured figures:

- **CPU (7940HS, Turbo 5-step):** 456 ms instead of 660 ms at pack 1, 316 ms instead of 439 ms at pack 32; 0.006% of pixels differed from the uncompiled run.
- **RX 7900 XTX (community test):** 0.41 s per Turbo 20-step sprite at batch 1, and 52.6 sprites per second at pack 32 (19 ms each), the fastest AMD figure we have. Their compiled sprites matched by eye; pixels were not counted.
- **Radeon 8060S:** compiling at pack 1 and 4 worked (Turbo 5-step: 71 ms at pack 1), but at pack 8 and above ROCm stopped with `CUDA driver error: 301`. If compiling fails on your card, leave `--compile` off.

The whole-chain table below was measured on the 1.0 Turbo 20-step with Prism version 3, on the same card and machine as the tables above (`benchmark.py`). The text encoder memory tables further down are from earlier measurements (the l62-1204 image model; the Prism rows are version 3 on an RTX A6000).

## Speed with Prism

The whole chain, from tokens to RGBA sprites on the CPU, with each text encoder at its default precision and both models resident (same GPU, PyTorch, real prompts padded to 64 tokens, a different prompt for each sprite of a batch; the median of five runs at batch 1 and three at batch 64). Each cell gives the time for one batch, then sprites per second, then peak GPU memory allocated by PyTorch (the CUDA context adds about 0.5 GB).

| Encoder | 20-step, batch 1 | 20-step, batch 64 |
|---|---:|---:|
| [Prism 60M](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b) (fp32) | 1.31 s · 0.8 · 0.6 GB | 1.49 s · 43 · 1.0 GB |
| [Prism 140M](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b) (fp32) | 1.33 s · 0.8 · 0.9 GB | 1.54 s · 42 · 1.3 GB |
| T5Gemma-2b (bf16) | 1.40 s · 0.7 · 5.5 GB | 1.61 s · 40 · 5.9 GB |

The fp8 encoders were not measured in this whole-chain table; their encoder-only memory is under [Text encoder memory](#text-encoder-memory).

- **Prism saves memory, not time.** The chain needs 0.6 to 1.3 GB instead of 5.5 to 5.9 GB. At batch 1 the encoder takes 9 ms with Prism 60M, 13 ms with Prism 140M and 32 ms with T5Gemma-2b (64 prompts in one pass: 15, 35 and 129 ms); the image model's steps take the rest.
- **`--cuda-graph` removes PyTorch's launch overhead.** At small batches, one eager forward of the image model is mostly kernel launches: about 66 ms of CPU time for under 9 ms of GPU work. Replayed from a CUDA graph the sprites are identical, and in `generate.py` a 20-step sprite at batch 1 took 0.18 s instead of 1.28 s and a Regular sprite 0.94 s instead of 6.56 s (1.0 files, the Speed tables above). The gain shrinks as the batch grows (about 7× at batch 1, 3.3× at 16, 1.1× at 64); Turbo 2-step reaches 487 sprites per second at batch 64. It is off by default and works for Safetensors on CUDA; capture costs a few extra forwards and some GPU memory for each batch size.

## Text encoder memory

The T5Gemma encoder is most of the memory. `generate.py --text-encoder-dtype fp8` stores its weights as fp8 (one scale per row, turned back into bf16 as each layer runs, like ComfyUI's fp8 weight mode) and halves it again, with sprites that barely change. Measured on the same GPU with the 36 caption-style showcase prompts × 4 seeds, each drawn by Turbo 20-step from the same noise:

| Encoder weights | Weights | Peak, 1 prompt | Peak, 64 prompts | Time per prompt | Sprite silhouette vs fp32 | Colour difference (0-255) |
|---|---:|---:|---:|---:|---:|---:|
| fp32 (default on CPU) | 10.5 GB | 10.7 GB | 11.2 GB | 74 ms | 1.000 | 0.0 |
| bf16 (default on CUDA) | 4.9 GB | 5.3 GB | 5.5 GB | 40 ms | 0.994 | 1.7 |
| fp8 (`--text-encoder-dtype fp8`, CUDA) | 2.4 GB | 2.8 GB | 2.9 GB | 39 ms | 0.970 | 7.7 |

fp8 draws the same sprite for every prompt, with a few pixels of shading changed; that is far less than the gap between the Regular and Turbo models. It loads in about 8 s instead of 3 s, since the weights are converted on the CPU at load.

**Pre-quantised fp8 encoders** skip that conversion and the large download: [T5Gemma-2b encoder fp8](https://huggingface.co/ThalisAI/solstice-t5gemma-2b-encoder-fp8), [Solstice Prism 60M fp8](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b-fp8) and [Solstice Prism 140M fp8](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b-fp8), each a `model_fp8.safetensors` with the same per-row scheme. Measured on the same GPU for the encoder alone (its own GPU allocation and the time to load it), with sprites from the Regular model (30 Heun steps, guidance 4), 16 captions at two seed blocks, each compared with that encoder's fp32 sprite from the same noise:

| Encoder | `--text-encoder` | Download | GPU memory | Load time | Silhouette overlap vs fp32 | Colour difference (0-255) |
|---|---|---:|---:|---:|---:|---:|
| T5Gemma-2b fp32 | `t5gemma --text-encoder-dtype fp32` | 11.2 GB (gated; encoder and decoder) | 9.82 GB | 5.5 s | reference | reference |
| T5Gemma-2b bf16 | `t5gemma` (CUDA default) | 11.2 GB (gated) | 4.9 GB | 2.3 s | 98.4% | 4.0 |
| T5Gemma-2b fp8, converted at load | `t5gemma --text-encoder-dtype fp8` | 11.2 GB (gated) | 2.4 GB | 8.7 s | 96.9% | 7.4 |
| T5Gemma-2b fp8 file | `t5gemma-fp8` | 2.62 GB | 2.4 GB | 1.8 s | 96.9% | 7.4 |
| Prism 60M fp32 | `prism-60m` | 290 MB | 0.27 GB | 2.1 s | reference | reference |
| Prism 60M fp8 file | `prism-60m-fp8` | 74 MB | 0.07 GB | 2.0 s | 96.8% | 8.4 |
| Prism 140M fp32 | `prism-140m` | 638 MB | 0.60 GB | 2.1 s | reference | reference |
| Prism 140M fp8 file | `prism-140m-fp8` | 162 MB | 0.15 GB | 2.2 s | 97.5% | 7.3 |

The fp8 file and fp8 converted at load are equally close to fp32 (a few pixels differ between them, since the file is quantised from the fp32 weights). These are encoder-only figures; the whole chain with the image model was not measured with the fp8 files. The files load on the CPU too, computing in fp32. The Prism rows are for Prism version 3, measured the same way on an RTX A6000.
