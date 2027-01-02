# Using generate.py

*Part of the [Solstice 62M model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). More pages: [docs index](README.md).*

Every option of [`generate.py`](../generate.py), picture and doodle to sprite, palette lock, Sieve redraws, the Safetensors and ONNX file variants, and tilesets. The card's [Quickstart](https://huggingface.co/ThalisAI/solstice-62m-pixel-art#quickstart) has the install and first command; every command here runs from the repository root with the Solstice 62M 1.0 (d62-1224) files, which download on first use.

## Options

[`generate.py`](../generate.py) takes a Safetensors or ONNX file, either your own or a path in this repository such as `pytorch/d62-1224/teacher.safetensors`, which it downloads if you don't have it. Leave it out for the Turbo 20-step model. It returns a 32×32 RGBA Pillow image with binary transparency; palette quantization is recommended before use (`--palette` does it while sampling).

| Option | What it does |
|---|---|
| `--seed` | the starting noise (default 0) |
| `--guidance` | the guidance scale (default 4, usual range 1-7) |
| `--steps`, `--sampler` | default to the checkpoint's own: 30 Heun steps for the Regular model, Euler at the distilled step count for Turbo and Guidance 40-step. `--sampler euler --steps 40` runs the Regular model with the sampler that distillation targets |
| `--scheduler` | `uniform` (default) or `fitted`. See [BNS and fitted schedules](#bns-and-fitted-schedules) for Regular at 11 or 9 steps |
| `--text-encoder` | `prism-60m` (default on the command line and in `generate()`, [Solstice Prism 60M](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b), ungated), a small distilled stand-in for the encoder Solstice was trained with, `t5gemma` ([google/t5gemma-2b-2b-ul2](https://huggingface.co/google/t5gemma-2b-2b-ul2), gated), or `prism-140m` ([Solstice Prism 140M](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b)). Prism needs 1.0–1.4 GB of GPU memory with the image model instead of about 6 GB. Pre-quantised fp8 versions load directly in fp8: `t5gemma-fp8` ([T5Gemma-2b encoder fp8](https://huggingface.co/ThalisAI/solstice-t5gemma-2b-encoder-fp8), a 2.6 GB download, ungated), `prism-60m-fp8` ([74 MB](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b-fp8)) and `prism-140m-fp8` ([162 MB](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b-fp8)); sizes and memory in [Text encoder memory](speed.md#text-encoder-memory). A repo id or local folder of either kind works too |
| `--text-encoder-dtype` | T5Gemma: `bf16` (default on CUDA), `fp32` (default on the CPU) or `fp8` (converted at load, CUDA only). Prism: `fp32` (default) or `bf16`. With a local folder holding a pre-quantised `model_fp8.safetensors`, `fp8` loads that file, on CUDA or the CPU; the `-fp8` aliases need no option |
| `--batch N` | draws N sprites of the prompt in one pass, from seeds `--seed` to `--seed` + N − 1, saved as `<output>-<seed>.png` |
| `--prompts-file` | many prompts, one per line (blank lines and `#` comments skipped), drawn in one process with the model and text encoder loaded once and `--pack` sprites per pass. `--output` is a folder; files are `<line>-<prompt words>-<seed>.png`, and `prompts.jsonl` lists each prompt, seed and file. `--batch N` gives each prompt N seeds. See [Many prompts at once](speed.md#many-prompts-at-once) |
| `--pack N` | with `--prompts-file`: sprites drawn in one pass (default 32) |
| `--compile` | torch engine: `torch.compile` the image model (`default`, `reduce-overhead` or `max-autotune`). Compiling takes about a minute per batch size, so it pays off for hundreds of sprites in one run. Not with `--cuda-graph` |
| `--engine` | what runs the image model: `torch` (PyTorch, the default for `.safetensors`), `onnx` (ONNX Runtime, the default for `.onnx`; see [ONNX](#onnx)) or `flare` ([Solstice 62M Flare](https://github.com/thalismind/solstice-62m-flare), fused kernels for the Turbo and Guidance `.safetensors` files on NVIDIA Blackwell and newer cards under Linux; see [Speed](speed.md)). An engine that cannot run the file type is an error; `flare` falls back to `torch` with a note when the package, card or model is not covered |
| `--cuda-graph` | torch engine: makes Safetensors checkpoints several times faster on CUDA, with identical sprites (see [Speed with Prism](speed.md#speed-with-prism)) |
| `--lora`, `--lora-strength` | apply a LoRA (see [LoRAs](https://huggingface.co/ThalisAI/solstice-62m-pixel-art#loras)) |
| `--init-image`, `--strength` | picture or doodle to sprite: the picture is put on the 32×32 grid and redrawn from `--strength` (default 0.7; lower keeps more of your picture, 1.0 ignores it). Cut the subject out first (transparent background); a picture over 32×32 is shrunk so its long side spans 28 cells, a 32×32 one is used pixel for pixel. See [Picture and doodle to sprite](#picture-and-doodle-to-sprite) |
| `--source-prompt` | with `--init-image`, [invert and redraw](#fireflow-and-inversion-experimental) instead of adding random noise. `--strength` then defaults to 1.0 (full inversion) |
| `--reference-image`, `--reference-until` | draws from noise with your picture as a hint until `t` reaches `--reference-until` (default 0.5; 0.2 for line art). Best for uncoloured line drawings, which it colours from the prompt. Safetensors Regular and Turbo models, and the Regular ONNX export (the Turbo ONNX exports have no input for it) |
| `--tileset` | draws a 16-tile terrain set with the tileset LoRA (see [Tilesets](#tilesets)) |
| `--head` | draw a native 16×16 sprite with one of two heads: `16px` (default) or `16px-atlas` ([16 px sprites](#16-px-sprites)) |
| `--size64` | draw a 64×64 sprite with the experimental 64 px model: `direct` (default) or `hires` ([64 px sprites](#64-px-sprites)) |
| `--control` and the other `--control-...` options | repaint part of a sprite, turn a rough placeholder into a finished one, or follow another sprite's edges, depth, parts, scribble or pose, with a [ControlNet](#controlnet) |
| `--palette` | draws inside a palette instead of quantising afterwards: `pico8`, `gb`, `nes`, `endesga32` or your own `"#rrggbb,#rrggbb,..."`. The default `--palette-mode lock` pulls the sampler's estimate toward the palette from halfway through sampling and snaps every opaque pixel to it at the end; `guide` is a soft pull with no snap, `scheme` leans the sprite's hues toward 2-4 colours you give, `snap` only quantises. `--palette-max-colors 6` keeps the six entries each sprite uses most (cleaner with big palettes); `--palette-outline 0.2` keeps dark outlines black in palettes without black. Two-colour and single-hue palettes (Game Boy) are matched by tone: each sprite's light-to-dark range is spread over the palette's. See [`palette.py`](../palette.py) |

```sh
python generate.py pytorch/d62-1224/student-20-step.safetensors \
  --prompt "a knight in silver armour holding a sword, facing left" --output knight.png --text-encoder prism-60m --batch 8

# many prompts in one run: one per line in prompts.txt, 32 sprites per pass
python generate.py pytorch/d62-1224/student-4-step.safetensors --prompts-file prompts.txt --output sprites/ --text-encoder prism-60m
```

## BNS and fitted schedules

These experimental options are independent. The **sampler** decides how to update the image; the **scheduler** chooses the times at which to evaluate the model. Defaults stay the same: Turbo 20-step with Prism 60M, or 30 Heun steps if you select Regular. To try the short Regular profiles:

```sh
model=pytorch/d62-1224/teacher.safetensors
# BNS on the uniform grid (omitting --scheduler is equivalent)
python generate.py "$model" --prompt "a gold key" --steps 11 --sampler bns --scheduler uniform --output bns.png
# Fitted grid alone, with ordinary Euler updates
python generate.py "$model" --prompt "a gold key" --steps 11 --sampler euler --scheduler fitted --output fitted.png
# Both: BNS coefficients fitted specifically for this grid
python generate.py "$model" --prompt "a gold key" --steps 11 --sampler bns --scheduler fitted --output both.png
```

All three combinations support **11 steps for 19 model calls** (11 conditional + 8 unconditional) or **9 steps for 15 calls** (9 + 6). These are calls per draw including Regular's CFG, not timing or quality claims. The same options work with `--prompts-file`, `generate_sieved.py` (per attempt), and Python's `generate()` and `generate_many()` (`steps=11, sampler="bns", scheduler="fitted"`). For example:

```sh
python generate_sieved.py "$model" --prompt "a gold key" --steps 9 --sampler bns --output keys/
python benchmark.py pytorch/d62-1224 --models teacher --sections sampler --engines torch \
  --sampler-encoder prism-60m --steps 11 --sampler bns --scheduler fitted
```

For `benchmark.py --sections chain`, select `--models teacher --chain-models teacher --encoders prism-60m` instead of the sampler section's engine and encoder options.

**Limits.** Use the original d62-1224 Regular file above (identity checked, not the bf16 or fp8 variants), eager PyTorch, pinned `prism-60m` at its default precision and `--guidance 4`. Plain text to image only: no LoRA, palette, image inputs, inversion, tilesets, Flare, ONNX, CUDA graphs or compilation. Choose `--steps` explicitly. Fitted schedules require explicit `--sampler euler` or `--sampler bns`; they never replace Heun automatically. Keep [regular_sampling.json](../regular_sampling.json) beside `generate.py` when copying the scripts. Profiles use the stored times directly, without extra shifting or interpolation.

**How it works.** Solstice's fitted grid moves interior Euler times to reduce raw RGBA endpoint error against a longer Regular solve from the same noise, keeping the CFG call budget fixed. The BNS adaptation follows [Shaul et al., *Bespoke Non-Stationary Solvers for Fast Sampling of Diffusion and Flow Models*](https://arxiv.org/abs/2403.01329), Eq. 11. Each nonterminal step combines the initial noise and all guided velocities so far, using separate learned coefficients for each fixed grid. Self-conditioning still uses the latest guided clean estimate. The last step is Euler to zero, with no model call at zero. Agreement with the reference does not establish better-looking sprites.

## Text encoders

**For the closest match to training,** use T5Gemma-2b, the encoder Solstice was trained with: sign in to Hugging Face, accept the Gemma terms on the [text encoder's model page](https://huggingface.co/google/t5gemma-2b-2b-ul2), log in locally with `huggingface-cli login` or set `HF_TOKEN`, and add `--text-encoder t5gemma`. It is gated, downloads on first use and needs about 6 GB of GPU memory. Prism sprites usually match its subject and layout and can differ in details and palette. **Without the gated download,** `--text-encoder t5gemma-fp8` fetches [the T5Gemma-2b encoder alone in fp8](https://huggingface.co/ThalisAI/solstice-t5gemma-2b-encoder-fp8): a 2.6 GB ungated download instead of 11 GB, and 2.4 GB of GPU memory for the encoder instead of 4.9 GB in bf16, with a few more pixels changed than bf16 (see [Text encoder memory](speed.md#text-encoder-memory)).

## Generation settings in every PNG

**Generation settings in every PNG.** Each PNG `generate.py` saves (single sprites, `--batch`, `--prompts-file` and tilesets) carries the AUTOMATIC1111 / Forge `parameters` text chunk: the prompt with a `<lora:name:strength>` tag per LoRA, then `Steps`, `Sampler` (`Euler`, `Heun`, `FireFlow` or `BNS`), `Scheduler` for BNS or fitted runs, `CFG scale`, `Seed`, `Size: 32x32`, `Model hash` and `Model`, `Lora hashes`, `Denoising strength` for image to image, `Text encoder` and `Version`. Steps and sampler are the ones the run actually used, so a Turbo 20-step sprite reads `Steps: 20, Sampler: Euler` and the Regular model `Steps: 30, Sampler: Heun`. Hashes are AutoV2 (the first 10 hex characters of the file's SHA-256), which A1111's PNG Info shows and Civitai uses to link an uploaded image to the model and LoRA files. Each file is hashed once and cached by path, size and modification time in `~/.cache/solstice-62m/file-hashes.json` (or under `XDG_CACHE_HOME`). Only file and release folder names go into the image, never paths. `--no-metadata` saves plain PNGs.

## Picture and doodle to sprite

`--init-image` starts from your picture instead of pure noise, so the sprite keeps its shape, pose and colours but is redrawn clean on the 32×32 grid.

```sh
python generate.py pytorch/d62-1224/teacher.safetensors --init-image cat-cutout.png --strength 0.7 \
  --prompt "a tabby cat sitting, side view" --output cat.png --text-encoder prism-60m
```

- **Cut the subject out first** (a transparent background; any background remover works). A picture with a background becomes a filled rectangle.
- **`--strength 0.7`** is a good start: 0.55 keeps a sketch looking like a sketch, 0.85 gives a clean sprite that drifts from your drawing. The prompt should name the subject.
- **Uncoloured line art** stays white at 0.7. Use `--strength 0.85 --reference-image drawing.png --reference-until 0.2` instead, and the prompt's colours fill it in.
- **Rough pen and crayon doodles:** the [Solstice Doodle LoRA](https://huggingface.co/ThalisAI/solstice-doodle-lora) (`--lora doodle.safetensors --lora-strength 0.6`) cleans them up much further than plain image to image.
- Image to image runs `round(steps * strength)` steps, so it is faster than a full draw.
- **Turbo models** (all step counts, 2-step included) do image to image, the reference picture and the Doodle LoRA, but at the same strength they keep more of your picture than the Regular model: add about 0.15 (Turbo `--strength 0.85` is close to Regular 0.7, Turbo 0.95 to Regular 0.85). With the Doodle LoRA, use `--lora-strength 0.6` and `--strength 0.85` on Turbo; below 0.8 the cleaned sprite comes out dark and soft, more so at LoRA strength 1.0. The start need not fall on a Turbo model's own step grid (2-step at 0.7 works). The reference picture needs a Safetensors file; the Turbo ONNX exports have no input for it.

### FireFlow and inversion (experimental)

To edit a sprite, describe the original with `--source-prompt` and the desired result with `--prompt`:

```sh
python generate.py --init-image red.png --source-prompt "a red potion bottle" \
  --prompt "a blue potion bottle" --sampler fireflow --steps 8 --output blue.png
```

The source prompt turns on inversion (`source_prompt=` in Python). The model follows the flow from the picture to noise at guidance 1, then back under the new prompt at `--guidance`. For a reconstruction test, use identical prompts and `--guidance 1`. The seed has no effect. `--strength` sets how far to invert; each direction takes `max(1, round(steps * strength))` steps. A palette or reference picture applies only on the way back.

`--sampler fireflow` selects the [FireFlow solver by Deng et al.](https://arxiv.org/abs/2412.07517), adapted from the [reference implementation](https://github.com/HolmesShuan/FireFlow/blob/main/src/flux/sampling.py) to Solstice's grid, without FLUX attention injection. It predicts each midpoint using the previous midpoint velocity, starting fresh in each direction. Eight steps take nine velocity evaluations per direction, matching nine Euler or five Heun steps here. Regular's CFG can add model calls. Without `--source-prompt`, this changes only the solver, not how a draw starts. Quality gains are unverified, especially for text to image and Euler-distilled students. Not available with `--tileset`.

## Palette lock

`--palette` makes the sampler draw inside a fixed palette (`pico8`, `gb`, `nes`, `endesga32`, or your own `"#rrggbb,#rrggbb,..."`) instead of quantising a finished sprite, which keeps the shading and outline coherent.

```sh
python generate.py pytorch/d62-1224/student-20-step.safetensors \
  --prompt "a potion bottle" --palette pico8 --output potion.png --text-encoder prism-60m
```

- **Defaults** (`--palette-mode lock`) pull the sampler's estimate toward the palette from half-way through sampling (`--palette-start 0.5`), ramping up the strength, then snap every opaque pixel to the palette at the end. `guide` is a soft pull with no snap, `scheme` leans hues toward 2-4 colours you give, and `snap` only quantises afterwards.
- **Two-colour and single-hue palettes** (Game Boy): `--palette-match auto` matches by tone, spreading each sprite's light-to-dark range over the palette.
- **Large palettes:** `--palette-max-colors 6` keeps the six entries each sprite uses most, which is cleaner than letting it use all of them.
- **Outlines:** `--palette-outline 0.2` keeps dark outlines black in palettes that have no black.
- **Dithering** (`--palette-dither`, `snap` mode only) is not recommended.

## ControlNet

`--control` adds one of the [Solstice 62M ControlNets](https://huggingface.co/ThalisAI/solstice-62m-controlnet), small networks for Solstice 62M 1.0. Download the files first:

```sh
hf download ThalisAI/solstice-62m-controlnet --local-dir controlnet
```

**Inpaint** draws something new in an area and keeps every other pixel. Describe the whole new sprite:

```sh
python generate.py --prompt "knight in silver armour, front view" --output knight.png
python generate.py --control controlnet/inpaint.safetensors --control-image knight.png --control-box 0 0 32 13 \
  --prompt "knight in silver armour wearing a golden crown, front view" --output crown.png
```

**Rough** turns a flat, blocky placeholder into a finished sprite with the same layout. Draw the shape in flat colours, and name those colours in the prompt:

```sh
python generate.py --control controlnet/rough.safetensors --control-image placeholder.png \
  --prompt "blue shield with a gold cross, front view" --output shield.png
```

**Edge, depth, segmentation, scribble and pose** draw a new sprite after the one you give:

```sh
python generate.py --control controlnet/edge.safetensors --control-image knight.png \
  --prompt "knight made of blue ice, front view" --output ice.png
```

**From your own outline:** draw black lines on white and add `--control-lines`. One outline gives a whole set of matching objects: see [One outline, a matching set](techniques.md#one-outline-a-matching-set).

**Two or more at once:** give `--control` again, each with its own options after it. The nets add up. Here one small 3D render, 32×32 with a transparent background, gives both the lines and the colours:

```sh
python generate.py --control controlnet/edge.safetensors --control-image render.png \
  --control controlnet/rough.safetensors --control-image render.png \
  --prompt "small house with cream walls, a red roof and a brown door, three-quarter view" --output house.png
```

- Start with each net's usual strength. In our tuning test, half strengths were mostly worse.
- Name only what this view shows.
- Only one of the nets can be an inpaint net.

**All of them in one file:** `all-in-one.safetensors` reads every kind but palette. Use it if you want one download of 71 MB, or often give two maps: it reads both in one pass. Say which kind each map is:

```sh
# one map
python generate.py --control controlnet/all-in-one.safetensors --control-kind edge --control-image knight.png \
  --prompt "knight made of blue ice, front view" --output ice.png

# two maps, read together
python generate.py --control controlnet/all-in-one.safetensors --control-kind edge --control-image render.png \
  --control controlnet/all-in-one.safetensors --control-kind rough --control-image render.png \
  --prompt "small house with cream walls, a red roof and a brown door, three-quarter view" --output house.png
```

- **It is about level with the separate nets, not better.** It follows a scribble or a segmentation map slightly less closely.
- **Strength:** two maps share one, so give `--control-strength` once. Default for one map: 0.6 for edge, 0.8 for inpaint and depth, 1.0 for rough, 1.2 for scribble, segmentation and pose. For two maps: 1.0, or 1.2 if one is a pose.
- **Give two maps that fit together.** If they disagree, stray pieces can be left in the sprite.
- Three maps work too, but we didn't test that.

**From a finished map:** use `--control-map pose.png` instead of `--control-image`. It works with every net. The map is a 32×32 PNG in the net's own colours, which are the same as in our [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#controlnet). Ready-made pose and depth maps are in the [control map library](https://huggingface.co/datasets/ThalisAI/solstice-62m-control-maps).

| Option | What it does |
|---|---|
| `--control` | the ControlNet file. Its kind is read from the file. Can be given more than once |
| `--control-kind` | all-in-one net only: which kind of map this is |
| `--control-image` | your sprite: a 32×32 PNG with a transparent background. The map is made from it. For rough, your placeholder, without an outline |
| `--control-map` | a finished map instead of `--control-image` |
| `--control-lines` | edge and scribble only: the picture is a line drawing, dark lines on white or transparent. What the lines close off is filled first. **Without it, lines on a transparent background give hollow sprites, and no error** |
| `--control-mask` or `--control-box` | inpaint only: the area to redraw, as a 32×32 picture (white is redrawn) or as a box: left, top, right and bottom in pixels |
| `--control-colours` | palette only: 4 to 16 colours, a preset name or `"#rrggbb,#rrggbb,..."`. Or give `--control-image` to take a sprite's main colours |
| `--control-strength` | default: 0.6 for inpaint, edge and depth, 1.2 for segmentation, scribble, palette and rough, 1.0 for pose. The all-in-one net has [its own](#controlnet) |
| `--control-start` and `--control-end` | the part of the drawing in which the net works, from 0 (the first step) to 1 (the last). Default: all of it |

- **For exact colours,** use [`--palette`](#palette-lock), not the palette net. It works together with the other nets; with inpaint it only changes the area.
- **Rough takes its colours mostly from the prompt.** Without them it keeps the layout but often picks other colours. To keep the placeholder's own colours more closely, use [`--init-image`](#picture-and-doodle-to-sprite), which looks less finished.
- **Depth, segmentation and pose** download a small extra model that makes the map. Pose also needs `scipy`.
- **Works with** `--batch`, `--prompts-file`, `--lora`, and Regular as well as Turbo. It needs a `.safetensors` model of 1.0 and the torch engine, without `--compile`, `--cuda-graph`, BNS or fitted schedules.
- **In Python:** `generate(prompt, control=solstice_control.make_control("inpaint.safetensors", image="knight.png", box=(0, 0, 32, 13)))`. For several nets, give a list. `make_control` also takes `kind="edge"` for the all-in-one net, and `map="pose.png"` for a finished map.

How the nets work and how they were tested: [the ControlNet research page](https://github.com/thalismind/solstice-62m/tree/main/research/controlnet).

## Redraw likely defects with Sieve

[`generate_sieved.py`](../generate_sieved.py) draws sprites like `generate.py --prompts-file`, scores each one with [Solstice Sieve](https://huggingface.co/ThalisAI/solstice-sieve), and redraws only the sprites Sieve scores at or above `--threshold` (default 0.95), each time with a fresh seed, up to `--retries` times (default 3). Sieve's `rank.py` and the Residual 05 weights (its default version) download from Hugging Face at a pinned revision on first use (a few MB), and sprites are scored by `rank.py`'s own loader, so the scores match `python rank.py` on the saved files.

```sh
python generate_sieved.py pytorch/d62-1224/student-8-step.safetensors --prompts-file prompts.txt \
  --output sieved/ --text-encoder prism-60m --batch 4
```

**What the score is.** Sieve ranks sprites by how likely a reviewer is to drop them (a fragment, a cut-off subject, an unreadable shape, a tile, several unrelated objects). It is a ranking aid, not a calibrated probability and not a quality check: a sprite below the threshold is not approved art, and a high score is a reason to look, not proof of a defect. Sieve is made for ordering review, not for deleting sprites unattended: on art that is already fairly clean, most sprites above 0.95 turn out fine, so look at `review/` before discarding anything. Treat `--threshold` as a review setting and tune it on your own prompts. Nothing is deleted or hidden: every attempt is kept, and slots that never get below the threshold are copied to `review/` and listed in `review.jsonl`, not dropped.

| Option | What it does |
|---|---|
| `--prompt`, `--prompts-file` | one prompt, or one per line (blank lines and `#` comments skipped) |
| `--batch N` | sprites (slots) per prompt (default 1) |
| `--pack N` | sprites drawn and scored in one pass (default 64) |
| `--threshold` | redraw a slot while its score is at or above this (default 0.95) |
| `--retries` | redraws per slot after the first draw (default 3; `0` draws and scores once) |
| `--seed` | attempt `a` of slot `i` uses seed `--seed + i + a × slots`, so no two attempts share a seed |
| `--sieve` | a local copy of the Sieve repository instead of the download (`rank.py` and the `residual05` folder) |
| `--sieve-backend` | `torch` (default, `residual05/pytorch/fp32/model.safetensors`) or `onnx` (`residual05/onnx/fp32/model.onnx`, needs `onnxruntime`); Sieve runs on the CPU |
| `--sieve-mirror` | average each score with the left-right mirror's (`rank.py --mirror`) |
| `--steps`, `--sampler`, `--scheduler`, `--guidance`, `--device`, `--text-encoder`, `--text-encoder-dtype`, `--engine`, `--cuda-graph`, `--compile`, `--lora`, `--lora-strength` | as in `generate.py` |

`--output` must be a new folder. It gets:

| Path | Contents |
|---|---|
| `attempts/<slot>-<attempt>.png` | every sprite drawn, first draws and redraws alike |
| `attempts.jsonl` | one line per attempt: `slot`, `prompt`, `attempt`, `seed`, `file`, `score`, `threshold`, `status` (`passed`, `retry` or `review`), `copied_to` on `passed` and `review` rows, and `warning` when `rank.py` gives one (a sprite with no transparent pixels, or a fully transparent one) |
| `passed/<slot>.png` | the attempt that scored below the threshold |
| `review/<slot>.png` | for slots still at or above it after the last retry, their lowest-scoring attempt |
| `review.jsonl` | one line per review slot: `slot`, `prompt`, `file`, `best_attempt`, `best_score`, `threshold` and `attempts` (the `attempt`, `seed`, `score` and `file` of each) |
| `run.json` | the settings, the Sieve revision and the passed and review counts |

The script exits with status 3 when `review/` is not empty, so a batch script can tell.

- **Redraws change the sprite.** A redraw is a new seed of the same prompt, not a repair; a prompt that keeps scoring high may need rewording rather than more retries.
- **Sieve can be wrong both ways.** It misses some defects and flags some good sprites, and its labels reflect one data set's review rules, which may not be yours. Look at `passed/` as well as `review/` before using the sprites.
- **Cost.** Each retry draws again only the slots still above the threshold; scoring is a small CNN on the CPU.

More techniques (sliders, style LoRAs, idle loops, walk cycles, turnarounds, equipment swaps), with Regular and Turbo settings for each: [techniques cookbook](techniques.md). There is also an [experimental 64 px head](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental) that redraws a 32 px sprite at 64×64 (a modest step over a 2× enlargement), and an [experimental 64 px model](https://huggingface.co/ThalisAI/solstice-62m-64px-experimental) that draws 64×64 sprites straight from text: see [64 px sprites](#64-px-sprites). Two [16 px heads](https://huggingface.co/ThalisAI/solstice-62m-head16) draw native 16×16 sprites straight from text: see [16 px sprites](#16-px-sprites).

## 16 px sprites

`--head` draws a native 16×16 sprite instead of a 32×32 one, with a small head around the Regular model. There are two heads to choose from, in the [16 px head repository](https://huggingface.co/ThalisAI/solstice-62m-head16), which shows both side by side:

| `--head` | Name | Trained on |
|---|---|---|
| `16px` (also when you give no name) | downscale head | 32 px sprites reduced to 16 px and redrawn at that size |
| `16px-atlas` | Atlas head | sprites drawn at 16 px from the start, from [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m) |

```sh
python generate.py --head 16px --prompt "red apple with a green leaf" --output apple16.png
python generate.py --head 16px-atlas --prompt "red apple with a green leaf" --output apple16-atlas.png
```

- **Downloads:** the head and the Regular model download on first use. `--head` also takes the path of [a head you trained](training-heads.md).
- **Settings:** 30 Heun steps and guidance 4 (`--steps` and `--guidance` change them), then near-duplicate colours are merged.
- **Works with** `--batch`, `--prompts-file`, `--lora` with a LoRA for the Regular model, and every `--text-encoder`. The heads were trained with T5Gemma. Sprites are drawn one at a time.
- **Does not work with** Turbo, Guidance or ONNX files, palettes, image to image, ControlNets, tilesets, `--cuda-graph`, `--compile` or Flare.
- **In Python:** `generate(prompt, head="16px-atlas")`.

## 64 px sprites

`--size64` draws a 64×64 sprite with the [experimental 64 px model](https://huggingface.co/ThalisAI/solstice-62m-64px-experimental): the Regular model trained further on 64×64 sprites, with its positions stretched over the larger canvas.

| `--size64` | What it does |
|---|---|
| `direct` (also when you give no method) | draws the sprite at 64×64 from noise. This is what the model is best at |
| `hires` | the Regular model draws the 32×32 sprite, which is doubled and partly drawn again at 64×64. Keeps the pose of the 32×32 sprite; close to what the plain model gives this way |

```sh
python generate.py --size64 --prompt "grey owl with yellow eyes perched on a brown branch, front view" --output owl64.png
python generate.py --size64 hires --prompt "grey owl with yellow eyes perched on a brown branch, front view" --output owl64-hires.png
```

- **Downloads:** the 64 px model downloads on first use, and `hires` needs the Regular model too. A 64 px model you trained with [`train_model.py --size 64`](fine-tuning.md#other-sizes) works as the checkpoint.
- **Settings:** 30 Heun steps and guidance 4 (`--steps` and `--guidance` change them). A 64×64 canvas has four times the pixels of a 32×32 one, so each step is more work.
- **Works with** `--batch`, `--prompts-file` and every `--text-encoder`. The pictures on its card use Prism 60M. Sprites are drawn one at a time.
- **Does not work with** LoRAs, Turbo or Guidance files, palettes, image to image, ControlNets, heads, tilesets, `--cuda-graph`, `--compile` or Flare.
- **In Python:** `generate(prompt, size64="direct")`.

`hires` is the usual [hires fix](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features#hires-fix), with the sprite doubled by [Scale2x](https://www.scale2x.it/algorithm). The code is in [`solstice_64.py`](../solstice_64.py).

## Using diffusers

The repository also loads as a [diffusers](https://github.com/huggingface/diffusers) pipeline (diffusers 0.35 or newer, transformers 5 or newer). `trust_remote_code=True` is needed because the model and sampler are this repository's own code: [`solstice_pipeline.py`](../solstice_pipeline.py) and [`transformer/`](../transformer).

```python
import torch
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained("ThalisAI/solstice-62m-pixel-art", trust_remote_code=True)

# four seeds of one prompt: the sprites generate.py --seed 42 --batch 4 draws
images = pipe("a red potion bottle", num_images_per_prompt=4,
              generator=[torch.Generator().manual_seed(42 + i) for i in range(4)]).images

pipe.load_checkpoint("student-8-step")   # or student-4-step, student-2-step, guidance-40-step, teacher (Regular)
pipe.set_text_encoder("prism-140m")      # or t5gemma (gated), or a repository id or folder
pipe.load_lora_weights("ThalisAI/solstice-gold-lora", strength=1.0)
gold = pipe("solid gold, orange cat, sitting, front view", generator=torch.Generator().manual_seed(42)).images[0]
pipe.unload_lora_weights()
```

- **Defaults:** Turbo 20-step, Prism 60M, guidance 4 (`guidance_scale`), and the checkpoint's own steps and sampler (`num_inference_steps` changes the steps). `load_checkpoint` takes the names of the files in `pytorch/d62-1224/`, and `bf16/student-8-step` for the smaller download.
- **Prompts** get the same `pixel art, 32px, ` template and the same `(word:1.3)` weights as `generate.py`.
- **LoRAs** are merged into the model at the strength you give; calls add up, and `unload_lora_weights()` removes them all. They must be made for the same release as the checkpoint. The PEFT functions (`set_adapters`, `fuse_lora`) do not apply to them.
- **Precision:** fp32 on the CPU and bf16 autocast on CUDA, like `generate.py`. `dtype=torch.bfloat16` (`torch_dtype` on older diffusers versions) halves the weights' memory; fp16 is not supported.
- **Not in the pipeline:** image to image, palette lock, tilesets, ONNX and the fp8 files. Use `generate.py` for those. A copy written with `save_pretrained` does not load again on its own, and `use_safetensors=True` is refused by diffusers, because the pipeline reads its weights from `pytorch/`; leave it out (Safetensors files are used either way).

## Model files: fp32, bf16 and fp8 Safetensors

The model table with every download link is in the card under [Pick a model](https://huggingface.co/ThalisAI/solstice-62m-pixel-art#pick-a-model).

**The beta's step ladder is still here.** 1.0 recommends the 40 → 20 → 8 → 4 → 2 ladder. The 10-step and 5-step students from the beta-style ladder (40 → 20 → 10 → 5) were distilled for 1.0 too and are in this repository for workflows that expect them: [Turbo 10-step](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1224/student-10-step.safetensors) ([ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/tree/main/onnx/d62-1224/student-10-step)) and [Turbo 5-step](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1224/student-5-step.safetensors) ([ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/tree/main/onnx/d62-1224/student-5-step)), each also in `bf16/`.

**bf16 Safetensors: half the download, same output.** Each model also comes as a bf16 file in `pytorch/d62-1224/bf16/` with the same name: 126-127 MB instead of 246-247 MB, as with the beta. Its Linear and convolution weights are bf16 and its norm weights, gates and embeddings stay fp32, which is exactly what PyTorch's bf16 autocast does with the fp32 file, so on CUDA `generate.py` and the ComfyUI nodes draw the same sprites pixel for pixel (checked on all eight 1.0 models, 36 prompts × 4 seeds: all 144 sprites identical for each; the beta was checked on its six models, 8 prompts × 2 seeds). It loads with no options: `python generate.py pytorch/d62-1224/bf16/student-20-step.safetensors --prompt ...`. On the CPU, which computes in fp32, shading shifts slightly: on 1.0's Turbo 20-step and 2-step (same 144 sprites) about 16% of pixels changed, by less than 1 of 255 on average, and about 0.03% flipped between transparent and opaque (19% and under 1 of 255 on the beta), far less than the gap between bf16 and fp32 compute.

**fp8 Safetensors: about half again.** `pytorch/d62-1224/fp8/` holds weight-only fp8 copies of every model: 64 MiB instead of 121 MiB for bf16. Linear and conv weights are stored as float8_e4m3fn with one scale per output row, the same scheme as the fp8 text encoders. `generate.py` loads them like any other `.safetensors` file and turns the weights back into fp32 at load, so they need PyTorch 2.1 or newer but no fp8 support on the GPU. They save download and disk space only: GPU memory and speed are the same as bf16. On the 36 everyday prompts × 4 seeds, every fp8 sprite has the same subject, pose and palette as its bf16 sprite, with a few shading pixels changed: 98.9–99.2% silhouette overlap and a mean RGB difference of 0.006–0.008 /255 for the Guidance and Turbo models, and 98.6% and 0.012 for the Regular model. Make them with `python release_model.py fp8 pytorch/<release>/*.safetensors --out pytorch/<release>/fp8`; see [fp8 generator files](fp8-generator.md).

Times are for one sprite at batch 1 in PyTorch (bf16, eager) on an RTX PRO 5000 Blackwell, with ONNX fp32 on the same card in brackets; `--cuda-graph` makes batch 1 about 7x faster (Turbo 20-step 0.18 s); batches are much faster per sprite (see Speed). Guidance 40-step and the Turbo models take the guidance scale `w` as an input and run one forward per step. bf16 ONNX runs on CUDA only; fp32, bf16w (bf16 weights, fp32 compute) and int8 also run on CPU.

## ONNX

Each ONNX file is one model forward (opset 18, dynamic batch); `generate.py` runs the sampling loop and the text encoder around it (`--engine onnx`, picked automatically for an `.onnx` file). It needs `onnxruntime` (CPU) or `onnxruntime-gpu` (CUDA).

```sh
python generate.py onnx/d62-1224/student-20-step/bf16w.onnx --prompt "a red potion bottle" --output potion.png --text-encoder prism-60m
```

| Variant | Size | Runs on | Accuracy |
|---|---:|---|---|
| fp32 | 252 MB | CPU, CUDA | matches PyTorch almost exactly |
| bf16 | 128 MB | CUDA only | a small colour drift, about the same as PyTorch in bf16 |
| bf16w (bf16 weights, fp32 compute) | 128 MB | CPU, CUDA | a smaller colour drift |
| int8 (dynamic) | 73 MB | CPU | drifts visibly |

Inputs are `x` `[B,4,32,32]`, `t` `[B]`, `pool` `[B,2304]`, `tokens` `[B,64,2304]`, `mask` `[B,64]`, and `w` `[B]` (guidance scale). Output is velocity `v` `[B,4,32,32]`. Students and the guidance model run without self-conditioning, so they have no `sc` input. The teacher takes one more input, `sc` `[B,4,32,32]`: the previous evaluation's x0 estimate (zeros at the first), which `generate.py` feeds. The loop counts are baked into each graph. An ONNX file carries no sampler settings: as with r80-1202, `generate.py` takes them from `config.json` (the teacher: 30 Heun steps, CFG 4) and from the file's folder name (`student-N-step`: N Euler steps; `guidance-40-step`: 40), so keep the folder names when you copy the files.

## LoRAs

![Twelve captions at one seed under eleven LoRA triggers: gold, ice, two rarity tiers, tarot card, white outline, film, watercolour, cyberpunk, alien vines and spectral](../images/lora-showcase.png)

*Solstice 62M 1.0 with the LoRAs retrained for 1.0. The same twelve captions and seed in every row. The top row is Solstice 62M alone; each row below loads one LoRA at strength 1.0 and puts its trigger in front of the caption: [Gold](https://huggingface.co/ThalisAI/solstice-gold-lora), [Ice](https://huggingface.co/ThalisAI/solstice-ice-lora), [Rarity](https://huggingface.co/ThalisAI/solstice-rarity-lora) (two of its four tiers), [Tarot](https://huggingface.co/ThalisAI/solstice-tarot-lora), [White Outline](https://huggingface.co/ThalisAI/solstice-white-outline-lora), [Film](https://huggingface.co/ThalisAI/solstice-film-lora), [Watercolour](https://huggingface.co/ThalisAI/solstice-watercolour-lora), [Cyberpunk](https://huggingface.co/ThalisAI/solstice-cyberpunk-lora), [Alien Vines](https://huggingface.co/ThalisAI/solstice-alien-vines-lora) and [Spectral](https://huggingface.co/ThalisAI/solstice-spectral-lora).*

A growing set of LoRAs is published for Solstice 62M (styles and materials, characters, holiday, tools and sliders), each in its own repository with its trigger, example sheets and training recipe. Load one with `--lora`, put its trigger in the prompt, and set `--lora-strength` (many work as a slider from 0.25 to 1.0). A few to start with:

| LoRA | What it draws |
|---|---|
| [Portrait](https://huggingface.co/ThalisAI/solstice-portrait-lora) | head-and-shoulders portraits: describe a character, name an expression and a direction |
| [Tileset](https://huggingface.co/ThalisAI/solstice-tileset-lora) | 16-tile Wang terrain sets from two material names (see [Tilesets](#tilesets)) |
| [Rarity](https://huggingface.co/ThalisAI/solstice-rarity-lora) | item rarity glows, four tiers in one LoRA: common, rare, epic and legendary |
| [Gold](https://huggingface.co/ThalisAI/solstice-gold-lora) | put `solid gold` in front of any caption and the sprite is drawn in gold, whatever colours the caption names; strength 0.25 to 1.0 works as a slider |
| [Doodle](https://huggingface.co/ThalisAI/solstice-doodle-lora) | turns a rough doodle or cut-out picture into a clean sprite with `--init-image` (no trigger word; see [Picture and doodle to sprite](#picture-and-doodle-to-sprite)) |
| [Popeye](https://huggingface.co/ThalisAI/solstice-popeye-lora) | a character LoRA from 18 sprites of public-domain cartoons; the recipe is in [Character LoRAs](character-lora.md) |

**[Browse every LoRA for Solstice 62M on Hugging Face](https://huggingface.co/models?other=base_model:adapter:ThalisAI/solstice-62m-pixel-art)**, including styles, materials and characters. Every LoRA has a 1.0 version, the file at the top of its repository, which works with the 1.0 weights (`pytorch/d62-1224/`); the beta versions are in each repository's `d62-1211/` folder.

![The Portrait LoRA on the Regular model: eight characters, each in eight expressions and four directions](https://huggingface.co/ThalisAI/solstice-portrait-lora/resolve/main/images/test-grid.png)

*The Portrait LoRA on the d62-1211 beta Regular model (the 1.0 version is the file at the top of its repository). One seed per row; only the expression and direction words change across it.*

```sh
python generate.py pytorch/d62-1224/teacher.safetensors --lora path/to/portrait.safetensors \
    --prompt "portrait, adult woman, pale skin, long silver hair, black pointed hat, purple robe, smiling, front view, facing the viewer" \
    --output witch-smiling.png --text-encoder prism-60m
```

LoRAs are trained on a release's Regular model and also work on its Turbo models. **A LoRA fits only the release it was trained on:** LoRAs trained on the d62-1211 beta need the beta's weights in `pytorch/d62-1211/` (see [d62-1211](older-releases.md#d62-1211-beta)), and the l62-1204 LoRAs in `loras/l62-1204/` need the l62-1204 weights (see [l62-1204](older-releases.md#l62-1204-alpha-3)).

To train one, see [Train your own LoRA](lora-quickstart.md).

## Tilesets

The tileset adapter at the top of the LoRA repository is trained for 1.0 (use it with `pytorch/d62-1224/teacher.safetensors`); the beta adapter is in its `d62-1211/` folder, and the alpha adapter, for l62-1204, is in the LoRA repository's `l62-1204/` folder.

The [Solstice Tileset LoRA](https://huggingface.co/ThalisAI/solstice-tileset-lora) turns two material names into a 16-tile Wang tileset: 32×32 terrain tiles that join in any map. It also works on materials it never saw in training.

![Random maps, each built from one tileset drawn by the Solstice Tileset LoRA](https://huggingface.co/ThalisAI/solstice-tileset-lora/resolve/main/images/maps.png)

*Each map is built at random from one generated 16-tile set.*

Download `tileset.safetensors` from the LoRA's repository, and [`tileset.py`](../tileset.py) and the Regular model from this one, then:

```sh
python generate.py pytorch/d62-1224/teacher.safetensors --lora path/to/tileset.safetensors \
  --tileset "gold coins" "red velvet fabric" --output gold-on-velvet
```

It writes `tile0.png` to `tile15.png`, a `sheet.png` of all 16 and a `map.png` built at random from them into the output folder. The first material fills the corners set in each tile's number, the second the rest.

- **`--tileset-mode sheet`** (default) draws all 16 tiles together on one wrap-around sheet; **`compose`** rebuilds the mixed tiles from the pixels of the two single-material tiles; **`plain`** keeps each tile as the LoRA draws it. The LoRA's card shows what each is good for.
- **Use the Regular model.** The Turbo models follow the corner layout less well with this LoRA.
- **In ComfyUI,** the Pixel Art Tileset Sampler node of [Pixel Art Nodes](https://github.com/thalismind/comfyui-pixel-art-nodes) draws the same sets from the same seed.
