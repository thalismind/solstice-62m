# Older releases

The releases before 1.0 (d62-1224, the Christmas edition), kept for reference: the d62-1211 beta and the three alphas. Their files are still in the repository under each release's own folder, and [`generate.py`](../generate.py) still runs them. For the current model, see the [model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art).

- [d62-1211](#d62-1211-beta): the beta, same architecture as 1.0, older data and captions
- [l62-1204](#l62-1204-alpha-3): alpha 3, same size as the beta, older data and captions, decoder run once
- [r80-1202](#r80-1202-alpha-2): alpha 2, 73.1M parameters
- [s80-1201](#s80-1201-alpha-1): alpha 1, 76.6M parameters

## d62-1211 (beta)

The beta, replaced by 1.0 (d62-1224, the Christmas edition): the same 61.6M architecture (looped core and looped decoder), trained on the older, smaller set of sprites. Its files stay where they were: `pytorch/d62-1211/` (with `bf16/`), `onnx/d62-1211/<model>/` and `configs/d62-1211.json`, and LoRAs trained on it need these weights. This section is the beta's model card as it was, with links pointing back into the repository.

### d62-1211 showcase

![36 everyday sprites from the Solstice 62M d62-1211 Turbo 20-step model](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/showcase-d62-1211-everyday.png)

*Turbo 20-step, seed 42 for every prompt, nothing cherry-picked. Prompts: [`prompts/everyday-36.txt`](../prompts/everyday-36.txt).*

![The Regular model and Turbo 20-, 10-, 5- and 2-step drawing the same three prompts from the same noise, in real time: static that resolves into the sprite](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/realtime-noisy-d62-1211.gif)

*Same prompts, same starting noise, played in real time (PyTorch, one sprite at a time, on one GPU). Each frame is the noisy sample after that step.*

<details><summary>The same run, showing the model's guess at the finished sprite</summary>

![The same real-time run, showing the model's guess at the finished sprite after each step](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/realtime-d62-1211.gif)

*Each frame is the model's current guess at the finished sprite. The shape settles within the first quarter of the steps; colour and detail settle after.*

</details>

![Sixteen bare names, four seeds each, from Turbo 20-step](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/prompting-short-d62-1211.png)

*Sixteen bare names ("knight", "slime", "house"...), seeds 42-45, nothing cherry-picked.*

![Six pairs of prompts that swap colours or materials, from Turbo 20-step](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/prompting-colours-d62-1211.png)

*Six pairs that swap colours or materials, seed 42, nothing cherry-picked. Prompts: [`prompts/prompting-colours.txt`](../prompts/prompting-colours.txt).*

![One corgi in six facings and one sword in six pointing directions, from Turbo 20-step](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/prompting-directions-d62-1211.png)

*One corgi and one sword, with only the direction words changed, seed 42, nothing cherry-picked. All twelve follow the prompt. Prompts: [`prompts/prompting-directions.txt`](../prompts/prompting-directions.txt).*

### d62-1211 models

One Regular model and five models distilled from it, each as Safetensors (fp32 and bf16) and ONNX. **Turbo models are the lower-step students** distilled from the Regular model, their teacher. The technical sections use teacher and student. File names keep `teacher` and `student-N-step`.

| Model | Use it for | Sampler | One sprite | Safetensors | ONNX |
|---|---|---|---:|---|---|
| **Turbo 20-step** | **Balance: start here** | 20 Euler steps | 1.28 s (0.48 s ONNX) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/student-20-step.safetensors) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/bf16/student-20-step.safetensors) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-20-step/fp32.onnx) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-20-step/bf16.onnx) · [bf16w](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-20-step/bf16w.onnx) · [int8](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-20-step/int8_dynamic.onnx) |
| Regular | Best quality | 30 Heun steps, CFG 4 | 6.60 s (2.45 s ONNX) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/teacher.safetensors) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/bf16/teacher.safetensors) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/teacher/fp32.onnx) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/teacher/bf16.onnx) · [bf16w](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/teacher/bf16w.onnx) · [int8](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/teacher/int8_dynamic.onnx) |
| Turbo 10-step | Speed | 10 Euler steps | 0.65 s (0.24 s ONNX) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/student-10-step.safetensors) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/bf16/student-10-step.safetensors) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-10-step/fp32.onnx) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-10-step/bf16.onnx) · [bf16w](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-10-step/bf16w.onnx) · [int8](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-10-step/int8_dynamic.onnx) |
| Turbo 5-step | Fast; softer than Turbo 20-step | 5 Euler steps | 0.33 s (0.12 s ONNX) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/student-5-step.safetensors) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/bf16/student-5-step.safetensors) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-5-step/fp32.onnx) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-5-step/bf16.onnx) · [bf16w](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-5-step/bf16w.onnx) · [int8](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-5-step/int8_dynamic.onnx) |
| Turbo 2-step | Previews and bulk drafts; rougher than Turbo 5-step | 2 Euler steps | 0.13 s (0.048 s ONNX) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/student-2-step.safetensors) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/bf16/student-2-step.safetensors) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-2-step/fp32.onnx) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-2-step/bf16.onnx) · [bf16w](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-2-step/bf16w.onnx) · [int8](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/student-2-step/int8_dynamic.onnx) |
| Guidance 40-step | The Regular model with CFG distilled in: the step between Regular and Turbo | 40 Euler steps | 2.55 s (0.99 s ONNX) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/guidance-40-step.safetensors) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/bf16/guidance-40-step.safetensors) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/guidance-40-step/fp32.onnx) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/guidance-40-step/bf16.onnx) · [bf16w](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/guidance-40-step/bf16w.onnx) · [int8](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1211/guidance-40-step/int8_dynamic.onnx) |

**bf16 Safetensors: half the download, same output.** Each model also comes as a bf16 file in `pytorch/d62-1211/bf16/` with the same name: 121-122 MB instead of 236 MB. Its Linear and convolution weights are bf16 and its norm weights, gates and embeddings stay fp32, which is exactly what PyTorch's bf16 autocast does with the fp32 file, so on CUDA `generate.py` and the ComfyUI nodes draw the same sprites pixel for pixel (checked on all six models, 8 prompts × 2 seeds). It loads with no options: `python generate.py pytorch/d62-1211/bf16/student-20-step.safetensors --prompt ...`. On the CPU, which computes in fp32, shading shifts slightly: on Turbo 20-step and 2-step about 19% of pixels change, by less than 1 of 255 on average, far less than the gap between bf16 and fp32 compute.

Times are for one sprite at batch 1 in PyTorch (bf16, eager) on an RTX PRO 5000 Blackwell, with ONNX fp32 on the same card in brackets; `--cuda-graph` makes batch 1 about 7x faster (Turbo 20-step 0.18 s); batches are much faster per sprite (see Speed). Guidance 40-step and the Turbo models take the guidance scale `w` as an input and run one forward per step. bf16 ONNX runs on CUDA only; fp32, bf16w (bf16 weights, fp32 compute) and int8 also run on CPU.

### d62-1211 gallery

![144 sprites from the Solstice 62M d62-1211 Turbo 20-step model](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/gallery-d62-1211-student-20-step.png)

*144 sprites from Turbo 20-step: seed 42 for every prompt, guidance 4, nothing cherry-picked or re-rolled. Prompts: [`prompts/gallery-144.txt`](../prompts/gallery-144.txt).*

[`showcase.py`](../showcase.py) draws these sheets for any checkpoint, from a file with one `Label | prompt` per line:

```sh
python showcase.py pytorch/d62-1211/student-20-step.safetensors --prompts prompts/gallery-144.txt --out gallery.png
```

<details>
<summary>The 36 fantasy subjects of the earlier releases, and their prompts</summary>

![Solstice 62M d62-1211 showcase: 36 sprites from Turbo 20-step](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/showcase-d62-1211-student-20-step.png)

`python showcase.py <checkpoint> --out sheet.png` draws this sheet (20 Euler steps, guidance 4, seed 42). `--prompts nyx` uses the older short prompts for the same subjects instead.

| Subject | Prompt |
|---|---|
| Christmas Tree | green christmas tree with a gold star on top, red and gold ornaments and a brown trunk, front view |
| Golden Crown | gold crown with five points and red gems set in the band, front view |
| Dragon Sword | steel sword with a flaming orange blade, a brown leather grip and a gold dragon-head crossguard, pointing up-right |
| Lavender Shield | round shield with lavender and white stripes, a dark iron rim and a central boss, front view |
| Haunted Armor | empty suit of dark grey scale armour with glowing green eyes inside the helmet, standing, front view |
| Mana Potion | round glass flask of glowing blue liquid with a cork stopper and a white shine on the glass, front view |
| Health Potion | round glass flask of red liquid with a cork stopper and a white shine on the glass, front view |
| Battleaxe | steel battleaxe with a curved double blade and a long wooden handle wrapped in brown leather, pointing up-right |
| Poison Dagger | short steel dagger with a dripping green blade and a black grip, pointing up-right |
| Elven Bow | curved wooden longbow with gold leaf carvings and a pale string, upright, string on the left |
| Steel Helmet | steel knight helmet with a closed visor and two white wings on the sides, three-quarter view, facing front-left |
| Golden Chalice | gold chalice with a wide cup, a thin stem and red gems around the rim, front view |
| Slime Monster | round green slime monster with two black eyes and a wide smile, a white shine on top, front view |
| Baby Dragon | young red dragon with small wings, a cream belly and short horns, sitting, three-quarter view, facing front-left |
| Shadow Wizard | elderly wizard with a long white beard, a purple robe and pointed hat, holding a wooden staff, front view |
| Skeleton Warrior | skeleton warrior with a rusty sword, a round wooden shield and a torn dark cape, standing, side view, facing left |
| Cool Cat | orange cat wearing black sunglasses, sitting, front view, facing the viewer |
| Treasure Chest | wooden treasure chest with gold bands, open and full of gold coins, three-quarter view, facing front-left |
| Crystal Ball | clear crystal ball with a purple glow inside, on a bronze stand with three feet, front view |
| Spooky Ghost | white ghost with a wavy tail, two black eyes and an open mouth, floating, front view |
| Snowy Owl | white owl with black flecks and yellow eyes, perched, front view, facing the viewer |
| Arctic Fox | white fox with a fluffy tail and dark eyes, sitting, side view, facing left |
| Retro Robot | grey boxy robot with an antenna, round blue eyes and red buttons on its chest, standing, front view |
| Jack-o'-Lantern | orange carved pumpkin with a glowing face, triangle eyes and a jagged grin, a green stem, front view |
| Ramen Bowl | white bowl of ramen with noodles, a halved egg, green onions and steam rising, front view |
| Grandfather Clock | tall wooden grandfather clock with a white clock face and a gold pendulum, front view |
| Red Armchair | red velvet armchair with rolled arms and short wooden legs, three-quarter view, facing front-left |
| Starfighter | white starfighter spaceship with a blue cockpit, red stripes and two engines, pointing up-right |
| Golden Key | gold key with a round bow and a toothed bit, diagonal, pointing down-right |
| Pink Donut | round donut with pink frosting and colourful sprinkles, front view |
| Tavern Mug | wooden mug with iron bands and a handle, full of foaming beer, side view, handle on the right |
| Spellbook | brown leather spellbook with a gold emblem on the cover and a red ribbon bookmark, closed, front view |
| Campfire | campfire with crossed brown logs, orange and yellow flames and a ring of grey stones, front view |
| Arcade Cabinet | red arcade cabinet with a glowing blue screen, a joystick and two buttons, three-quarter view, facing front-left |
| Blue Diamond | faceted blue diamond with a white shine, front view |
| Christmas Gift | gift box wrapped in gold paper with a red ribbon and a red bow on top, front view |

</details>

<details><summary>The same 144 prompts on l62-1204, for comparison</summary>

![The 144 gallery prompts on l62-1204 Turbo 20-step, same seed](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/gallery-l62-1204-student-20-step.png)

</details>

### d62-1211 speed

Measured on an NVIDIA RTX PRO 5000 Blackwell (48 GB) with PyTorch 2.15, CUDA 13.2 and ONNX Runtime's CUDA execution provider. The text encoder runs once per prompt and is not included.

**PyTorch (Safetensors, bf16 autocast):**

| Model | One sprite, batch 1 | Sprites per second, batch 16 | Sprites per second, batch 64 |
|---|---:|---:|---:|
| Regular (30 Heun steps, CFG) | 6.60 s (0.94 s) | 2.3 (7.7) | 8.5 (9.4) |
| Guidance 40-step | 2.55 s (0.37 s) | 5.8 (20) | 22 (24) |
| Turbo 20-step | 1.28 s (0.18 s) | 11 (40) | 44 (49) |
| Turbo 10-step | 0.65 s (0.092 s) | 23 (79) | 88 (98) |
| Turbo 5-step | 0.33 s (0.046 s) | 47 (158) | 176 (196) |
| Turbo 2-step | 0.13 s (0.019 s) | 112 (398) | 435 (495) |

Batch 1 is `generate.py`'s own sampler, one warm-up then the mean of five sprites; `--cuda-graph` in brackets. Batches 16 and 64 use the same sampler, one warm-up then the mean of five passes (three at batch 64). Measured 2026-12-13 on the d62-1211 files.

**ONNX:** one sprite at batch 1 · sprites per second at batch 16 · sprites per second at batch 64 (same sampler and timing as above).

| Model | fp32 (CUDA) | bf16 (CUDA) | int8 (CPU) |
|---|---:|---:|---:|
| Regular (30 Heun steps, CFG) | 2.45 s · 4.9 · 5.7 | 2.81 s · 4.3 · 6.3 | — |
| Guidance 40-step | 0.99 s · 13 · 15 | 1.14 s · 11 · 15 | — |
| Turbo 20-step | 0.48 s · 25 · 29 | 0.55 s · 23 · 32 | — |
| Turbo 10-step | 0.24 s · 51 · 59 | 0.29 s · 46 · 79 | — |
| Turbo 5-step | 0.12 s · 99 · 118 | 0.14 s · 89 · 159 | — |
| Turbo 2-step | 0.048 s · 254 · 292 | 0.056 s · 224 · 327 | — |

With Turbo 20-step, fp32 ONNX takes 0.48 s per sprite versus 1.28 s in PyTorch without CUDA graphs. At batch 64, bf16 ONNX draws 32 sprites per second versus 29 in fp32.

**Flare (NVIDIA Blackwell and newer, Linux):** [Solstice 62M Flare](https://github.com/thalismind/solstice-62m-flare) is a separate sampler for the Turbo and Guidance models, built from fused Triton kernels and one CUDA graph per sprite. It loads these Safetensors files as they are. On this card (sampler only) a Turbo 5-step sprite takes 13 ms at batch 1, and a batch of 64 takes 100 ms, about 640 sprites per second; its README has the timings on seven cards and what differs from the standard sampler. Install it with `pip install git+https://github.com/thalismind/solstice-62m-flare` and add `--engine flare` to a `generate.py` command (or `engine="flare"` in `generate()`). Plain Euler runs, including image to image, go through its single-graph sampler; palette hooks and Heun go step by step through the same kernels, and steps with a reference picture use PyTorch. LoRAs are merged before the engine is built. It covers the Turbo and Guidance models only: with the Regular model, an older release, a card below compute capability 10.0, Windows or the CPU, `generate.py` says why and uses the torch engine. A few pixels differ from PyTorch (bf16 rounding in another order). It is pre-release, and the ComfyUI nodes do not use it yet.

### d62-1211 ONNX

Each ONNX file is one model forward (opset 18, dynamic batch); `generate.py` runs the sampling loop and the text encoder around it (`--engine onnx`, picked automatically for an `.onnx` file). It needs `onnxruntime` (CPU) or `onnxruntime-gpu` (CUDA).

```sh
python generate.py onnx/d62-1211/student-20-step/bf16w.onnx --prompt "a red potion bottle" --output potion.png
```

| Variant | Size | Runs on | Accuracy |
|---|---:|---|---|
| fp32 | 245 MB | CPU, CUDA | matches PyTorch almost exactly |
| bf16 | 126 MB | CUDA only | a small colour drift, about the same as PyTorch in bf16 |
| bf16w (bf16 weights, fp32 compute) | 127 MB | CPU, CUDA | a smaller colour drift |
| int8 (dynamic) | 70 MB | CPU | drifts visibly |

Inputs are `x` `[B,4,32,32]`, `t` `[B]`, `pool` `[B,2304]`, `tokens` `[B,64,2304]`, `mask` `[B,64]`, and `w` `[B]` (guidance scale). Output is velocity `v` `[B,4,32,32]`. Students and the guidance model run without self-conditioning, so they have no `sc` input. The teacher takes one more input, `sc` `[B,4,32,32]`: the previous evaluation's x0 estimate (zeros at the first), which `generate.py` feeds. The loop counts are baked into each graph. An ONNX file carries no sampler settings: as with r80-1202, `generate.py` takes them from `config.json` (the teacher: 30 Heun steps, CFG 4) and from the file's folder name (`student-N-step`: N Euler steps; `guidance-40-step`: 40), so keep the folder names when you copy the files.

### d62-1211: how it works

![Solstice 62M d62-1211 architecture](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-d62-1211.png)

Solstice 62M is a rectified-flow hourglass diffusion transformer with a frozen T5Gemma-2b text encoder, working directly on 32×32 RGBA pixels. d62-1211 keeps l62-1204's size and looped core and loops the decoder too:

1. **Looped core.** The 8×8 core is 8 DiT blocks run **3 times** per forward (`core_loops: 3`), with a learned loop
   embedding added to the conditioning on each pass: 24 core block evaluations from 8 blocks of weights.
2. **Looped decoder (new).** The 16×16 decoder's 4 DiT blocks run **twice** (`dec_loops: 2`), with their own pass
   embedding, started at zero so the second pass begins as a copy of the first. The 16×16 encoder runs once (4 blocks).
3. **Pixel blocks.** Two small DiT blocks run at full 32×32 resolution (128 wide) before the head, for outlines and
   single-pixel detail.
4. **Size.** 61.56M parameters (excluding the text encoder): stem and head 2.63M, the 16×16 stages 29.0M, the 8×8 core
   26.59M, conditioning 3.35M. The extra decoder pass adds compute, not parameters (+768 for the pass embedding; 28.8 GFLOP per forward against l62's 23.6). In a 24k-step A/B from scratch with l62's recipe and data, the looped decoder ended slightly lower on held-out loss than l62's layout (0.1028 against 0.1035, about five times the seed-to-seed spread).

The text encoder (frozen T5Gemma-2b, 64 tokens × 2304, mean-pooled for the conditioning), the prompt template `pixel art, 32px, <caption>`, clean-sprite (x0) prediction with self-conditioning, and the RGBA output are the same as l62-1204. A Solstice Prism encoder can stand in for T5Gemma-2b at inference.

**Training data.** About 424,000 pixel-art sprites, each 32×32 and drawn at that size, reviewed and captioned by eye; most were drawn by Krea 2 with the Pixel Art LoRAs. A share of designs is held out for evaluation. All people in the data are adults.

**Captions.** Each training sample uses one of four forms of its sprite's caption: the full caption (63%), the shorter design-level row (13.5%), a short name cut from the caption such as "red potion bottle" (13.5%), or no caption at all (10%, for classifier-free guidance). Sprites are also trained mirrored, with left and right swapped in the caption, unless the sprite has readable text or another detail that must not flip.

**Schedule.** 280,000 steps at batch 256, Muon (lr 0.015) and AdamW (lr 3e-4), 1k warmup, EMA 0.9995. Training noise levels are shifted toward noisier steps (logit-normal mean 0.25, t = 1 is noise) until 40k steps, then the shift ramps linearly to 0 by 90k. The learning rate stays flat to 228k, then decays (cosine) to 0.2× by 280k. The released teacher is the EMA weights at step 268,000. It was picked by blind ranking: across rounds 5-7, about 1,100 human votes plus five model judges compared unlabelled sprite sheets of the late checkpoints and averages, and 268k beat the final 280k checkpoint 55-38 head to head. Held-out loss could not separate the late candidates (all within 0.0844-0.0854); 268k also keeps more of the run's counting than the end of the decay (see [Known limitations](#d62-1211-known-limitations)). Config: [`configs/d62-1211.json`](../configs/d62-1211.json).

![Solstice 62M d62-1211 training schedule: learning rate, noise shift, where training noise levels land, caption forms](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/schedule-d62-1211.png)

![Solstice 62M d62-1211 distillation ladder](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/distillation-d62-1211.png)

Distillation is progressive and keeps the best checkpoint of each stage by held-out distillation loss. A guidance stage (10k steps at flat LR, then a 10k cosine cooldown from the flat end; the end was kept) folds classifier-free guidance into one pass with the scale as an input. The 20-step student learns from the guidance model (3k flat + 2k cooldown), the 10-step student from the guidance model starting as the 20-step student (3k flat + 2k cooldown), the 5-step student from the 20-step student starting as the 10-step student (4k steps with the colour-palette and outline loss terms of the l62 5-step retrain; step 3,500 kept by a cleanliness score: damaged outlines and extra colours), and the 2-step student from the 5-step student (6k steps, end kept). Distillation uses the same training captions as the base run, short names included.

**Explore the model space.** The [Prompt Library](https://thalismind.github.io/solstice-prompt-library/) lists the words and phrases from the training captions, sorted into categories and searchable, with example sprites. The [Embedding Atlas](https://thalismind.github.io/solstice-embedding-atlas/) maps prompts through the text encoders, and the [LoRA Atlas](https://thalismind.github.io/solstice-lora-atlas/) shows where each LoRA changes the model and which way it points.

### d62-1211 known limitations

- **Lines on open palms.** When an open palm faces the viewer, the model usually draws marks on it: thin lines, circles or small symbols (clean palms on about 4 of 32 seeds for "open hand, palm out"). Backs of hands, fists seen from the side and hands holding things are mostly unaffected; a clenched fist seen from the front is the weakest hand pose (knuckles drawn as a lumpy grid).
- **Workaround on the Regular model:** use a negative prompt such as `palm lines, markings, symbol on the palm, henna pattern` in place of the empty unconditional prompt. Clean palms rose to about half of the seeds, with slightly pinker skin and a few weaker fingers. It needs CFG, so it works on the Regular model only: the Turbo and guidance models have guidance built in and take no negative prompt.

```python
from pathlib import Path
import torch, generate as G

dev = torch.device("cuda")
model = G.TorchBackend(Path("pytorch/d62-1211/teacher.safetensors"), dev)
enc = G.TextEncoder(G.TEXT_ENCODER, dev)
cond, _ = enc.encode("open hand, palm out, five fingers spread, front view")
negative, _ = enc.encode("palm lines, markings, symbol on the palm, henna pattern")
x = G.sample(model, cond, negative, model.steps, 4.0, 0, model.sampler)
G.to_image(x).save("hand.png")
```

- **Counts of four or more.** Repeated small objects (dice pips, card suits, domino pips, rows of windows) are often one too many or too few. A die face with five pips comes out right about 38 times in 64, a five of hearts about 12 times in 64.
- **Training data.** The training data includes some artistic nudity of adults; outputs are not filtered.
- **No artist or character names, and few styles.** The captions describe what is drawn, so the model was trained without any artist names or character names and with very few style words. Prompts that use them get no special treatment. It is easy to add them with a fine-tune or a LoRA: see [Train your own LoRA](lora-quickstart.md) and the [training and fine-tuning docs](README.md).

### d62-1211 evaluation

**Binding: does an attribute land on the right object?** 16 paired-attribute prompts × 8 seeds, 128 sprites per model ("a green slime with a blue hat" against "a blue slime with a green hat"); the share with both attributes on the right objects, higher is better. The l62-1204 column is the same prompts and seeds.

| Model | Sampler | d62-1211 | l62-1204 |
|---|---|---:|---:|
| Teacher | 40 Euler steps, CFG 4 | 0.766 | 0.797 |
| Guidance model | 40 Euler steps, guidance `w` 4 | 0.789 | 0.742 |
| Turbo 20-step student | 20 Euler steps | 0.789 | 0.711 |
| 10-step student | 10 Euler steps | 0.789 | 0.773 |
| 5-step student | 5 Euler steps | 0.781 | 0.766 (first 5-step student, before the 12-09 retrain) |
| 2-step student | 2 Euler steps | 0.781 | (none) |

No model drew an empty sprite. One probe is 1/128 = 0.008, so most of these differences are a few probes; the distilled d62 models hold the teacher's binding all the way down to 2 steps.

**Held-out loss** (flow loss on the d62 held-out split; lower is better). Held-out designs: 2,555 sprites of 634 designs never seen in training. Held-out sprites: 171 sprites kept out of designs that were trained on. Text gain: how much the caption lowers the held-out design loss (higher means the model uses the text more). l62-1204 was trained on an older, different data pack, not on this split; its row is measured on the same d62 held-out split.

| Model | Held-out designs | Held-out sprites | Text gain |
|---|---:|---:|---:|
| d62-1211 teacher (EMA 268k) | **0.0854** | 0.0774 | **0.0277** |
| l62-1204 teacher | 0.0975 | **0.0754** | 0.0207 |

Held-out loss fell at every eval through the decay (238k to 280k).

**Short prompts** (16 bare names × 4 seeds, Turbo 20-step, by eye): 60+ of 64 read as the named subject; see the sheet under [Short prompts work too](prompting.md) (`images/prompting-short-d62-1211.png`).

**Counting** (64 seeds, by eye): a die showing five pips right on about 38/64; a five of hearts with five hearts on about 12/64.

**By eye, in blind voting.** Checkpoints were compared blind: each screen showed one prompt drawn by several checkpoints in shuffled order, and a judge picked the best two and flagged broken sprites. The author answered part of the screens and five LLM judges answered the rest. On the screens that included l62-1204, d62 checkpoints won 56% of the author's comparisons and 62% of the LLM judges'; the author flagged 9.1% of l62-1204 sprites as broken against 4.5% for d62, and the LLM judges 33.8% against 17.2%. What changed most: hands now almost always have five fingers, and held-out designs fit better (0.0854 against 0.0975). What did not: open palms often get lines or marks, counts of four or more are unreliable, and the 2-step student's outlines are rougher than the 5-step's. Use Turbo 20-step for finished sprites, 10-step for quick iteration, 5-step for previews and 2-step for bulk drafts.

## l62-1204 (alpha 3)

Alpha 3: the same 61.6M size with the core looped and the decoder run once, trained on about 300k sprites; teacher (mean of EMA 230k, 236k and 244k), guidance model, 20-, 10- and 5-step students, ONNX exports and nine LoRAs. Kept for reference.

### l62-1204 architecture

![Solstice 62M l62-1204 architecture](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-l62-1204.png)

Solstice 62M is a rectified-flow hourglass diffusion transformer with a frozen T5Gemma-2b text encoder, working directly on 32×32 RGBA pixels. l62-1204 is a 61.6M-parameter looped-core layout. It keeps r80-1202's conv stem and head, clean-sprite prediction and self-conditioning, and changes the token stages:

1. **Weight-tied looped core.** The 8×8 core is 8 DiT blocks run **3 times** per forward (`core_loops: 3`), with a
   learned loop embedding added to the conditioning on each pass: 24 core block evaluations from 8 blocks of weights.
   The 16×16 encoder and decoder have 4 blocks each.
2. **Pixel blocks.** Two small DiT blocks run at full 32×32 resolution (128 wide) before the head, for outlines and
   single-pixel detail.
3. **Size.** 61.6M parameters (excluding the text encoder), against r80-1202's 73.1M; in A/B tests at the same step it
   matched a 74.6M flat layout on held-out designs and drew better structure by eye.

Training: about 300k sprites in about 45k designs, with captions written by eye; 250k steps, Muon + AdamW, cosine cooldown from
212.5k to a 0.2 floor. The released teacher is the mean of the EMA weights at 230k, 236k and 244k, picked on structure
sheets and held-out loss. Config: [`configs/l62-1204.json`](../configs/l62-1204.json).

Distillation is progressive and keeps the best checkpoint of each stage by held-out distillation loss: a guidance stage
(10k steps at flat LR, then a 10k cosine cooldown from the best flat checkpoint) folds classifier-free guidance into one
pass with the scale as an input, then each round halves the step count (5k flat + 5k cooldown from the best).

One Regular model and four models distilled from it, each as Safetensors and ONNX. **Turbo models are the lower-step students** distilled from the Regular model, their teacher. The technical sections use teacher and student. File names keep `teacher` and `student-N-step`.

| Model | Use it for | Sampler | One sprite | Safetensors | ONNX |
|---|---|---|---:|---|---|
| **Turbo 20-step** | **Balance: start here** | 20 Euler steps | 1.25 s (0.43 s ONNX) | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/l62-1204/student-20-step.safetensors) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/student-20-step/fp32.onnx) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/student-20-step/bf16.onnx) · [bf16w](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/student-20-step/bf16w.onnx) · [int8](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/student-20-step/int8_dynamic.onnx) |
| Regular | Best quality | 30 Heun steps, CFG 4 | 6.3 s | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/l62-1204/teacher.safetensors) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/teacher/fp32.onnx) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/teacher/bf16.onnx) · [bf16w](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/teacher/bf16w.onnx) · [int8](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/teacher/int8_dynamic.onnx) |
| Turbo 10-step | Speed | 10 Euler steps | 0.61 s (0.21 s ONNX) | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/l62-1204/student-10-step.safetensors) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/student-10-step/fp32.onnx) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/student-10-step/bf16.onnx) · [bf16w](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/student-10-step/bf16w.onnx) · [int8](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/student-10-step/int8_dynamic.onnx) |
| Turbo 5-step | Fastest; softer than Turbo 20-step | 5 Euler steps | 0.30 s (0.11 s ONNX) | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/l62-1204/student-5-step.safetensors) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/student-5-step/fp32.onnx) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/student-5-step/bf16.onnx) · [bf16w](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/student-5-step/bf16w.onnx) · [int8](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/student-5-step/int8_dynamic.onnx) |
| Guidance 40-step | The Regular model with CFG distilled in: the step between Regular and Turbo | 40 Euler steps | 2.28 s | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/l62-1204/guidance-40-step.safetensors) | [fp32](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/guidance-40-step/fp32.onnx) · [bf16](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/guidance-40-step/bf16.onnx) · [bf16w](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/guidance-40-step/bf16w.onnx) · [int8](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/l62-1204/guidance-40-step/int8_dynamic.onnx) |

Times are for one sprite at batch 1 in PyTorch on an RTX PRO 5000 Blackwell, with ONNX fp32 on the same card in brackets; batches are much faster per sprite (see Speed). Guidance 40-step and the Turbo models take the guidance scale `w` as an input and run one forward per step. bf16 ONNX runs on CUDA only; fp32, bf16w (bf16 weights, fp32 compute) and int8 also run on CPU.

### l62-1204 LoRAs

A Solstice LoRA trains in about 15 minutes on one GPU, so you can make one for each style or character you need. Nine are included, and [`train_lora.py`](../train_lora.py) trains your own.

![Ghost texture LoRA on l62-1204: base Regular model, strength 0.5 and strength 1.0](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/l62-1204/ghost/showcase.png)

*Ghost (`spectral style`): rows are the base Regular model, strength 0.5 and strength 1.0, two seeds per prompt. The last three prompts leave out the trigger and stay unchanged. The apple names no colour, because "round red apple" stays red at 1.0.*

![Monochrome LoRA on l62-1204: base Regular model, strength 0.5 and strength 1.0](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/l62-1204/monochrome/sheet-caption-prompts.png)

*Monochrome (`monochrome`): same layout. Its training captions keep each sprite's original colours, so at 1.0 it greys even "round red apple".*

LoRAs for the l62-1204 Regular model, each trained for 2,000 steps on 120-250 sprites captioned by eye (rank 16, alpha 16, attention and MLP layers in every block; the five marked † also adapt the pixel blocks, `--blocks all+pix`). Put the trigger at the start of the prompt. Strength is the suggested range for `--lora-strength`. LoRAs trained on the Regular model also work on the Turbo models. Tested with the l62-1204 ghost, monochrome and verdigris LoRAs on Turbo 20-, 10- and 5-step, the effect is as strong as on Regular or stronger, so lower the strength if it overshoots.

| LoRA | Trigger | What it learns | Strength | File |
|---|---|---|---|---|
| Ghost texture | `spectral style` | turns any subject into a translucent purple ghost | 1.0 | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/l62-1204/ghost/lora.safetensors) |
| Monochrome | `monochrome` | draws any subject in greys, keeping its shading | 1.0 | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/l62-1204/monochrome/lora.safetensors) |
| Knight identity † | `plumed knight in a blue tabard` | one plumed knight in a blue tabard, carried into any action | 0.5-1.0 | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/l62-1204/knight/lora.safetensors) |
| Verdigris † | `verdigris style` | green-blue patina on brass, bronze and copper, and on anything else | 0.5 | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/l62-1204/verdigris/lora.safetensors) |
| Forest mimic † | `living mimic monster style` | chests, barrels and crates grow toothy mouths and stubby legs | 0.5-0.7 | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/l62-1204/forest-mimic/lora.safetensors) |
| Cyberpunk † | `cyberpunk neon glow style` | magenta and cyan neon trim and glow (subtler than the others) | 1.0 | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/l62-1204/cyberpunk/lora.safetensors) |
| Isometric † | `isomtrx` | redraws objects as isometric blocks on a diamond footprint. For 1.0, use the new [Isometric LoRA](https://huggingface.co/ThalisAI/solstice-isometric-lora) | 1.0 | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/l62-1204/isometric/lora.safetensors) |
| Slime | `slime style` | rounder, glossier slimes (the base already draws slimes, so the change is subtle) | 1.0 | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/l62-1204/slime/lora.safetensors) |
| Princess | `princess style` | richer gowns, crowns and capes (subtle, for the same reason) | 1.0 | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/l62-1204/princess/lora.safetensors) |

```sh
python generate.py pytorch/l62-1204/teacher.safetensors --lora loras/l62-1204/ghost/lora.safetensors \
    --prompt "spectral style, round apple with a brown stem and one green leaf, front view" --output ghost-apple.png
```

`--lora-strength` scales the effect (0.5 often applies it halfway). `generate.py` merges the LoRA into the model's weights before sampling; each file's metadata holds its rank, alpha and trigger. ONNX exports are baked and take no LoRA. In ComfyUI, the Pixel Art LoRA node of [Pixel Art Nodes](https://github.com/thalismind/comfyui-pixel-art-nodes) loads the same files.

**Prompts without the trigger are left alone.** Half of every training batch is ordinary sprites with their own captions and no trigger (prior preservation). On the r80-1202 LoRAs, without it, flow loss on 256 held-out designs with no trigger rose 7-46% over the base; with it, the rise was under 1% for every LoRA.

### More example sheets

Same layout for each: the base Regular model, then the LoRA at strength 0.5 and 1.0, two seeds per prompt; the prompts on the right leave out the trigger and stay unchanged.

![Ghost texture LoRA on l62-1204](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/l62-1204/ghost/sheet.png)
![Knight identity LoRA on l62-1204](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/l62-1204/knight/sheet-caption-prompts.png)
![Verdigris LoRA on l62-1204](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/l62-1204/verdigris/sheet-caption-prompts.png)
![Forest mimic LoRA on l62-1204](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/l62-1204/forest-mimic/sheet-caption-prompts.png)
![Cyberpunk LoRA on l62-1204](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/l62-1204/cyberpunk/sheet-caption-prompts.png)
![Isometric LoRA on l62-1204](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/l62-1204/isometric/sheet-caption-prompts.png)

### l62-1204 evaluation

**Binding: does an attribute land on the right object?** Measured on 128 paired-attribute probes, 8 seeds each ("a green slime with a blue hat" against "a blue slime with a green hat"); higher is better.

| Model | Sampler | Forwards per sprite | Binding |
|---|---|---:|---:|
| Teacher | 30 Heun steps, CFG 4 | 103 | 0.797 (40 Euler) |
| Guidance model | 40 Euler steps, guidance `w` | 40 | 0.742 |
| 20-step student | 20 Euler steps, guidance `w` | 20 | 0.711 |
| 10-step student | 10 Euler steps, guidance `w` | 10 | 0.773 |
| 5-step student | 5 Euler steps, guidance `w` | 5 | 0.766 |

**How close the distilled models stay to the teacher.** Each model drew the same 36 caption-style showcase prompts from the same starting noise (4 seeds, 144 sprites per model), and each sprite was compared with the teacher's (40 Euler steps, CFG 4, the sampler distillation targets):

| Model | Silhouette IoU | Colour difference (0-255) | Pixels within 8 levels |
|---|---:|---:|---:|
| Guidance model | 0.889 | 28.8 | 36% |
| 20-step student | 0.886 | 29.4 | 34% |
| 10-step student | 0.886 | 29.4 | 34% |
| 5-step student | 0.887 | 29.7 | 33% |

Silhouette IoU is the overlap of the opaque shapes; colour difference is the mean RGB difference on pixels opaque in both. Every distilled model keeps about 89% of the teacher's silhouette, and fidelity barely changes from 40 steps down to 5: the students draw the same sprite as the teacher for a given seed, with colours a little looser. Against the teacher's default sampler (30 Heun steps) the students score 0.884-0.885 IoU.

![Same seed, same prompt: the l62-1204 teacher beside the guidance model and the 20-, 10- and 5-step students](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/similarity-l62-1204.png)

*Each row is one prompt and seed, drawn by the teacher (40 Euler steps) and by each distilled model from the same starting noise.*

**The 5-step student is the weakest by eye, and two cleanliness scores catch it where the similarity scores above do not.** Silhouette and mean colour say whether a model draws the same sprite; these say how cleanly. Measured on 144 varied prompts × 2 seeds against the teacher (40 Euler steps) from the same noise; the teacher's own other sampler (30 Heun steps) shows how much changes from resampling alone:

| Model | Colours vs teacher | Outline damaged | Extra outline breaks | Outline colours > 1.3× teacher |
|---|---:|---:|---:|---:|
| Teacher, 30 Heun steps (resampling baseline) | 1.03 | 27% | 5% | 23% |
| Guidance model | 0.98 | 31% | 12% | 25% |
| 20-step student | 0.98 | 29% | 11% | 23% |
| 10-step student | 1.01 | 34% | 10% | 27% |
| 5-step student, first release | 1.12 | 52% | 17% | 42% |
| 5-step student, retrained 2026-12-09 (current) | **1.07** | **47%** | **16%** | **37%** |

*Colours vs teacher* is distinct colours per sprite divided by the teacher's on the same seed; above 1, shading turns soft and muddy instead of keeping a crisp palette (5-step 95% interval 1.09-1.16; every other model 0.96-1.04). *Outline damaged* is the share of sprites whose outline loses coverage, gains breaks or gains 1.3× the teacher's outline colours (5-step 46-57%; the others 24-39%). The 20-step student and the guidance model sit at the teacher's resampling baseline, the 10-step student just above it, and the 5-step student well clear of all of them.

![The worst 5-step cases picked by the two scores: soft or noisy shading (cupcake, market stall, tombstone) and broken, fringed or missing outlines (tractor, storm cloud, chef), beside the teacher and the 20-step student](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/detail-loss-l62-1204.png)

*The worst cases each score picks out, beside the teacher and the 20-step student on the same seed. Typical 5-step sprites are only slightly softer.*

**The 5-step student was retrained on 2026-12-09.** The first one learned from the 10-step student and inherited its errors. The current one learned from the 20-step student (4 substeps per step) with two extra loss terms: one that keeps each pixel on a colour from the teacher's own sprite, and one that weights the outline more heavily. It has measurably fewer stray colours (1.07 against 1.12; paired difference -0.051, 95% interval -0.064 to -0.037). Outline damage is lower too (47% against 52%), but that difference is within the noise at this sample size. By eye it looks cleaner than the first 5-step student, though still softer than the 20-step student. The binding and similarity rows above were measured on the first 5-step student.

Use the 5-step student where speed matters most, the 10-step student for speed with detail, and the 20-step student or the teacher when detail matters.

## r80-1202 (alpha 2)

An earlier, larger model (73.1M parameters): r80-1202 teacher (EMA at 168k), 20-, 10- and 5-step students, ONNX exports and LoRAs. Kept for reference.

![Solstice r80-1202 showcase: 36 sprites from the 20-step student](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/showcase-r80-1202-student-20-step.png)

### Architecture

![Solstice r80-1202 architecture](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-r80-1202.png)

r80-1202 keeps the Nyx-style hourglass: a convolutional stem and head at 32×32, DiT blocks on 16×16 and 8×8 token grids, and skip connections at 32×32 and 16×16. Compared with s80-1201, it makes three changes:

1. **Rebalanced depth (`r80`).** Depth moves from the 8×8 core to the 16×16 stages and the stem: the layout changes from **2 + 20 + 2** to **4 + 12 + 4** DiT blocks. The 16×16 stages widen from 256 to 384, and the stem and head widen from 64 to 128 channels. The 8×8 core stays at width 384.
2. **Clean-sprite prediction.** The head predicts the clean sprite x̂₀. `forward()` still returns a velocity, `v = (x_t − x̂₀) / max(t, 0.05)`, so samplers written for velocity models work unchanged.
3. **Self-conditioning.** The stem takes 8 channels: the noisy sprite plus the model's previous clean-sprite estimate. During sampling, each model evaluation passes in `(x − t·v).clamp(−1, 1)` from the evaluation before, computed from the guided velocity; the first evaluation passes zeros.

| | r80-1202 (alpha 2) | s80-1201 (alpha 1) |
|---|---|---|
| DiT blocks (16×16 + 8×8 + 16×16) | 4 + 12 + 4 | 2 + 20 + 2 |
| Width: stem / 16×16 / 8×8 | 128 / 384 / 384 | 64 / 256 / 384 |
| Prediction | clean sprite x̂₀ (returned as velocity) | velocity |
| Input channels | 8 (sprite + previous x̂₀) | 4 |
| Parameters (excluding text encoder) | 73.1M | 76.6M |
| GFLOP per forward | 17.6 | 10.2 |
| Default teacher sampler | 30 Heun steps | 40 Euler steps |

The text encoder (frozen T5Gemma-2b, 64 tokens × 2304, mean-pooled for the AdaLN conditioning), the prompt template `pixel art, 32px, <caption>`, and the RGBA output format are unchanged. The full constructor and sampling settings are in [`config.json`](../config.json); the model code is [`model.py`](../model.py).

#### Training and checkpoint choice

r80-1202 trained for 176.5k steps at batch 256 on about 227k captioned sprites, using Muon (lr 0.015) and AdamW (lr 3e-4) and an EMA of 0.9995. The learning rate cooled down from step 150k.

The released weights are the **EMA at step 168k**, not the 176.5k final. The final checkpoint had started to memorise the training set. It was worse on held-out designs (loss 0.1276 against 0.1238 at 168k) and on the prompt-binding score (0.49 against 0.58; higher is better). The 168k checkpoint also looked better on fixed comparison sheets.

![Solstice r80-1202 training loss](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/training-loss-r80-1202.png)

![Solstice r80-1202 held-out loss](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/heldout-loss-r80-1202.png)

| Checkpoint | Train | Held-out designs | Held-out sprites |
|---|---:|---:|---:|
| r80-1202 (168k, released) | 0.0740 | 0.1238 | 0.0731 |
| 176.5k final (not released) | 0.0708 | 0.1276 | 0.0723 |

#### Sampling

The teacher's default sampler is **30 Heun steps** from t = 1 to 0, with classifier-free guidance 4 on t ≤ 0.75 and self-conditioning. Each Heun step evaluates the model at the start of the step and again at the Euler predictor's endpoint, then averages the two velocities; the last step is a plain Euler step to t = 0. That is 59 evaluations, or 103 forwards per sprite with guidance. The sheets the 168k checkpoint was chosen from were sampled this way.

40 Euler steps with the same guidance and self-conditioning (70 forwards per sprite) is the teacher sampler that distillation targets. Select it with `--sampler euler --steps 40`.

### Safetensors checkpoints

| Model | Default sampler | Forwards per sprite | r80-1202 |
|---|---|---:|---|
| Teacher | 30 Heun steps, CFG 4 | 103 | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/r80-1202/teacher.safetensors) |
| Student | 20 Euler steps, guidance `w` | 20 | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/r80-1202/student-20-step.safetensors) |
| Student | 10 Euler steps, guidance `w` | 10 | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/r80-1202/student-10-step.safetensors) |
| Student | 5 Euler steps, guidance `w` | 5 | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/r80-1202/student-5-step.safetensors) |

All files are fp32 and EMA-only; optimizer and training state are omitted. The teacher has 73.1M parameters and needs external classifier-free guidance and the self-conditioning input described above.

The 20-step student (73.4M parameters) was distilled from the teacher in two stages. Guidance distillation trained for 12k steps, and the end checkpoint was kept. A 20-step round then trained for 8k steps, and the checkpoint at 4k was picked by eye. The student takes guidance scale `w` as an input (usual range 1–7; `generate.py` passes `--guidance`, default 4). It runs one forward per Euler step. It is run without self-conditioning feedback: its `sc` input stays zero, which `generate.py` handles. The 10-step student was distilled from the 20-step student for 4k steps, with the checkpoint at 2k picked by eye; the 5-step student was distilled from the 10-step student for 4k steps, with the end checkpoint picked. Both work the same way as the 20-step student.

![Solstice r80-1202 distillation ladder](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/distillation-r80-1202.png)

### ONNX exports

| Variant | Teacher (30 Heun steps) | 20-step student | 10-step student | 5-step student | Size | Execution provider |
|---|---|---|---|---|---:|---|
| fp32 | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/teacher/fp32.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/student-20-step/fp32.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/student-10-step/fp32.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/student-5-step/fp32.onnx) | 285 MB | CPU, CUDA |
| bf16 | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/teacher/bf16.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/student-20-step/bf16.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/student-10-step/bf16.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/student-5-step/bf16.onnx) | 145 MB | CUDA only |
| bf16 weights, fp32 compute | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/teacher/bf16w.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/student-20-step/bf16w.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/student-10-step/bf16w.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/student-5-step/bf16w.onnx) | 145 MB | CPU, CUDA |
| dynamic int8 | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/teacher/int8_dynamic.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/student-20-step/int8_dynamic.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/student-10-step/int8_dynamic.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/r80-1202/student-5-step/int8_dynamic.onnx) | 81 MB | CPU |

Accuracy against PyTorch fp32 over 592 full samples per model (guidance 4): mean RGB difference on a 0-255 scale, share of pixels off by more than 8, and share of alpha flips.

| Variant | Teacher | 20-step student | 10-step student | 5-step student |
|---|---|---|---|---|
| fp32 | 0.16 / 0.4% / 0.01% | 0.03 / 0.01% / 0.001% | 0.05 / 0.07% / 0.003% | 0.03 / 0.01% / 0.003% |
| bf16 | 3.08 / 8.6% / 0.28% | 1.36 / 3.5% / 0.31% | 1.38 / 3.4% / 0.21% | 1.18 / 2.9% / 0.20% |
| bf16w | 1.64 / 4.5% / 0.16% | 0.82 / 1.9% / 0.12% | 0.58 / 1.1% / 0.07% | 0.51 / 0.8% / 0.07% |
| dynamic int8 | 10.73 / 34.9% / 1.5% | 6.16 / 22.5% / 1.2% | 6.02 / 23.6% / 1.1% | 5.34 / 22.8% / 1.1% |
| PyTorch bf16, for reference | 2.62 / 7.2% / 0.25% | 1.02 / 2.2% / 0.20% | 0.99 / 2.4% / 0.15% | 0.84 / 1.7% / 0.13% |

fp32 matches PyTorch almost exactly. Dynamic int8 drifts visibly in colour; prefer fp32 or bf16w unless size matters most. The teacher drifts more than the students because small differences compound over its 59 evaluations: with int8, many teacher sprites keep their subject and style but change details (markings, poses).

Inputs are `x` `[B,4,32,32]`, `t` `[B]`, `pool` `[B,2304]`, `tokens` `[B,64,2304]`, `mask` `[B,64]`, and `w` `[B]` (guidance scale). Output is velocity `v` `[B,4,32,32]`. Students run without self-conditioning, so they have no `sc` input. The teacher takes one more input, `sc` `[B,4,32,32]`: the previous evaluation's x0 estimate (zeros at the first), which `generate.py` feeds. At batch 16, a 20-step sprite takes about 0.66 s on a 16-thread CPU (fp32) and 38 ms with CUDA; a 10-step sprite about 0.34 s and 19 ms; a 5-step sprite about 0.17 s and 10 ms; a teacher sprite (30 Heun steps with CFG, 103 evaluations) about 3.5 s and 0.1 s.

```sh
python generate.py onnx/r80-1202/student-10-step/fp32.onnx --prompt "a red potion bottle" --output potion.png
```

### LoRAs

Six LoRAs for the r80-1202 teacher, each trained on 250 sprites for 2,000 steps (rank 16, alpha 16, attention and MLP layers in all 20 blocks). Put the trigger at the start of the prompt.

| LoRA | Trigger | What it learned | File |
|---|---|---|---|
| Ghost texture | `spectral style` | turns any subject into a translucent purple ghost | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/r80-1202/ghost/lora.safetensors) |
| Monochrome | `monochrome` | draws any subject in greys, keeping its shading | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/r80-1202/monochrome/lora.safetensors) |
| Cyberpunk | `neon city style` | dark armour, magenta and cyan neon trim and glow | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/r80-1202/cyberpunk/lora.safetensors) |
| Knight identity | `sir aldric` | one plumed knight in a blue tabard, carried into new poses and actions | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/r80-1202/knight/lora.safetensors) |
| Slime | `slime style` | wider, glossier, flatter slimes (the base already draws slimes, so the change is subtle) | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/r80-1202/slime/lora.safetensors) |
| Princess | `princess style` | taller, slimmer figures with long gowns and hair (subtle, for the same reason) | [lora](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/r80-1202/princess/lora.safetensors) |

```sh
python generate.py pytorch/r80-1202/teacher.safetensors --lora loras/r80-1202/ghost/lora.safetensors \
    --prompt "spectral style, red apple" --output ghost-apple.png
```

As a test, the ghost LoRA retrained from scratch with `train_lora.py` on the same 250 sprites (prior drawn by the teacher instead of taken from the training data) comes out matching the released one:

![Ghost LoRA retrained with train_lora.py](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/lora-trainer-ghost.png)

![Ghost texture LoRA](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/r80-1202/ghost/sheet.png)
![Monochrome LoRA](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/r80-1202/monochrome/sheet.png)
![Cyberpunk LoRA](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/r80-1202/cyberpunk/sheet.png)
![Knight identity LoRA](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/r80-1202/knight/sheet.png)
![Slime LoRA](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/r80-1202/slime/sheet.png)
![Princess LoRA](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/loras/r80-1202/princess/sheet.png)

## s80-1201 (alpha 1)

The first model (76.6M parameters): s80 teacher at 72k (s80-1201) and 100k (s80-1201-100k), distilled students, and ONNX exports. Retired; kept for reference.

The s80-1201 files are unchanged in this repository, apart from their folder names. Their config is [`configs/s80-1201.json`](../configs/s80-1201.json).

### From Nyx to Solstice

Solstice started from Nyx Image 36M’s rectified-flow hourglass design. s80-1201 still predicts velocity directly in 32×32 RGBA pixel space and keeps Nyx’s convolutional stem and head, 32×32 and 16×16 skip connections, and two transformer blocks on each side of the 16×16 stage.

Most of the expansion is in the 8×8 bottleneck: it grew from 8 to 20 transformer blocks at the same width of 384, changing the block layout from **2 + 8 + 2** to **2 + 20 + 2**. We also replaced Nyx’s frozen SigLIP text encoder (32 tokens, width 768) with frozen T5Gemma-2b (64 tokens, width 2304). The s80-1201 teacher has 76.6M parameters, excluding the text encoder, compared with 36M for Nyx.

### Usage

`generate.py` still loads these files: Safetensors files without a `config` metadata entry use `configs/s80-1201.json`, and sample with Euler steps (40 for the teacher, the distilled step count for students).

```sh
python generate.py pytorch/s80-1201/student-20-step.safetensors \
  --prompt "a red potion bottle" --output potion.png --device cuda
```

### Model diagrams

![Solstice s80-1201 s80-1201 architecture](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-s80-1201.png)

![Solstice s80-1201 distilled model ladder](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/distillation-s80-1201.png)

### Safetensors checkpoints

`s80-1201` is the 72k checkpoint, the primary chain. Its 20-, 10-, and 5-step students use the selected best checkpoints. `s80-1201-100k`, the same run at 100k, is retained for reference and uses its end-of-round students.

| Model | Euler steps | Forwards per sprite | s80-1201 (72k) | s80-1201-100k (reference) |
|---|---:|---:|---|---|
| Teacher | 40 | 70 with CFG 4 | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/s80-1201/teacher.safetensors) | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/s80-1201-100k/teacher.safetensors) |
| Guidance-distilled | 40 | 40 | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/s80-1201/guidance-40-step.safetensors) | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/s80-1201-100k/guidance-40-step.safetensors) |
| Student | 20 | 20 | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/s80-1201/student-20-step.safetensors) | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/s80-1201-100k/student-20-step.safetensors) |
| Student | 10 | 10 | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/s80-1201/student-10-step.safetensors) | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/s80-1201-100k/student-10-step.safetensors) |
| Student | 5 | 5 | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/s80-1201/student-5-step.safetensors) | [Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/s80-1201-100k/student-5-step.safetensors) |

Teacher checkpoints have 76.6M parameters and require external classifier-free guidance. Distilled checkpoints add a guidance embedding and accept guidance scale `w` directly; the usual range is 1–7. When constructing a student, apply `student_constructor` from `configs/s80-1201.json` to set `guidance=true`.

### s80-1201 ONNX exports

ONNX exports are available for the **s80-1201 teacher**, **10-step student**, and **5-step student**. Each file contains one model forward, opset 18, with dynamic batch size. Sampling and prompt encoding are external.

| Variant | Teacher | 10-step student | 5-step student | Execution provider |
|---|---|---|---|---|
| fp32 | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/s80-1201/teacher/fp32.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/s80-1201/student-10-step/fp32.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/s80-1201/student-5-step/fp32.onnx) | CPU, CUDA |
| bf16 | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/s80-1201/teacher/bf16.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/s80-1201/student-10-step/bf16.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/s80-1201/student-5-step/bf16.onnx) | CUDA only |
| bf16 weights, fp32 compute | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/s80-1201/teacher/bf16w.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/s80-1201/student-10-step/bf16w.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/s80-1201/student-5-step/bf16w.onnx) | CPU, CUDA |
| dynamic int8 | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/s80-1201/teacher/int8_dynamic.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/s80-1201/student-10-step/int8_dynamic.onnx) | [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/s80-1201/student-5-step/int8_dynamic.onnx) | CPU |

Inputs are `x` `[B,4,32,32]`, `t` `[B]`, `pool` `[B,2304]`, `tokens` `[B,64,2304]`, and `mask` `[B,64]`. Students additionally take `w` `[B]`. Output is velocity `v` `[B,4,32,32]`.

### Loss curves

![Solstice s80-1201 training loss](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/training-loss-s80-1201.png)

![Solstice s80-1201 held-out loss](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/heldout-loss-s80-1201.png)

#### s80-1201 evaluation loss

| Checkpoint | Train | Held-out designs | Held-out sprites |
|---|---:|---:|---:|
| s80-1201 (72k) | 0.0865 | 0.1208 | 0.0775 |
| s80-1201-100k | 0.0786 | 0.1253 | 0.0734 |

#### Distilled-model held-out flow loss

Measured at guidance scale 1; lower is better.

| Model | s80-1201 (72k) chain | s80-1201-100k chain |
|---|---:|---:|
| Teacher | 0.1211 | 0.1253 |
| Guidance-distilled, 40 steps | 0.1226 | 0.1253 |
| Student, 20 steps | 0.1225 | 0.1245 |
| Student, 10 steps | 0.1239 | 0.1252 |
| Student, 5 steps | 0.1303 | 0.1389 |

