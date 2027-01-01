# Stretched position encoding for higher-resolution sampling

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can the 32×32 model draw a 48×48 sprite without any training? **Short answer: yes, in one piece, if its position encoding is stretched over the larger canvas.** Splitting the canvas into patches (patched heads) was worse in every form we tried.

**The stretched methods are in the ComfyUI nodes** on GitHub, newer than release 0.7.0, as [Pixel Art 48 px Sampler](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#48-px-sprites). `generate.py` always draws 32×32. This page is the test behind that node, on 16 subjects.

![Six subjects drawn at 32x32 and five ways at 48x48](experiment-48px-methods.png)

*Every 48×48 sprite in a row has the same prompt, and starts from the same noise or from the 32×32 draw on the left. The cat in the fourth column has two tails: the one fault we counted there.*

## Stretched and extended positions

Solstice knows where a pixel is from [rotary position encoding](https://arxiv.org/abs/2104.09864). Its coarser grid, for example, has positions 0 to 15. A 48×48 canvas needs 24 there, and there are two ways to number them:

- **Extended:** keep counting, 0 to 23. The model has never seen 16 to 23, and draws the subject again to fill the space. **16 of 16 sprites had a repeated subject.**
- **Stretched:** spread the same range over all 24, in steps of 2/3. Pixel centres are lined up, so the ends fall just outside it, at -1/6 and 15 1/6. To the model the canvas is as large as ever, only finer. **None of 16 repeated the subject;** one had an extra part.

Stretching isn't a new idea. [Position Interpolation](https://arxiv.org/abs/2306.15595) does the same to let language models read longer texts, and [DyPE](https://arxiv.org/abs/2510.20766) changes positions while drawing large images. Both are related work: our code wasn't based on them.

## Sampling methods

- **Direct:** start from noise at 48×48. You get a different sprite from the 32×32 one with the same seed, and it fills more of the canvas.
- **[Hires fix](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features#hires-fix):** finish the 32×32 sprite, enlarge it, add noise back up to a start level, and finish at 48×48. This keeps the pose.
- **Partial first pass:** stop the 32×32 sprite at that level instead of finishing it, enlarge, and carry on. ComfyUI users do this with two KSampler (Advanced) nodes. It keeps the pose too, and costs 103 model runs instead of 173, the same as an ordinary sprite.

To enlarge, we merge nearly equal colours, triple the size with [Scale3x](https://www.scale2x.it/algorithm), and halve it using only colours that are already there.

**Patched heads** are the comparison. Patches are the usual way to draw larger than a model was trained for ([MultiDiffusion](https://arxiv.org/abs/2302.08113)). Here four 32×32 patches overlap by 16 pixels, and their results are blended at every step.

## Results

Regular, 30 steps, guidance 4. Hires fix and the partial pass start at noise level 0.6.

| Method | Repeated subject | Extra part | Seam | Stray pixels | In 2+ pieces (of 32) | Model runs |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary 32×32 sprite | 0 | 0 | - | 0 | 0 | 103 |
| **Direct, stretched** | 0 | 1 | - | 0 | 0 | 103 |
| **Hires fix, stretched** | 0 | 0 | - | 0 | 0 | 173 |
| **Partial pass, stretched** | 0 | 0 | - | 1 | 0 | 103 |
| Hires fix, extended | 0 | 4 | - | 0 | 0 | 173 |
| Partial pass, extended | 0 | 3 | - | 1 | 0 | 103 |
| Partial pass, patches | 1 | 2 | 0 | 1 | 0 | 313 |
| Hires fix, patches | 3 | 9 | 0 | 0 | 0 | 383 |
| Hires fix, 3×3 patches | 1 | 4 | 0 | 0 | 0 | 733 |
| Direct, extended | 16 | 0 | - | 0 | 13 | 103 |
| Direct, patches | 16 | 0 | 0 | 0 | 10 | 412 |
| Direct, patches that don't share their last estimate | 16 | 0 | 6 | 3 | 8 | 412 |

**How it was counted.** One viewer, an AI assistant, looked at 16 sprites for each method, one per subject, with the names hidden and the order shuffled. It had already seen another set of the same subjects with the names shown, so this isn't fully blind. A *repeated subject* is a second body or head. An *extra part* is an added limb, lock, gem or the like. The "pieces" column was measured by a script on two seeds per subject: a piece is a group of at least 4 touching opaque pixels (2 at 32×32), diagonals included. The prompts and seeds are in [`prompts.txt`](prompts.txt).

**Model runs** aren't all the same size: a 48×48 canvas has 2.25 times the pixels of a 32×32 one, and four patches have 4 times. Drawn one at a time on an RTX A6000, a sprite took 6.9 s at 32×32 and 7.0 s at 48×48. We didn't measure large batches.

**Turbo 20-step** behaves the same: 0 of 32 sprites fell into pieces with stretched positions, 16 with extended ones.

## Start level of the second pass

The share of the enlarged sprite's pixels that hires fix changed, and how many sprites of 32 fell into pieces. A pixel counts as changed if it became opaque or clear, or if its colour moved by more than 48 (RGB distance, 0 to 255 per channel):

| Start level | Stretched | Extended | Patches | In pieces (stretched, extended, patches) |
|---|---:|---:|---:|---|
| 0.3 | 14% | 15% | 15% | 0, 0, 0 |
| 0.45 | 24% | 27% | 28% | 0, 0, 0 |
| **0.6** | 32% | 38% | 42% | 0, 0, 0 |
| 0.8 | 46% | 63% | 69% | 0, 3, 8 |

- **0.3** mostly smooths the edges.
- **0.6** adds real detail: visor slits, roof tiles, feathers, gaps between stones.
- **0.8** works only with stretched positions. With the others, subjects start to double.

More change isn't better: much of the extra change in patches is added faces and locks.

**For the partial pass**, don't enlarge the noisy canvas itself. Neighbouring pixels then share their noise, which gave stray pixels and uneven lines. What worked best was to enlarge the model's estimate of the finished sprite, and carry its noise over so that each pixel's stays independent. Starting the second pass at the level where the first one stopped works well. A level matched to the larger size works too, with little difference.

## Patched heads: hard and faded edges

| Patches | Colour jump at the edge / beside it | Repeated + extra parts (of 16) |
|---|---|---|
| Direct, hard edge | 86 / 71 | 16 + 0 |
| Direct, 16 px fade | 77 / 70 | 16 + 0 |
| Hires fix, hard edge | 61 / 59 | 6 + 5 |
| Hires fix, 16 px fade | 54 / 56 | 3 + 9 |
| Partial pass, hard edge | 59 / 54 | 1 + 2 |
| Partial pass, 16 px fade | 57 / 54 | 1 + 2 |
| Stretched positions, no patches | 45 / 51 | 0 + 1 |

The colour jump is the mean RGB distance between neighbouring opaque pixels on either side of the middle row and column, where hard patches meet. "Beside it" is the same for the three lines on each side. Both are over 32 sprites.

There is little between them. Hard edges leave a slightly larger jump, but we saw no seam with either, and fading hardly added in-between colours. The patches agree because they share the model's last estimate of the whole sprite ([self-conditioning](https://arxiv.org/abs/2208.04202)). Without that, seams appear.

So the edges aren't the problem. Each patch draws a whole subject, whatever the edges do.

## Limits

- 16 everyday subjects, two seeds each, and one viewer.
- We settled on a start level of 0.6 with these same subjects, and didn't check it on others.
- Not tested: LoRAs, ONNX, and sizes above 48×48.
- Stretching at larger sizes may behave differently.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU takes seconds; a CPU takes minutes.

```sh
python research/stretched-position-encoding/draw.py "grey owl on a branch, front view" --out owl.png
```

You get a sheet with a row for each method and a column for each seed. `--methods` picks the rows, for example `--methods sprite stretched`, and `--level` sets where `hires` and `partial` go to 48×48 (default 0.6).

| `--methods` | Name on this page |
|---|---|
| `sprite` | the ordinary 32×32 sprite |
| `extended`, `stretched` | direct, extended or stretched |
| `patches` | direct, patches |
| `hires`, `hires-patches` | hires fix, stretched or in patches |
| `partial` | partial pass, stretched |

The default model is Turbo 20-step. The tables above used Regular: add `--checkpoint pytorch/d62-1224/teacher.safetensors`.

**Not every row can be drawn this way:**

- `draw.py` has no option for hires fix or the partial pass with extended positions, the partial pass in patches, or hard edges. The pieces are in `canvas.py`: `Whole(backend, "extended")` and `Patches(backend, fade=False)`.
- 3×3 patches, patches that don't share their last estimate, and the scripts that measured pieces, changed pixels and colour jumps aren't in this code.

## The code

- [`canvas.py`](canvas.py): the model on a canvas of any size that divides by 4, the patches, and the sampler. `model.py` is unchanged.
- [`enlarge.py`](enlarge.py): 32×32 to 48×48 with [Scale3x](https://www.scale2x.it/algorithm).
- [`draw.py`](draw.py): the methods and the sheet.
- [`prompts.txt`](prompts.txt): the 16 prompts and the seeds of the test.

Test: `python -m pytest research/stretched-position-encoding/test_stretched_position_encoding.py`

## Sources

- **Used:** rotary positions, from Su and others, [RoFormer](https://arxiv.org/abs/2104.09864); self-conditioning, from Chen, Zhang and Hinton, [Analog Bits](https://arxiv.org/abs/2208.04202); [Scale3x](https://www.scale2x.it/algorithm), from the Scale2x project; hires fix, which comes from a user interface rather than a paper: the [AUTOMATIC1111 web UI](https://github.com/AUTOMATIC1111/stable-diffusion-webui/commit/6d7ca54a1a9f448419acb31a54c5e28f3e4bcc4c), and [ComfyUI's version](https://comfyanonymous.github.io/ComfyUI_examples/2_pass_txt2img/).
- **Adapted:** patches blended at every step, from Bar-Tal and others, [MultiDiffusion](https://arxiv.org/abs/2302.08113).
- **Related.** These were published earlier by others, though our code didn't start from them:
  - Stretched positions: Chen and others, [Position Interpolation](https://arxiv.org/abs/2306.15595), and Issachar and others, [DyPE](https://arxiv.org/abs/2510.20766).
  - The matched noise level: Esser and others, [Scaling Rectified Flow Transformers](https://arxiv.org/abs/2403.03206), equation 23.
  - Noise carried over to finer pixels: Chang and others, [How I Warped Your Noise](https://arxiv.org/abs/2504.03072), equation 2.
  - Restarting from a noised picture: Meng and others, [SDEdit](https://arxiv.org/abs/2108.01073).
  - Patches that count less towards their edges: Barbero Jiménez, [Mixture of Diffusers](https://arxiv.org/abs/2302.02412).
- **Ours:** sharing the last estimate between patches, and the colour merge and halving around Scale3x.
