# Stretched position encoding for higher-resolution sampling

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can the 32×32 model draw a 48×48 or 64×64 sprite without any training? **Short answer: yes, in one piece, if its position encoding is stretched over the larger canvas.** Splitting the canvas into patches (patched heads) was worse in every form we tried. At 64×64, start from the 32×32 sprite: drawing straight from noise adds parts more often.

**The stretched methods are in the ComfyUI nodes** on GitHub, newer than release 0.7.0, as [Pixel Art 48 px Sampler](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#48-px-sprites), which draws both sizes. `generate.py` always draws 32×32. This page is the test behind that node, on 16 subjects. Most of it is about 48×48; [64×64 has its own section](#6464-sprites).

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

## 64×64 sprites

![Sixteen subjects drawn at 32x32 and four ways at 64x64](experiment-64px-methods.png)

*Regular, the second seed of each prompt: the sprites counted below. Hires fix, the partial pass and two steps start from the 32×32 draw on the left.*

We drew the same 16 prompts and seeds at 64×64 with stretched positions: direct, hires fix and partial pass as above, and one new method. **Two steps** is hires fix to 48×48, then hires fix again to 64×64. Extended positions and patches weren't drawn at this size.

**What changed for 64×64:**

- **Enlarging:** 64 is exactly twice 32, so [Scale2x](https://www.scale2x.it/algorithm) does it in one go, after the same colour merge. From 48 to 64, we apply Scale2x twice and turn each 3×3 block into its most typical pixel.
- **Noise in the partial pass:** each value is split over 2×2 pixels, and twice their mean gives it back. At 48×48 it is split over 3×3 and joined again in twos; here there is nothing to join.

Everything else stayed: start level 0.6, guidance 4, the steps, and positions lined up on pixel centres.

| Method | Repeated subject | Extra part | Stray pixels | Can't be read | Sprites with a fault (of 16) | In 2+ pieces (of 32) | Model runs at 32, 48, 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary 32×32 sprite | 0 | 0 | 0 | 0 | 0 | 0 | 103, 0, 0 |
| Regular, direct | 0 | 2 | 1 | 1 | 3 | 2 | 0, 0, 103 |
| **Regular, hires fix** | 0 | 0 | 1 | 0 | 1 | 0 | 103, 0, 70 |
| **Regular, partial pass** | 0 | 0 | 1 | 0 | 1 | 0 | 33, 0, 70 |
| Regular, two steps | 0 | 0 | 1 | 0 | 1 | 1 | 103, 70, 70 |
| Regular, hires fix from 0.8 | 0 | 0 | 0 | 0 | 0 | 0 | 103, 0, 91 |
| Turbo 20-step, direct | 0 | 2 | 1 | 0 | 3 | 1 | 0, 0, 20 |
| Turbo 20-step, hires fix | 0 | 1 | 1 | 0 | 2 | 0 | 20, 0, 12 |
| Turbo 20-step, partial pass | 0 | 1 | 1 | 0 | 2 | 0 | 8, 0, 12 |
| Turbo 20-step, two steps | 0 | 1 | 1 | 0 | 2 | 0 | 20, 12, 12 |

Counted as at 48×48: one viewer, an AI assistant, one sprite per subject, names hidden and order shuffled. A script also looked for loose pixels. A sprite can have two faults, and a piece here is at least 8 touching pixels. *Can't be read* is an object too broken to tell what it is.

- **Hires fix and the partial pass work, best on Regular.** They keep the 32×32 sprite's pose and redraw its thick outlines with 1-pixel lines. Their one fault there is a loose pixel by the cat's whiskers, which is easy to erase. The partial pass does it with no more model runs than an ordinary sprite, though most of them are on the larger canvas.
- **Direct** fills more of the canvas and has the most detail, but adds to it: the wizard has a second staff, the cat a second length of tail, and the knight's sword is in shreds. The knight's other seed, which we didn't count, came out with loose scraps all around it.
- **Two steps** gained nothing we could see for its extra runs.
- **Turbo** had an extra part on the sword with every method.
- **Small marks can break up**, like the dark marks on the pickup's door.

With 16 sprites per method, differences of one or two sprites say little. The [node's page](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#48-px-sprites) has a count over 36 prompts, these 16 among them. It points the same way: direct had the most faults, and Regular fewer than Turbo. In those sprites we also saw mistakes carry over: what was wrong at 32×32 stayed wrong at 64×64.

## Limits

- 16 everyday subjects, two seeds each, and one viewer.
- We settled on a start level of 0.6 with these same subjects at 48×48. At 64×64 we only compared it with 0.8, and only for hires fix on Regular.
- Not tested: LoRAs, ONNX, and sizes above 64×64.
- At 64×64 we didn't draw extended positions or patches, and didn't measure the time. A 64×64 canvas has 4 times the pixels of a 32×32 one.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU takes seconds; a CPU takes minutes.

```sh
python research/stretched-position-encoding/draw.py "grey owl on a branch, front view" --out owl.png
```

You get a sheet with a row for each method and a column for each seed. `--methods` picks the rows, for example `--methods sprite stretched`, `--size 64` draws 64×64 instead of 48×48, and `--level` sets where `hires` and `partial` go to the larger canvas (default 0.6).

| `--methods` | Name on this page |
|---|---|
| `sprite` | the ordinary 32×32 sprite |
| `extended`, `stretched` | direct, extended or stretched |
| `patches` | direct, patches |
| `hires`, `hires-patches` | hires fix, stretched or in patches |
| `partial` | partial pass, stretched |
| `two-steps` | two steps, stretched (only with `--size 64`) |

The default model is Turbo 20-step. The tables above used Regular: add `--checkpoint pytorch/d62-1224/teacher.safetensors`.

To draw the 64×64 test again, one sheet per prompt with both seeds:

```sh
grep -v '^#' research/stretched-position-encoding/prompts.txt | while read -r seed second prompt; do
  python research/stretched-position-encoding/draw.py "$prompt" --size 64 --seed "$seed" --seeds 2 \
    --checkpoint pytorch/d62-1224/teacher.safetensors --out "out/$seed.png" < /dev/null
done
```

Leave out `--checkpoint` for Turbo, and add `--methods hires --level 0.8` for the 0.8 row. The right-hand column of each sheet is the seed we counted. We drew in batches of 12. In smaller batches, as here, the same seed gives slightly different pixels, and now and then a visibly different sprite: we checked two of the prompts.

**Not every row can be drawn this way:**

- `draw.py` has no option for hires fix or the partial pass with extended positions, the partial pass in patches, or hard edges. The pieces are in `canvas.py`: `Whole(backend, "extended")` and `Patches(backend, fade=False)`.
- 3×3 patches, patches that don't share their last estimate, and the scripts that measured pieces, loose pixels, changed pixels and colour jumps aren't in this code.

## The code

- [`canvas.py`](canvas.py): the model on a canvas of any size that divides by 4, the patches, and the sampler. `model.py` is unchanged.
- [`enlarge.py`](enlarge.py): 32×32 to 48×48 with Scale3x, and to 64×64 with Scale2x ([both](https://www.scale2x.it/algorithm)).
- [`draw.py`](draw.py): the methods and the sheet.
- [`prompts.txt`](prompts.txt): the 16 prompts and the seeds of the test.

Test: `python -m pytest research/stretched-position-encoding/test_stretched_position_encoding.py`

## Sources

- **Used:** rotary positions, from Su and others, [RoFormer](https://arxiv.org/abs/2104.09864); self-conditioning, from Chen, Zhang and Hinton, [Analog Bits](https://arxiv.org/abs/2208.04202); [Scale2x and Scale3x](https://www.scale2x.it/algorithm), from the Scale2x project; hires fix, which comes from a user interface rather than a paper: the [AUTOMATIC1111 web UI](https://github.com/AUTOMATIC1111/stable-diffusion-webui/commit/6d7ca54a1a9f448419acb31a54c5e28f3e4bcc4c), and [ComfyUI's version](https://comfyanonymous.github.io/ComfyUI_examples/2_pass_txt2img/).
- **Adapted:** patches blended at every step, from Bar-Tal and others, [MultiDiffusion](https://arxiv.org/abs/2302.08113).
- **Related.** These were published earlier by others, though our code didn't start from them:
  - Stretched positions: Chen and others, [Position Interpolation](https://arxiv.org/abs/2306.15595), and Issachar and others, [DyPE](https://arxiv.org/abs/2510.20766). Peng and others, [YaRN](https://arxiv.org/abs/2309.00071), don't stretch every frequency alike.
  - Larger pictures from a finished model, without training and with fewer repeated objects: He and others, [ScaleCrafter](https://arxiv.org/abs/2310.07702), Huang and others, [FouriScale](https://arxiv.org/abs/2403.12963), Zhang and others, [HiDiffusion](https://arxiv.org/abs/2311.17528), and Du and others, [DemoFusion](https://arxiv.org/abs/2311.16973).
  - The matched noise level: Esser and others, [Scaling Rectified Flow Transformers](https://arxiv.org/abs/2403.03206), equation 23.
  - Noise carried over to finer pixels: Chang and others, [How I Warped Your Noise](https://arxiv.org/abs/2504.03072), equation 2.
  - Restarting from a noised picture: Meng and others, [SDEdit](https://arxiv.org/abs/2108.01073).
  - Patches that count less towards their edges: Barbero Jiménez, [Mixture of Diffusers](https://arxiv.org/abs/2302.02412).
- **Ours:** sharing the last estimate between patches, and the colour merge before Scale2x and Scale3x and the reduction after them.
