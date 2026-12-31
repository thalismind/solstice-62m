# Stretched position encoding for higher-resolution sampling

*Part of the [Solstice 62M model card](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). More pages: [experiments](README.md), [docs index](../README.md).*

Can the 32×32 model draw a 48×48 sprite without any training? **Short answer: yes, in one piece, if its sense of position is stretched over the larger canvas.** Splitting the canvas into patches was worse in every form we tried.

**The stretched methods are in the ComfyUI nodes** on GitHub, newer than release 0.7.0, as [Pixel Art 48 px Sampler](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#48-px-sprites). `generate.py` always draws 32×32. This page is the first test behind that node, on 16 subjects. The code is in [`research/stretched-position-encoding`](https://github.com/thalismind/solstice-62m/tree/main/research/stretched-position-encoding) on GitHub.

![Six subjects drawn at 32x32 and five ways at 48x48](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/experiment-48px-methods.png)

*Every 48×48 sprite in a row has the same prompt, and starts from the same noise or from the 32×32 draw on the left. The cat in the fourth column has two tails: the one fault we counted there.*

## Stretched or extended

Solstice knows where a pixel is from [rotary position encoding](https://arxiv.org/abs/2104.09864). Its coarser grid, for example, has positions 0 to 15. A 48×48 canvas needs 24 there, and there are two ways to number them:

- **Extended:** keep counting, 0 to 23. The model has never seen 16 to 23, and draws the subject again to fill the space. **16 of 16 sprites had a repeated subject.**
- **Stretched:** spread 0 to 15 over all 24. To the model the canvas is as large as ever, only finer. **None of 16 repeated the subject;** one had an extra part.

Stretching isn't a new idea. [Position Interpolation](https://arxiv.org/abs/2306.15595) does the same to let language models read longer texts, and [DyPE](https://arxiv.org/abs/2510.20766) changes positions while drawing large images. Both are related work: our code wasn't based on them.

## Three ways to draw

- **Direct:** start from noise at 48×48. You get a different sprite from the 32×32 one with the same seed, and it fills more of the canvas.
- **[Hires fix](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features#hires-fix):** finish the 32×32 sprite, enlarge it, add noise back up to a start level, and finish at 48×48. This keeps the pose.
- **Partial first pass:** stop the 32×32 sprite at that level instead of finishing it, enlarge, and carry on. ComfyUI users do this with two KSampler (Advanced) nodes. It keeps the pose too, and costs 103 model runs instead of 173, the same as an ordinary sprite.

To enlarge, we merge nearly equal colours, triple the size with [Scale3x](https://www.scale2x.it/algorithm), and halve it using only colours that are already there.

**Patches** are the usual way to draw larger than a model was trained for ([MultiDiffusion](https://arxiv.org/abs/2302.08113)). Here four 32×32 patches overlap by 16 pixels, and their results are blended at every step.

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

**How it was counted.** One viewer, an AI assistant, looked at 16 sprites for each method, one per subject, with the names hidden and the order shuffled. It had already seen another set of the same subjects with the names shown, so this isn't fully blind. A *repeated subject* is a second body or head. An *extra part* is an added limb, lock, gem or the like. The "pieces" column was measured by a script on two seeds per subject.

**Model runs** aren't all the same size: a 48×48 canvas has 2.25 times the pixels of a 32×32 one, and four patches have 4 times. Drawn one at a time on an RTX A6000, a sprite took 6.9 s at 32×32 and 7.0 s at 48×48. We didn't measure large batches.

**Turbo 20-step** behaves the same: 0 of 32 sprites fell into pieces with stretched positions, 16 with extended ones.

## Where to start the second pass

The share of the enlarged sprite's pixels that hires fix changed, and how many sprites of 32 fell into pieces:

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

## Patches: hard edges or fades

| Patches | Colour jump at the edge / beside it | Repeated + extra parts (of 16) |
|---|---|---|
| Direct, hard edge | 86 / 71 | 16 + 0 |
| Direct, 16 px fade | 77 / 70 | 16 + 0 |
| Hires fix, hard edge | 61 / 59 | 6 + 5 |
| Hires fix, 16 px fade | 54 / 56 | 3 + 9 |
| Partial pass, hard edge | 59 / 54 | 1 + 2 |
| Partial pass, 16 px fade | 57 / 54 | 1 + 2 |
| Stretched positions, no patches | 45 / 51 | 0 + 1 |

There is little between them. Hard edges leave a slightly larger jump, but we saw no seam with either, and fading hardly added in-between colours. The patches agree because they share the model's last estimate of the whole sprite ([self-conditioning](https://arxiv.org/abs/2208.04202)). Without that, seams appear.

So the edges aren't the problem. Each patch draws a whole subject, whatever the edges do.

## Limits

- 16 everyday subjects, two seeds each, and one viewer.
- Not tested: LoRAs, ONNX, and sizes above 48×48.
- Stretching at larger sizes may behave differently.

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
