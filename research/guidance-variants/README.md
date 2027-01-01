# Guidance variants: APG, CFG-Zero\*, CFG++, PAG and guidance schedules

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Is there a better form of guidance for the Regular model than plain guidance at 4? **Short answer: none that we found.** The variants do little. *When* guidance is on matters much more than which formula it uses: switched on from the start, it gives tidier sprites that all look alike. We kept guidance 4, only at noise level 0.75 and below.

None of these is an option of `generate.py` or a ComfyUI node. The code here is for comparing them.

![Cat faces and grey teapots, eight seeds each, with ten kinds of guidance](experiment-guidance.png)

*The same eight seeds in every row. CFG-Zero\* at 4 is almost identical to the default. With guidance at every noise level most of the cats turn white, and with guidance falling from 7 all eight do; the teapots get plain. The seventh teapot falls apart with CFG++ and with guidance only from 0.5 down.*

## Background

Ordinary guidance ([Ho and Salimans](https://arxiv.org/abs/2207.12598)), or CFG, runs the model twice, with the prompt and with an empty one, and pushes the result away from the empty one. A higher weight follows the prompt better. Too high a weight gives harsh colours and less variety. Each of these changes one part of that:

- **APG** ([Sadat, Hilliges and Weber](https://arxiv.org/abs/2410.02416)) removes the part of the push that only makes the picture stronger, so that high weights don't oversaturate. It can also limit the length of the push, and add a negative share of the previous step's.
- **CFG-Zero\*** ([Fan and others](https://arxiv.org/abs/2503.18886)) was made for flow matching, the kind of model Solstice is. It first scales the empty run to fit the other one. It also skips the first steps.
- **CFG++** ([Chung and others](https://arxiv.org/abs/2406.08070)) puts noise back with the empty run's noise instead of the guided one. Its weight is between 0 and 1.
- **PAG** ([Ahn and others](https://arxiv.org/abs/2403.17377)) pushes away from a third run, in which self-attention is replaced by the identity: every token sees only itself.
- **Schedules.** [Kynkäänniemi and others](https://arxiv.org/abs/2404.07724) use guidance only in a middle range of noise levels. [Wang and others](https://arxiv.org/abs/2404.13040) compare weights that change while drawing, and find that rising ones work best.

## Our versions

Noise level *t* runs from 1 (pure noise) to 0 (the sprite). The default is guidance 4 at 0.75 and below. The variants use the same range unless the table says otherwise.

- **APG** treats colour and transparency separately, because our transparency is almost black and white. That is our addition. "With limit" is a maximum length of 4 and a momentum of -0.5.
- **CFG-Zero\*** has only the scaling. We left out the skipped first steps, since there is no guidance in the first quarter anyway.
- **CFG++** can be written as ordinary guidance with a weight that changes with every step. With 30 steps and 0.6, that weight is close to 18 × t × (1 − t): at most about 5, halfway.
- **PAG** is used only in the three looped blocks that work on the 8×8 grid, and is added to guidance 4.

## Results

Regular, 30 steps, Prism 60M text encoder. 8 prompts and 8 seeds: 64 sprites for each row. All changes are against the default.

| Setting | Model runs | Canvas changed | Colours | Change in colours | Variety | Change in variety |
|---|---:|---:|---:|---|---:|---|
| **Guidance 4, the default** | 103 | - | 36.6 | - | 0.166 | - |
| Guidance 7 | 103 | 5.2% | 43.8 | **+7.2** (+3.7 to +11.0) | 0.163 | **-0.002** (-0.005 to 0.000) |
| APG 7 | 103 | 5.5% | 44.7 | **+8.2** (+3.9 to +12.7) | 0.164 | -0.002 (-0.004 to 0.000) |
| APG 7, with limit | 103 | 3.9% | 42.1 | **+5.6** (+3.0 to +8.4) | 0.164 | -0.002 (-0.004 to 0.000) |
| APG 10 | 103 | 9.7% | 54.5 | **+17.9** (+10.7 to +24.9) | 0.162 | **-0.004** (-0.007 to -0.001) |
| CFG-Zero\* 4 | 103 | 0.1% | 36.5 | -0.1 (-0.5 to +0.3) | 0.166 | 0.000 (0.000 to 0.000) |
| CFG-Zero\* 7 | 103 | 5.3% | 43.2 | **+6.7** (+3.3 to +10.1) | 0.163 | -0.002 (-0.005 to 0.000) |
| CFG++ 0.6 | 103 | 4.4% | 34.8 | **-1.8** (-3.4 to -0.3) | 0.169 | +0.004 (-0.001 to +0.009) |
| Guidance 4 + PAG 3 | 147 | 4.8% | 39.5 | **+3.0** (+1.5 to +4.2) | 0.161 | **-0.005** (-0.010 to -0.001) |
| Guidance 3 + PAG 3, noise 0 to 1 | 177 | 19.6% | 37.1 | +0.5 (-1.8 to +3.0) | 0.104 | **-0.061** (-0.085 to -0.039) |
| Guidance 4, noise 0 to 1 | 118 | 18.7% | 35.1 | -1.5 (-5.0 to +1.2) | 0.107 | **-0.058** (-0.086 to -0.035) |
| Guidance 4, noise 0 to 0.5 | 89 | 7.0% | 36.3 | -0.3 (-1.4 to +1.0) | 0.174 | **+0.008** (+0.005 to +0.013) |
| Guidance 4, noise 0.1 to 0.75 | 99 | 0.0% | 34.6 | **-2.0** (-3.3 to -0.8) | 0.166 | 0.000 (0.000 to 0.000) |
| Guidance 4, noise 0.25 to 0.9 | 99 | 11.5% | 34.1 | -2.4 (-5.1 to +0.3) | 0.135 | **-0.031** (-0.058 to -0.009) |
| Falling from 7 to 1, noise 0 to 1 | 118 | 20.0% | 33.1 | **-3.5** (-6.8 to 0.0) | 0.096 | **-0.070** (-0.099 to -0.043) |
| Rising from 1 to 7, noise 0 to 1 | 117 | 8.3% | 39.7 | +3.1 (-1.4 to +6.7) | 0.140 | **-0.026** (-0.053 to -0.005) |
| 1, rising to 6 in the middle, noise 0 to 1 | 117 | 8.3% | 35.0 | -1.6 (-4.8 to +1.1) | 0.143 | **-0.023** (-0.048 to -0.005) |

- **Canvas changed** is the share of pixels that became opaque or clear, or moved by more than 48 in colour (RGB distance, 0 to 255 per channel), against the same seed with the default.
- **Colours** is the number of distinct colours among the pixels of a sprite that are not fully clear, after rounding each channel to 16 levels. Extra ones are mostly noise and soft shading.
- **Variety** is how little the outlines of two seeds overlap: 1 minus the shared area over the joint area, averaged over every pair of seeds. 0 means identical outlines. It doesn't see colour.
- In brackets: 95% bootstrap intervals over the 8 prompts. Bold: the interval leaves out 0, before rounding. With this many rows, one or two could do that by chance.
- We also measured how strong the colours are (OKLab chroma). Most rows stay within 2% of the default. Falling weights lower it by 9%, mostly because of the white cats and dominoes, with an interval that just includes 0.

### At the same weight

APG and CFG-Zero\* are meant for high weights, so this compares them with plain guidance at 7:

| Against plain guidance 7 | Canvas changed | Change in colours | Change in colour strength | Change in variety |
|---|---:|---|---|---|
| APG 7 | 2.3% | +1.0 (-0.4 to +2.5) | -0.5% (-2.1% to +0.9%) | +0.001 (-0.001 to +0.002) |
| CFG-Zero\* 7 | 0.5% | -0.5 (-1.2 to +0.1) | +0.2% (0.0% to +0.5%) | 0.000 (-0.001 to +0.001) |

### Guidance and Turbo models

These take the weight as an input and have no empty run, so only a schedule is possible. 64 sprites for each row, against a constant 4:

| Model | Schedule | Canvas changed | Change in variety |
|---|---|---:|---|
| Guidance, 40 steps | 7 falling to 2 | 1.5% | +0.001 (-0.002 to +0.004) |
| Guidance, 40 steps | 2 rising to 7 | 1.3% | -0.002 (-0.006 to +0.002) |
| Guidance, 40 steps | 4, rising to 7 in the middle | 1.2% | **-0.002** (-0.003 to 0.000) |
| Turbo, 10 steps | 7 falling to 2 | 1.7% | -0.001 (-0.003 to +0.001) |
| Turbo, 10 steps | 2 rising to 7 | 0.9% | -0.001 (-0.005 to +0.002) |
| Turbo, 10 steps | 4, rising to 7 in the middle | 0.8% | -0.002 (-0.005 to 0.000) |

## What we saw

- **APG** has little to fix. Plain guidance at 7 doesn't make the colours stronger here, and what it does add, extra shades and specks, APG keeps. At 10 it gets worse.
- **CFG-Zero\*** at 4 can hardly be told from the default, and at 7 from plain guidance 7.
- **CFG++** looks like guidance 4. It loses the seventh teapot, and the black cat's eyes.
- **PAG 3** gives slightly harder contrast, for about 40% more model runs.
- **Guidance at high noise** is the only change you notice at once. Layouts become regular: the one hand with a ragged wrist gets a clean one, and the teapots lose most of their odd extras. But the dominoes and cats turn mostly white, and the outlines become alike. A weight falling from 7 does this most.
- **No guidance below 0.1** saves four model runs and gives two colours fewer. We couldn't see a difference.
- **No guidance above 0.5** keeps the most variety, and the most failures.
- **Rising weights** aren't clearly better here, unlike in the paper. The paper measured other models, mostly on photos.
- **On Guidance and Turbo**, a schedule changes single pixels and small details.

## How it was judged

The numbers come from a script. They measure change, colours and variety, not quality. What the sprites look like was judged by eye by an AI assistant (Claude Opus 5.6) that could see the names, so we give no rates for it.

## Limits

- 8 prompts, chosen because they have parts that can go wrong, and 8 seeds.
- One or two strengths of each method. A different strength might do better.
- Not tested here: CFG-Zero\* with its skipped first steps, PAG in other blocks, and any of these with LoRAs.

## How to run

Run this from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. Use a GPU: all 17 settings took about 25 minutes on ours, which was doing other work too.

```sh
python research/guidance-variants/compare_variants.py --out variants.png
```

You get the sheet and a `.json` with the numbers. Fewer settings, your own prompts, or a Turbo model:

```sh
python research/guidance-variants/compare_variants.py "grey teapot" --methods cfg-4 apg-7 0-1 --out teapot.png

python research/guidance-variants/compare_variants.py --methods cfg-4 falling-7-2 rising-2-7 middle-7 \
  --checkpoint pytorch/d62-1224/student-10-step.safetensors --out turbo.png
```

The first method is the one the others are compared with.

## The code

- [`variants.py`](variants.py): every form of guidance, with its equation. `generate.py`'s sampler is unchanged.
- [`compare_variants.py`](compare_variants.py): the settings, the measurements and the sheet.
- [`results`](results): every sprite and every number on this page: the [Regular sheet](results/regular.png), [guidance 7 against APG and CFG-Zero\*](results/at-7.png), [Guidance 40-step](results/guidance-40-step.png) and [Turbo 10-step](results/student-10-step.png), each with a `.json`.
- [`prompts.txt`](prompts.txt): the 8 prompts. The seeds are 0 to 7.

Test: `python -m pytest research/guidance-variants/test_guidance_variants.py`

## Sources

All code is ours, written from the papers.

- **Used:** Ho and Salimans, [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
- **Used, adapted:** Sadat, Hilliges and Weber, [Eliminating Oversaturation and Artifacts of High Guidance Scales in Diffusion Models](https://arxiv.org/abs/2410.02416) (APG). Ours: colour and transparency separately.
- **Used, in part:** Fan, Zheng, Yeh and Liu, [CFG-Zero\*: Improved Classifier-Free Guidance for Flow Matching Models](https://arxiv.org/abs/2503.18886). Only the scaling.
- **Used, adapted:** Chung, Kim, Park, Nam and Ye, [CFG++: Manifold-constrained Classifier Free Guidance for Diffusion Models](https://arxiv.org/abs/2406.08070). Ours: written for flow matching.
- **Used, adapted:** Ahn and others, [Self-Rectifying Diffusion Sampling with Perturbed-Attention Guidance](https://arxiv.org/abs/2403.17377) (PAG). Ours: in the looped blocks.
- **Used:** Kynkäänniemi and others, [Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models](https://arxiv.org/abs/2404.07724).
- **Used, the idea:** Wang, Dufour, Andreou, Cani, Abrevaya and Picard, [Analysis of Classifier-Free Guidance Weight Schedulers](https://arxiv.org/abs/2404.13040). The schedules we drew are our own.
