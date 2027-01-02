# Palette guidance: drawing inside a fixed set of colours

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Does it help to hold a sprite to a palette *while* it is drawn, instead of changing its colours at the end? **Short answer: a little.** A pull that starts halfway and grows slowly gives cleaner flat areas with three of the five palettes we tried. Pulls that start earlier redraw the sprite or break it.

**This is already in the tools.** `generate.py --palette` uses it by default, and so does the Pixel Art Palette node in [ComfyUI](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/example_workflows/README.md#palette). For everyday use, start with the [techniques page](../../docs/techniques.md#palette-lock-and-colour-guidance). This page is the test behind those defaults.

**See also:** [Nearest-palette reversal](../nearest-palette-reversal) checks when the palette penalty in step distillation pulls a pixel towards the wrong colour. [Palette margin](../palette-margin) compares masks and margins for that penalty.

![Six subjects in the PICO-8 palette: no palette, snapped at the end, locked, locked with 6 colours, pulled at full strength from the middle, and pulled early](experiment-pico8.png)

*PICO-8. Two seeds of each subject, the same noise across a row. "Full 0.75, in x" on the right is the early, strong pull: the cat and the castle break up.*

## Background

Changing every pixel to the nearest palette colour after drawing is called snapping here. Where the model drew a colour between two palette entries, neighbouring pixels land on different ones and leave specks.

At each step the model makes an estimate of the finished sprite. The pull edits that estimate: each opaque pixel moves towards its nearest palette colour, and the sampler goes on from there. Transparency is never edited. Others steer colours too: [SD-πXL](https://arxiv.org/abs/2410.06236) makes pixel art with a limited palette by optimising each picture against a diffusion model, and [Sliced Wasserstein Guidance](https://arxiv.org/abs/2503.19034) pushes a picture's colours towards those of a reference. Our code came from neither.

## What we compared

| Name | What it does |
|---|---|
| Snap | nothing while drawing, nearest colour at the end |
| Snap, dithered | the same with 4×4 [ordered dithering](https://en.wikipedia.org/wiki/Ordered_dithering) |
| **Lock** (the default) | pull rises from 0 at noise level 0.5 to full at 0, then snap |
| Lock, 6 or 4 colours | the same, with only the entries that sprite uses most |
| Lock, outline | the same, with very dark pixels set to black |
| Full from 0.5 | full pull from noise level 0.5 on |
| Full from 0.5 or 0.75, in x | the same, but the edited estimate is also written into the noisy picture |
| Slow from 1, in x | rising from the first step, also written into the noisy picture |
| Guide, 0.3 or 0.6 | a weak pull from 0.6, no snap |

**"In x" is the stronger form.** The ordinary pull changes only the direction of the next step. Writing the estimate back into the noisy picture, as a [DDIM](https://arxiv.org/abs/2010.02502) step would, commits to it at every step.

**Nearest colour** is measured in [OKLab](https://bottosson.github.io/posts/oklab/) with the two colour axes counted twice. Palettes of one hue or two colours are matched by lightness instead: each sprite's range from dark to light is stretched over the palette's.

## Results

Regular, 30 steps, guidance 4, Prism 60M text encoder. 16 subjects and 2 seeds: 32 sprites for each method and palette.

**Specks:** the share of opaque pixels that match none of their four neighbours. Lower is flatter.

| Palette | Snap | Lock | Snap minus lock | Lock, 6 colours | Lock, 4 colours |
|---|---:|---:|---|---:|---:|
| PICO-8 (16 colours) | 14.2% | 11.8% | **2.4 points** (1.6 to 3.3) | 10.6% | 8.2% |
| NES (53) | 17.0% | 14.9% | **2.2 points** (1.4 to 2.9) | 11.3% | 8.7% |
| Endesga 32 | 19.8% | 17.9% | **1.9 points** (0.9 to 3.1) | 12.9% | 9.3% |
| Game Boy (4) | 8.9% | 8.6% | 0.4 points (-0.1 to 0.8) | - | - |
| Navy and cream (2) | 3.2% | 3.3% | -0.1 points (-0.4 to 0.2) | - | - |

Every other method, in PICO-8:

| Method | Specks | Snap minus it | Became opaque or clear | Different colour from snap |
|---|---:|---|---:|---:|
| Snap | 14.2% | - | 0% | 0% |
| Snap, dithered | 18.6% | -4.4 points (-6.0 to -2.8) | 0% | 7.6% |
| **Lock** | 11.8% | 2.4 points (1.6 to 3.3) | 0.1% | 11.5% |
| Full from 0.5 | 11.7% | 2.5 points (1.4 to 3.5) | 0.1% | 19.7% |
| Full from 0.5, in x | 13.1% | 1.2 points (-0.6 to 3.0) | 0.2% | 33.2% |
| Full from 0.75, in x | 15.5% | -1.2 points (-3.5 to 0.7) | 3.4% | 58.6% |
| Slow from 1, in x | 13.2% | 1.1 points (-0.5 to 2.7) | 4.1% | 47.2% |

In brackets: 95% bootstrap intervals over the 16 subjects. "Became opaque or clear" is the share of the canvas; "different colour" is the share of pixels that are opaque in both.

**How it was judged.** The numbers come from a script. What the sprites look like was judged by eye, by an AI assistant that could see the names of the methods, so there are no rates for it.

## What worked

- **The slow, late pull.** It keeps the drawing and removes some of the specks. Don't expect a different sprite: the gain is a few pixels in each.
- **Six colours per sprite** cleans large palettes the most without losing the subject. Four colours leave fewer specks still, but cost too much (see below). Small things pay for it: a knight's plume loses its red in NES, and a wizard's white beard turns orange in PICO-8.

## What didn't

- **Early pulls.** At high noise the model's estimate is a blurry average. Snapping that picks wrong colours, and the model builds on them: white dragons, a castle full of specks.
- **Writing the estimate into the noisy picture.** Even from the middle it changes three times as many colours as the lock, with no clear gain.
- **Full strength from the middle** is as clean as the lock, but moves more colours away from the ones the model drew.
- **Four colours.** Flatter still, but faces and hair go: in Endesga 32 the red-haired woman gets green skin in one sprite and black and cream hair in the other.
- **Dithering** adds specks at this size, with every palette.
- **Black outlines** change little where the palette has a black. In Endesga 32, whose darkest colour is a navy, they replace it: 41% of the pixels differ from snap, and black isn't in that palette.
- **The weak guide without a snap** leaves about 300 colours in a sprite at strength 0.3 and about 190 at 0.6, on average. It is for a lean towards a palette, not for using one.

**The palette decides the colour words.** PICO-8 has no dark red. The red apple and the red dragon come out brown, whether snapped or locked, and a purple wizard turns maroon when snapped and navy when locked. No method here fixes that.

![Six subjects in the four Game Boy greens](experiment-game-boy.png)

*Game Boy, matched by lightness. Snap and lock are nearly the same here.*

## Limits

- 16 everyday subjects, two seeds, one model. We chose the lock's settings on these same subjects.
- Specks are only part of how clean a sprite looks: an eye can be one pixel too.
- Not tested here: LoRAs and the Turbo models. The [techniques page](../../docs/techniques.md#palette-lock-and-colour-guidance) has settings for Turbo.
- `generate.py --palette-mode scheme`, which turns hues towards two to four colours, isn't part of this test.

## How to run

Run this from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU takes minutes for the full sheet; a CPU takes much longer.

```sh
python research/palette-guidance/compare_palettes.py --palette pico8 --out pico8.png
```

You get the sheet and a `.json` with the numbers. `--palette` takes `pico8`, `gb`, `nes`, `endesga32` or your own colours (`"#1b1f3b,#e8e3d3"` is the navy and cream above), `--methods` picks the columns, and prompts on the command line replace the 16 of the test:

```sh
python research/palette-guidance/compare_palettes.py "red dragon" "small wooden house" --palette nes --methods plain snap lock lock-6 --out mine.png
```

To draw one sprite with the lock, use `generate.py --palette`.

## The code

- [`palette.py`](../../palette.py), at the top of the repository: the lock, the guide, the colour matching and the built-in palettes.
- [`pulls.py`](pulls.py): the pulls that were worse, and the measurements.
- [`compare_palettes.py`](compare_palettes.py): the methods and the sheet.
- [`results`](results): every sprite and every number on this page. The sheets: [PICO-8](results/pico8.png), [NES](results/nes.png), [Endesga 32](results/endesga32.png), [Game Boy](results/gb.png) and [navy and cream](results/duo.png), each with a `.json`.
- [`prompts.txt`](prompts.txt): the 16 prompts. The seeds are 42 and 43.

Test: `python -m pytest research/palette-guidance/test_palette_guidance.py`

## Sources

- **Used:** the OKLab colour space, from Björn Ottosson, [A perceptual color space for image processing](https://bottosson.github.io/posts/oklab/); [ordered dithering](https://en.wikipedia.org/wiki/Ordered_dithering) with a 4×4 Bayer matrix; the palettes [PICO-8](https://lospec.com/palette-list/pico-8) (Lexaloffle), [Endesga 32](https://lospec.com/palette-list/endesga-32) (ENDESGA), [NES](https://lospec.com/palette-list/nintendo-entertainment-system) and [Game Boy](https://lospec.com/palette-list/original-gameboy).
- **Related.** Published by others, though our code didn't start from them:
  - Pixel art with a fixed palette: Binninger and Sorkine-Hornung, [SD-πXL](https://arxiv.org/abs/2410.06236).
  - Colours steered while drawing: Lobashev, Larchenko and Guskov, [Color Conditional Generation with Sliced Wasserstein Guidance](https://arxiv.org/abs/2503.19034).
  - The step that rebuilds the noisy picture from an estimate: Song, Meng and Ermon, [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).
- **Ours:** the slow rise, matching by lightness for small palettes, and the limit on colours per sprite.
