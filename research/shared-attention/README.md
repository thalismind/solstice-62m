# Shared attention

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can the model draw a set of items that look like they belong together? Yes, and the same seed does most of it. Starting a set of swords or shields from the same noise already lines them up. Letting every sprite also look at the first one, at the encoder and decoder's 16×16 positions, adds a little: the outlines of four item sets agree 0.92 instead of 0.88 on Turbo 20-step. Don't use it to draw one character from several sides: the views turn into copies of the front. Tested on Regular and Turbo 20-step with four item sets and three characters, four seeds each.

**It is in the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes)**, as [Pixel Art Item Set Sampler](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#item-set-sampler). Its default is the row "same seed, first, encoder + decoder" below. This page has the method and a test on Solstice 62M 1.0.

![Swords, helmets and a wizard from three sides, drawn with a seed each, with the same seed, and with two kinds of shared attention](experiment-shared-attention.png)

*Turbo 20-step: swords with seed 1, helmets with seed 2, a wizard with seed 1. The sprites were cut out of the [full test sheet](test-sheet-turbo-20.png) and put side by side.*

## Background

Ask for an iron, a gold and a wooden sword, and you get three swords of different lengths at different angles. In a self-attention layer, every part of a picture looks at every other part. If the pictures of one batch can look at each other too, they come out more alike. Nothing is trained.

- **[StyleAligned](https://arxiv.org/abs/2312.02133)** (Hertz and others, 2023) lets every picture in a batch look at the first one. It also gives the attention layers of each picture the same mean and spread as the first one's, a step called AdaIN.

## Method

1. Write one prompt for each sprite in the set.
2. Start them all from the same noise, or each from its own.
3. At every step, in the chosen self-attention blocks, each sprite looks at itself and at the others.

| Setting | Values | What it does |
|---|---|---|
| Noise | same seed, or a seed each | the same noise already makes sprites more alike |
| Looks at | the first, or all the others | the first sprite looks only at itself, so it comes out as it would alone |
| Blocks | enc and dec, or core | 16×16 positions in the encoder and decoder, 8×8 in the core |
| Positions | on or off | off: a part can look anywhere in the other sprite, not mainly at the same place |
| AdaIN | off or on | the extra step of StyleAligned |

The others count as much as the sprite itself (weight 1). Other weights weren't tested.

## Results

Four sets of four items, and three characters from the front, the side and the back. Four seeds each. The number is how far the outlines of a set agree: the mean overlap (IoU) of every two of its sprites, where 1 is all the same. "Gain" is against the same seed without sharing, over the four item sets, with a 95% interval from resampling those sets. With only four sets, take the intervals as a rough guide.

**Turbo 20-step**

| | swords | potions | shields | helmets | four item sets | gain | knight | wizard | woman |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A seed for each sprite | 0.81 | 0.79 | 0.84 | 0.69 | 0.78 | -0.10 [-0.16, -0.03] | 0.74 | 0.67 | 0.74 |
| Same seed | 0.85 | 0.98 | 0.96 | 0.72 | 0.88 | | 0.84 | 0.76 | 0.81 |
| **Same seed, first, encoder + decoder** | 0.89 | 0.99 | 0.99 | 0.81 | 0.92 | +0.04 [+0.02, +0.07] | 0.95 | 0.96 | 0.95 |
| Same seed, first, core | 0.85 | 0.98 | 0.96 | 0.73 | 0.88 | +0.00 [+0.00, +0.00] | 0.87 | 0.77 | 0.83 |
| Same seed, all the others, core | 0.84 | 0.98 | 0.96 | 0.72 | 0.88 | -0.00 [-0.00, +0.00] | 0.87 | 0.91 | 0.86 |
| Same seed, first, core, no positions | 0.65 | 0.91 | 0.95 | 0.71 | 0.80 | -0.07 [-0.15, -0.01] | 0.82 | 0.73 | 0.80 |
| Same seed, first, core, AdaIN | 0.85 | 0.98 | 0.96 | 0.73 | 0.88 | +0.00 [+0.00, +0.01] | 0.88 | 0.83 | 0.83 |
| A seed each, all the others, core | 0.81 | 0.80 | 0.84 | 0.70 | 0.79 | -0.09 [-0.15, -0.03] | 0.73 | 0.83 | 0.76 |

**Regular**

| | swords | potions | shields | helmets | four item sets | gain | knight | wizard | woman |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A seed for each sprite | 0.84 | 0.83 | 0.86 | 0.69 | 0.81 | -0.06 [-0.11, -0.01] | 0.76 | 0.71 | 0.75 |
| Same seed | 0.86 | 0.94 | 0.96 | 0.70 | 0.87 | | 0.85 | 0.76 | 0.81 |
| **Same seed, first, encoder + decoder** | 0.88 | 0.96 | 0.98 | 0.82 | 0.91 | +0.04 [+0.02, +0.09] | 0.97 | 0.98 | 0.95 |
| Same seed, first, core | 0.85 | 0.94 | 0.96 | 0.71 | 0.87 | +0.00 [-0.00, +0.01] | 0.87 | 0.76 | 0.84 |
| Same seed, all the others, core | 0.85 | 0.93 | 0.96 | 0.71 | 0.86 | -0.00 [-0.01, +0.01] | 0.86 | 0.90 | 0.85 |
| Same seed, first, core, no positions | 0.67 | 0.90 | 0.95 | 0.69 | 0.80 | -0.06 [-0.14, -0.01] | 0.83 | 0.69 | 0.81 |
| Same seed, first, core, AdaIN | 0.85 | 0.94 | 0.96 | 0.71 | 0.87 | +0.00 [-0.00, +0.01] | 0.89 | 0.76 | 0.85 |
| A seed each, all the others, core | 0.84 | 0.81 | 0.86 | 0.70 | 0.80 | -0.06 [-0.12, -0.01] | 0.79 | 0.83 | 0.76 |

**How it was judged.** The agreement was computed. It sees only outlines, and for the characters a high number is a fault: a side view shouldn't have the outline of the front. Everything below was judged by eye by one viewer, an AI assistant (Claude Opus 5.6), with the method names shown and no fixed instruction. The agreement of every set is in [`results/`](results), and what was seen of each back view in [`backs.csv`](backs.csv). The full sheets are there for [Regular](test-sheet-regular.png) and [Turbo 20-step](test-sheet-turbo-20.png).

### What worked

- **The same seed.** Shields get one size, and potions one bottle.
- **Looking at the first sprite, in the encoder and decoder.** It lines up the last differences in guards, rims and bosses. Every sword, potion and shield keeps the material or colour it was asked for (96 sprites over the two models).
- **It can tidy a sprite.** With seed 1, the wooden sword has loose pieces beside it. Sharing removes them on Turbo and leaves fewer on Regular.

### What failed

- **Different things in one set.** The largest gain is in the helmets, and it comes at a price: next to a knight's helmet, all eight leather caps lose their plain cap shape, and several look like a hood or an open helmet.
- **A character from several sides.** With the encoder and decoder, 7 of 12 back views show a face, a visor or a beard from the front on Regular, and 10 of 12 on Turbo. With the same seed alone it is 2 of 12 on both. Some of these are close calls at this size. [Reference attention](../reference-attention) that starts later in the draw keeps more of the views.
- **The core alone** leaves the item sets as they are. Looking at all the others there did bring the three wizards closer, by putting the staff in the same hand more often.
- **AdaIN** gained nothing over sharing in the core without it. The means of the item sets are the same. The largest change is a fault: for the Turbo wizard with seed 0, agreement rises from 0.75 to 0.96, because the side view turns into the front. We tried AdaIN only in the core.
- **No positions.** Swords break up or turn into other things.
- **Sharing instead of the same seed.** With a seed each, looking at all the others in the core doesn't bring the item sets together.
- **Extras spread too.** When the first potion has a leaf or a splash, the others can get one.

**Which to use:** the same seed first. Add the encoder and decoder, looking at the first sprite, when the items are the same kind of thing.

## Limits

- Four item sets of four, and three characters. The sword prompts all say "pointing up-right", which lines them up before anything is shared.
- One viewer, who knew which method was which.
- Every setting except the first three rows was tried only in the core.
- Not tested: LoRAs, other weights, and the 10-, 5- and 2-step Turbo models.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU is best.

```sh
python research/shared-attention/draw.py "iron sword, side view" "gold sword, side view" "wooden sword, side view" --out swords.png
```

You get a row each for a seed per sprite, the same seed, and the same seed with sharing. To repeat the test, run this for each model. This is Turbo 20-step; for Regular, use `teacher.safetensors` and put `regular` in the file names in place of `turbo-20`:

```sh
python research/shared-attention/draw.py --sets research/shared-attention/sets.txt --methods all \
  --checkpoint pytorch/d62-1224/student-20-step.safetensors \
  --out turbo-20.png --json research/shared-attention/results/turbo-20.json
python research/shared-attention/table.py
```

`table.py` makes the tables above from the files in `results/`. The new ones take the place of ours.

In your own code, wrap the model. The batch is one or more whole sets:

```python
from sharing import Shared
generate.sample(Shared(backend, size=4), prompts, empty, ..., seeds=[7, 7, 7, 7])
```

## The code

- [`sharing.py`](sharing.py): shared attention and the agreement. `generate.py` and `model.py` are unchanged.
- [`draw.py`](draw.py): the sheet.
- [`sets.txt`](sets.txt): the sets of the test.
- [`table.py`](table.py), [`results/`](results) and [`backs.csv`](backs.csv): the numbers on this page and what is behind them.

Test: `python -m pytest research/shared-attention/test_shared_attention.py`

## Sources

- **Adapted:** Hertz, Voynov, Fruchter and Cohen-Or, [Style Aligned Image Generation via Shared Attention](https://arxiv.org/abs/2312.02133). Each picture looks at the first one in the batch. Our default leaves out their AdaIN step and shares only in the encoder and decoder blocks.
- **Ours:** the same noise for the whole set, looking at all the others, and the tests without positions. The code is written from the paper, not from its repository.
