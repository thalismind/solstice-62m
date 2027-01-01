# Topological guidance

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Ask for four coins and the model may draw six, or four that touch. Can we set the number of holes and separate parts of a sprite while it is drawn, without training anything? **Short answer: often, for small counts.** At the same cost, guidance gave at least one sprite with the right count in 75% of tries, against 53% for drawing more seeds and picking. Two links, four coins in two rows and three spots gain the most. Four links and three or five separate coins still mostly fail. It sets a count, not a subject: a five of hearts from Turbo gets five red shapes, and few of them are hearts.

It is an experiment in this folder. It isn't in `generate.py` or the ComfyUI nodes.

![Five prompts, ten seeds each, without guidance and with it](experiment-topological-guidance.png)

*Turbo 20-step, the first ten seed groups of the test, one sprite from each. Each column is one seed. "right" means the count is what was asked. The seeds weren't chosen. The prompts were, to show large gains, a smaller one (the shield) and a failure (three silver coins).*

## Background

Turn a sprite's transparency into a landscape, where opaque pixels are high. Lower the water level from the top: islands appear and join, and rings of land close around lakes and fill up. **Persistent homology** records when each island and each lake appears and disappears. One that lasts through many levels is a real part or hole. One that lasts a moment is noise.

[Clough and others](https://arxiv.org/abs/1910.01877) (2019) made this into a loss for training networks that outline organs in medical scans: if there should be one hole, the longest-lasting hole should last longer, and all others should vanish. Each birth and each end happens at one pixel, so the loss has a gradient. [MacroGuide](https://arxiv.org/abs/2602.14977) (Maksymiuk, Duplessis and others, 2026) used a topological loss to guide a finished diffusion model at every step, so that it makes ring-shaped molecules. There it moves atoms. Here we do it with pixels.

## Method

At each of the first steps:

1. The model estimates the finished sprite from the noisy one.
2. We count the parts and holes of that estimate. If the count is right, and would stay right with the threshold a little higher or lower, nothing is done.
3. If not, we take the loss of Clough and others (their equation 3) and follow its gradient back **through the model** to the noisy sprite.
4. The estimate moves against that gradient, by a fixed amount.

The loss itself touches only a few pixels. Going through the model turns that into a change of the whole drawing: a coin moves aside, or a closed handle opens.

To count by colour, such as pips on a card, we use how close each pixel is to that colour in place of transparency. Parts may touch at corners and still be one part.

| Setting | Value | What it does |
|---|---|---|
| Parts, holes | you choose | either can be left free |
| Strength | 0.6 | size of the push: the root mean square of the change, where colours run from -1 to 1 |
| Noise levels | 1 to 0.6 | the first 9 of Turbo's 20 steps; on Regular 1 to 0.76 |
| Colour, ground | none | count areas of one colour on another |
| Other | guidance 4, Prism 60M text encoder | the normal settings |

**Cost.** A step with guidance needs a backward pass, which takes 1.1 times the operations of a model run. We counted that once on Turbo, for one sprite, with PyTorch's operation counter (`FlopCounterMode`): forward and backward together took 2.09 times the forward pass. Nothing was timed, and the script isn't in this folder. A guided Turbo sprite costs 29.9 model runs in place of 20, so **two guided sprites cost the same as three plain ones**.

## Results

23 prompts that weren't used to choose the settings, 64 groups of seeds each, Turbo 20-step. A group is 60 model runs: three sprites without guidance, or two with it. All prompts and targets are in [`prompts.csv`](prompts.csv).

| | Right count, no guidance | Right count, guided | At least one right in 60 runs, no guidance | At least one right in 60 runs, guided | Gain at equal cost, points |
|---|---:|---:|---:|---:|---:|
| Rings and mugs | 97% | 100% | 100% | 100% | +0 [+0, +0] |
| Scissors | 63% | 86% | 88% | 96% | +8 [+0, +22] |
| Chains | 23% | 60% | 50% | 73% | +22 [+2, +38] |
| Separate coins | 2% | 37% | 5% | 48% | +42 [+8, +78] |
| Counting by colour | 30% | 64% | 64% | 82% | +18 [+4, +33] |
| **The last four together** | 30% | 62% | 53% | 75% | +22 [+11, +35] |

The brackets are 95% intervals from resampling the prompts and then the groups, worked out by [`table.py`](table.py). They are wide because the prompts differ so much:

| Prompt | Right count, no guidance | Right count, guided | Marked bad by eye, no guidance | Marked bad by eye, guided |
|---|---:|---:|---:|---:|
| gold ring with a red ruby, front view | 100% | 100% | 0 of 6 | 0 of 6 |
| wooden ring, front view | 98% | 100% | 0 of 6 | 2 of 6 |
| black iron ring with a green gem, front view | 98% | 100% | 0 of 6 | 1 of 6 |
| red coffee mug, side view | 95% | 100% | 0 of 6 | 0 of 6 |
| white teacup with a handle, side view | 95% | 99% | 1 of 6 | 0 of 6 |
| pewter tankard with a handle, side view | 96% | 99% | 0 of 6 | 1 of 6 |
| scissors with blue handles, pointing up | 91% | 99% | 0 of 6 | 0 of 6 |
| golden sewing scissors, pointing down | 28% | 64% | 4 of 6 | 2 of 6 |
| scissors with black handles, closed, pointing up | 81% | 98% | 1 of 6 | 0 of 6 |
| garden scissors with green handles, pointing down | 53% | 84% | 2 of 6 | 0 of 6 |
| silver chain with two links, horizontal | 31% | 88% | 5 of 6 | 1 of 6 |
| steel chain with three links, vertical | 20% | 55% | 4 of 6 | 4 of 6 |
| rusty chain with three big links, side by side | 33% | 90% | 3 of 6 | 1 of 6 |
| bronze chain with four oval links, horizontal | 9% | 9% | 6 of 6 | 3 of 6 |
| two gold coins, side by side, separate | 6% | 54% | 2 of 6 | 0 of 6 |
| three silver coins in a row, separate | 0% | 6% | none to mark | 2 of 6 |
| four gold coins in two rows | 2% | 84% | 0 of 3 | 0 of 6 |
| five bronze coins, separate | 0% | 2% | none to mark | 2 of 2 |
| playing card, five of hearts | 31% | 88% | 6 of 6 | 5 of 6 |
| white die showing four black pips, front view | 39% | 57% | 0 of 6 | 0 of 6 |
| red mushroom with three white spots, front view | 44% | 98% | 0 of 6 | 0 of 6 |
| blue shield with three yellow stars, front view | 14% | 42% | 4 of 6 | 0 of 6 |
| green dragon egg with five yellow spots, front view | 23% | 34% | 2 of 6 | 5 of 6 |

**Cheaper versions**, compared with no guidance on the same seeds:

| The last four subjects together | Model runs | Right count, no guidance | Right count, with it | Gain, points |
|---|---:|---:|---:|---:|
| As above | 29.9 | 29% | 62% | +33 [+22, +44] |
| Noise levels 1 to 0.8 (5 steps) | 25.5 | 29% | 55% | +27 [+16, +38] |
| Only the estimate changed, not through the model | 20 | 29% | 33% | +5 [+2, +8] |

The last row has settings of its own: noise levels 1 to 0.3, up to 8 small steps on the estimate itself that move a pixel by 0.25 of its range at most, and a blur of 0.7 on the map before counting. The other rows use the settings above.

**On Regular** we ran a smaller check: 12 of the prompts, 64 seeds each, guided from noise level 1 to 0.76. That adds 16% to the cost (119.4 model runs in place of 103). Same seeds in both columns:

| | Right count, no guidance | Right count, guided | Gain, points |
|---|---:|---:|---:|
| Scissors | 45% | 41% | -5 [-20, +9] |
| Chains | 9% | 14% | +5 [-6, +17] |
| Separate coins | 0% | 34% | +34 [+4, +66] |
| Counting by colour | 28% | 67% | +38 [+29, +48] |
| **The last four together** | 17% | 45% | +28 [+14, +43] |

Coins and counting by colour gain as they do on Turbo. Scissors (one prompt) and chains (two) don't. Regular draws more clear hearts on the card than Turbo does, but they are still mixed with diamonds and blobs, with guidance or without. All 12 prompts are on [the Regular sheet](test-sheet-regular.png). Nobody marked these sprites with the method hidden.

### How it was judged

- **The count** was computed on the finished sprite. On transparency it has to match exactly, and a stray part under 12 pixels or a hole of one pixel makes it wrong. On colour, areas under 3 pixels and holes of one pixel are left out. For the die we count the holes in its white face; for the mushroom, the white areas, which are three spots and the stem.
- **By eye**, by one viewer, an AI assistant (Claude Opus 5.6). Up to six sprites with the right count were drawn at random for each prompt and method, and mixed with the method hidden. Each was marked bad if it was broken or didn't show what was asked, such as the wrong number of whole coins. The marks were saved before the methods were shown: 29 of 134 with guidance and 40 of 123 without, a difference of -11 points [-23, +2]. Groups the viewer had already seen with names were left out. The marks are in [`eye.csv`](eye.csv), the counts in [`results.csv`](results.csv).
- **The rule was written before the test**: at least 10 points more at equal cost over the last four subjects, with an interval above 0; rings and mugs, which were already right, at most 3 points worse; and, among sprites with the right count, at most 10 points more marked bad by eye, and at most 5 points fewer passing two automatic checks (the right kind of subject, and our flaw detector). All of it held. Of the sprites with the right count over the last four subjects, 100% passed both automatic checks without guidance and 99.9% with it. The checks were [SigLIP](https://arxiv.org/abs/2303.15343) (so400m) naming the right kind of subject, and a fault score under 0.95 from [Solstice Sieve](https://huggingface.co/ThalisAI/solstice-sieve). They pass nearly everything, so the marks by eye say more. Every sprite's two answers are in [`checks.csv`](checks.csv), in the same order as in `results.csv`; the code that made them isn't in this folder.

Sixteen seeds of every prompt are on two sheets: [rings to three links](test-sheet-turbo-20-a.png) and [three links to spots](test-sheet-turbo-20-b.png).

### What worked

- **Coins in two rows.** Four coins that touch, or six in a heap, become four with a gap between them.
- **Chains of two, and three big links.** Tangles become a figure of eight, or a clover of three rings.
- **Scissor handles** that were filled in open up.
- **Spots, pips and stars.** The extra ones go and the rest are spread out again. Mushrooms go from 44% to 98%.
- **The drawing stays clean.** Outlines and shading look like those without guidance, and sprites that were already right change little.

### What failed

- **Four links, and three or five separate coins.** The bronze chain mostly turns into two or three links. Three coins in a row stay touching; there is little room for gaps on 32 pixels. Some of the few that count as right do so through junk in the corners.
- **Golden scissors pointing down** gain on Turbo, but where they fail, the two handles have often become one loop. On Regular it happens to scissors that were right without guidance, and this prompt gains nothing.
- **A right count that isn't the right thing.** A ring with a bar across it has the holes of a chain. Two pairs of touching coins are two parts. On the card, 11 of the 12 marked sprites were bad with or without guidance, because the shapes were diamonds or blobs.
- **Specks and odd pieces** now and then: loose pixels near the edge, a red loop on golden scissors, an egg with a piece missing. On the egg, five of six guided sprites were marked bad, against two of six without.
- **Changing only the estimate**, without going through the model, is nearly free and does little.
- **More push.** While choosing the settings, strength 1 and guiding down to noise level 0.3 gave noise, specks and damaged coins.

**Which to use:** draw a few seeds first. If more than half have the right count, picking is enough: with three plain seeds, one was nearly always right. Use the guidance when the count is rarely right and the number is small.

## Limits

- 23 short prompts of objects. The gain is very uneven between them.
- One viewer. Knowing what guided sprites tend to look like may have given some away.
- Only seeds with a right count were marked by eye.
- Not tested: characters, LoRAs, the 10-, 5- and 2-step Turbo models, other text encoders.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use.

```sh
python research/topological-guidance/draw.py "four copper coins in two rows" --parts 4 --holes 0 --out coins.png
python research/topological-guidance/draw.py "playing card, five of hearts" --parts 5 --colour b9281e --ground f0eae2 --out hearts.png
```

You get a sheet with a row for each method and a column for each seed, the parts and holes under every sprite, and the number of sprites that are right. To repeat the Turbo test:

```sh
python research/topological-guidance/draw.py --prompts research/topological-guidance/prompts.csv \
  --seed 600000 --seeds 192 --methods none guided direct --out test.png
python research/topological-guidance/table.py   # the counts, intervals and marks above, from our results.csv and eye.csv
```

`draw.py` draws the sprites again and prints how many are right for each prompt and method. It doesn't write `results.csv` or `eye.csv`, so `table.py` keeps using our files. It also writes the count under each sprite, such as "4, 0", where our sheets say "right" or "-".

Group g is seeds 600000 + 3g and the two after it; guidance used the first two, the cheaper versions the first. For the shorter guidance, add `--t-end 0.8`. For Regular, add `--checkpoint pytorch/d62-1224/teacher.safetensors --t-end 0.76`. Regular runs the model twice a step below noise level 0.75, and this code doesn't guide those steps.

In your own code, wrap the model:

```python
from topology import ThroughModel, Topology
guided = ThroughModel(backend, Topology(parts=4, holes=0), strength=0.6)
generate.sample(guided, condition, empty, backend.steps, 4.0, 0, backend.sampler, 1)
```

## The code

- [`topology.py`](topology.py): the count, the loss and the guidance, in plain Python and PyTorch. `generate.py` and `model.py` are unchanged.
- [`draw.py`](draw.py): the sheet.
- [`table.py`](table.py), [`results.csv`](results.csv), [`eye.csv`](eye.csv): the numbers on this page.
- [`checks.csv`](checks.csv): the two automatic checks for every sprite. `table.py` doesn't read it.
- [`prompts.csv`](prompts.csv): the 23 prompts, their targets and colours.

Test: `python -m pytest research/topological-guidance/test_topological_guidance.py`

## Sources

- **Used:** the loss, equation 3 of Clough, Byrne, Oksuz, Zimmer, Schnabel and King, [A Topological Loss Function for Deep-Learning based Image Segmentation using Persistent Homology](https://arxiv.org/abs/1910.01877). They train a network with it. We don't train.
- **Adapted:** correcting a finished diffusion model with a topological loss at every step, from Maksymiuk, Duplessis, Bronstein, Tong, Duarte and Ceylan, [MacroGuide: Topological Guidance for Macrocycle Generation](https://arxiv.org/abs/2602.14977). They guide atom positions.
- **Ours:** the gradient through this model to a noisy sprite, the fixed size of the push, leaving right counts alone, counting by colour, and when it starts and stops. The code is our own.
