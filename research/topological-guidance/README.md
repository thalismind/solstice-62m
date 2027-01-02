# Topological guidance

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Ask for four coins and the model may draw six. Can we set the number of holes and separate parts of a sprite while it is drawn, without training anything, and so get the number of objects we asked for? **Short answer: not more often than by drawing more seeds.** Counted by eye at the same cost, guidance gave at least one sprite with the right number in 67% of tries, against 66% for drawing more seeds and picking. A single guided sprite is right more often than a single plain one, but it costs one and a half times as much. What the guidance does set is the number of separate *shapes*: it pulls some touching coins apart.

**Correction.** An earlier version of this page called a computed count of connected parts and holes "the right count", and reported a gain from 53% to 75% at equal cost. That isn't a count of objects: four coins that touch are one part, and five diamonds on a card are five "hearts". We have now counted the objects by eye, and that gain is gone.

It is an experiment in this folder. It isn't in `generate.py` or the ComfyUI nodes.

![Five prompts, ten seeds each, without guidance and with it, with the number of objects seen under each sprite](experiment-topological-guidance.png)

*Turbo 20-step, the first ten seed groups of the test, one sprite from each. Each column is one seed. Under each sprite is the number of coins, links, spots or stars we saw. Right, without guidance and with it: gold coins 5 and 8 of 10, chain 2 and 5, mushroom 7 and 10, shield 2 and 2, silver coins 6 and 4. The seeds weren't chosen. The prompts were, for the earlier version, by the computed count.*

## Background

Turn a sprite's transparency into a landscape, where opaque pixels are high. Lower the water level from the top: islands appear and join, and rings of land close around lakes and fill up. **Persistent homology** records when each island and each lake appears and disappears. One that lasts through many levels is a real part or hole. One that lasts a moment is noise.

[Clough and others](https://arxiv.org/abs/1910.01877) (2019) made this into a loss for training networks that outline organs in medical scans: if there should be one hole, the longest-lasting hole should last longer, and all others should vanish. Each birth and each end happens at one pixel, so the loss has a gradient. [MacroGuide](https://arxiv.org/abs/2602.14977) (Maksymiuk, Duplessis and others, 2026) used a topological loss to guide a finished diffusion model at every step, so that it makes ring-shaped molecules. There it moves atoms. Here we do it with pixels.

## Method

At each of the first steps:

1. The model estimates the finished sprite from the noisy one.
2. We compute the parts and holes of that estimate. If they match the target, and would still match with the threshold a little higher or lower, nothing is done.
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

**Cost.** A step with guidance needs a backward pass, which takes 1.1 times the operations of a model run. We counted that once on Turbo, for one sprite, with PyTorch's operation counter (`FlopCounterMode`): forward and backward together took 2.095 times the forward pass. Nothing was timed, and the script isn't in this folder. A guided Turbo sprite costs 29.9 model runs in place of 20, so **two guided sprites cost the same as three plain ones**.

## Results

23 prompts that weren't used to choose the settings, on Turbo 20-step. A group is 60 model runs: three sprites without guidance, or two with it. We counted the objects in the first 16 groups of the 13 prompts that ask for a number, and looked at the first 8 groups of the scissors and the first 4 of the rings and mugs. "Right" means the number asked for; for scissors, rings and mugs it means whole, with the openings open. "Can't tell" isn't right.

| | Right, no guidance | Right, guided | Gain on the same seeds, points | At least one right in 60 runs, no guidance | At least one right in 60 runs, guided | Gain at equal cost, points |
|---|---:|---:|---:|---:|---:|---:|
| Chains | 23% | 41% | +14 [-1, +34] | 53% | 59% | +6 [-14, +23] |
| Coins | 61% | 62% | +4 [-13, +25] | 89% | 80% | -9 [-25, +0] |
| Hearts, pips, spots and stars | 26% | 48% | +19 [+5, +35] | 57% | 62% | +5 [-8, +19] |
| **All prompts with a number** | 36% | 50% | +13 [+2, +24] | 66% | 67% | +1 [-9, +11] |
| Scissors, whole with both handles open | 70% | 78% | +16 [-5, +41] | 91% | 91% | +0 [-16, +12] |
| **Numbers and scissors** | 44% | 57% | +13 [+4, +24] | 72% | 72% | +1 [-7, +9] |
| Rings and mugs, whole and open | 99% | 100% | +2 [+0, +8] | 100% | 100% | +0 [+0, +0] |

The brackets are 95% intervals from resampling the prompts and then the groups, worked out by [`table.py`](table.py). The gain on the same seeds leaves out the third plain sprite of each group.

**At equal cost there is no gain that we can see.** Guidance was ahead on 7 of the 17 prompts with a number or scissors, behind on 5 and level on 5. The last two columns have the computed count on the same sprites:

| Prompt | Right, no guidance | Right, guided | One right in 60 runs, no guidance | One right in 60 runs, guided | Computed match, no guidance | Computed match, guided |
|---|---:|---:|---:|---:|---:|---:|
| gold ring with a red ruby, front view | 100% | 100% | 100% | 100% | 100% | 100% |
| wooden ring, front view | 92% | 100% | 100% | 100% | 92% | 100% |
| black iron ring with a green gem, front view | 100% | 100% | 100% | 100% | 100% | 100% |
| red coffee mug, side view | 100% | 100% | 100% | 100% | 100% | 100% |
| white teacup with a handle, side view | 100% | 100% | 100% | 100% | 92% | 100% |
| pewter tankard with a handle, side view | 100% | 100% | 100% | 100% | 100% | 100% |
| scissors with blue handles, pointing up | 100% | 94% | 100% | 100% | 96% | 100% |
| golden sewing scissors, pointing down | 38% | 31% | 75% | 62% | 46% | 44% |
| scissors with black handles, closed, pointing up | 83% | 94% | 100% | 100% | 79% | 100% |
| garden scissors with green handles, pointing down | 58% | 94% | 88% | 100% | 58% | 94% |
| silver chain with two links, horizontal | 19% | 41% | 50% | 69% | 40% | 88% |
| steel chain with three links, vertical | 17% | 28% | 44% | 56% | 10% | 56% |
| rusty chain with three big links, side by side | 48% | 88% | 88% | 100% | 31% | 91% |
| bronze chain with four oval links, horizontal | 10% | 6% | 31% | 12% | 10% | 6% |
| two gold coins, side by side, separate | 88% | 81% | 100% | 100% | 4% | 53% |
| three silver coins in a row, separate | 60% | 50% | 88% | 75% | 0% | 3% |
| four gold coins in two rows | 65% | 94% | 100% | 100% | 2% | 78% |
| five bronze coins, separate | 33% | 25% | 69% | 44% | 0% | 6% |
| playing card, five of hearts | 2% | 3% | 6% | 6% | 31% | 88% |
| white die showing four black pips, front view | 44% | 50% | 88% | 75% | 42% | 50% |
| red mushroom with three white spots, front view | 42% | 97% | 94% | 100% | 42% | 100% |
| blue shield with three yellow stars, front view | 10% | 31% | 25% | 50% | 15% | 44% |
| green dragon egg with five yellow spots, front view | 33% | 59% | 75% | 81% | 23% | 38% |

**Coins that were asked to be separate.** Here we also ask that no two touch:

| Right number, none touching | No guidance | Guided | One in 60 runs, no guidance | One in 60 runs, guided |
|---|---:|---:|---:|---:|
| two gold coins, side by side, separate | 2% | 38% | 6% | 69% |
| three silver coins in a row, separate | 0% | 3% | 0% | 6% |
| five bronze coins, separate | 0% | 0% | 0% | 0% |

With two coins it often works. With three or five it almost never does.

**On Regular** we counted the first 16 seeds of 12 of the prompts, guided from noise level 1 to 0.76. That adds 16% to the cost (119.4 model runs in place of 103). The same seeds in both columns:

| | Right, no guidance | Right, guided | Gain, points |
|---|---:|---:|---:|
| Chains | 16% | 12% | -3 [-19, +12] |
| Coins | 70% | 66% | -5 [-20, +9] |
| Hearts, pips, spots and stars | 22% | 49% | +26 [+6, +46] |
| **All prompts with a number** | 39% | 48% | +10 [-4, +24] |
| Scissors, whole with both handles open | 50% | 25% | -25 [-56, +12] |
| **Numbers and scissors** | 40% | 46% | +7 [-7, +22] |

That is 11 prompts with a number and one of scissors. Only the hearts, pips, spots and stars have an interval above 0. We have no comparison at equal cost on Regular.

### The computed count

The guidance works on connected parts and holes, and the earlier version judged it by the same measure. It disagrees with the objects we saw in both directions. Turbo, the 13 prompts with a number:

| | Computed match, wrong number, no guidance | Right number, no computed match, no guidance | Computed match, wrong number, guided | Right number, no computed match, guided |
|---|---:|---:|---:|---:|
| Chains | 18 of 44 | 19 of 45 | 32 of 77 | 7 of 52 |
| Coins | 1 of 3 | 116 of 118 | 8 of 45 | 43 of 80 |
| Hearts, pips, spots and stars | 20 of 73 | 10 of 63 | 34 of 102 | 9 of 77 |
| **All 13** | 39 of 120 | 145 of 226 | 74 of 224 | 59 of 209 |

Without guidance, 61% of the coin sprites had the right number, but the coins nearly always touched, so they were computed as fewer parts. The guidance pulls some of them apart, and that looked like a gain in number. Chains and cards go the other way: a ring with a bar across it has the two holes of a two-link chain, and diamonds count as hearts.

The computed count over all 64 groups, for the 13 prompts and the scissors. **It shows that the guidance changes the shapes as it was told to, and nothing about the number of objects:**

| Computed match, same seeds | Model runs | No guidance | With it | Gain, points |
|---|---:|---:|---:|---:|
| Turbo, as above | 29.9 | 29% | 62% | +33 [+22, +44] |
| Turbo, noise levels 1 to 0.8 (5 steps) | 25.5 | 29% | 55% | +27 [+16, +38] |
| Turbo, only the estimate changed, not through the model | 20 | 29% | 33% | +5 [+2, +8] |
| Regular, 12 prompts, noise levels 1 to 0.76 | 119.4 | 17% | 45% | +28 [+14, +43] |

We didn't count objects for the two cheaper versions. The one that changes only the estimate has settings of its own: noise levels 1 to 0.3, up to 8 small steps on the estimate itself that move a pixel by 0.25 of its range at most, and a blur of 0.7 on the map before counting.

### How it was judged

- **The number of objects** was counted by one viewer, an AI assistant (Claude Opus 5.6), by [rules written first](counting-rules.md). Prompts, methods and seeds were hidden, the order was random, and all counts were saved before the names were shown. The viewer had seen the ten seeds in the picture above with their names before.
- **A second reader**, another copy of the same assistant, counted a random tenth again without seeing the first counts:

| | Same number or state | Same answer to "is it right?" |
|---|---:|---:|
| Chains | 26 of 38 | 35 of 38 |
| Coins | 44 of 45 | 45 of 45 |
| Hearts, pips, spots and stars | 50 of 55 | 54 of 55 |
| Scissors | 17 of 19 | 18 of 19 |
| Rings and mugs | 11 of 12 | 11 of 12 |

- So single chain counts are uncertain. The viewer couldn't tell the number of links in 87 of 192 chains without guidance and 26 of 128 with it. The first viewer also met this tenth twice and gave the same numbers, but recognised some of the sprites, so that says little.
- **The computed count** is made on the finished sprite. On transparency the parts and holes have to match the target exactly, and a stray part under 12 pixels or a hole of one pixel means no match. On colour, areas under 3 pixels and holes of one pixel are left out. For the die we compute the holes in its white face; for the mushroom, the white areas, which are three spots and the stem.
- **The rule written before the test fails.** It asked for at least 10 points more at equal cost over the scissors and the prompts with a number, with an interval above 0. The computed count passed that; the real one gives +1 [-7, +9]. The part on rings and mugs, at most 3 points worse, holds.
- **Two older checks** were made for the rule on sprites with a computed match, and not repeated. By eye, with the method hidden, 40 of 123 without guidance and 29 of 134 with it were marked bad: broken, or not what was asked. Nearly all passed two automatic checks, [SigLIP](https://arxiv.org/abs/2303.15343) (so400m) naming the kind of subject and a fault score under 0.95 from [Solstice Sieve](https://huggingface.co/ThalisAI/solstice-sieve).

The sheets have 16 seeds of every prompt, with what we saw under each sprite, or "-" where we didn't count: Turbo from [rings to three links](test-sheet-turbo-20-a.png) and from [three links to spots](test-sheet-turbo-20-b.png), and [Regular](test-sheet-regular.png).

### What worked

These are single sprites, not equal cost. We picked them out after seeing the results.

- **Two gold coins** come apart: right and not touching in 38% of sprites, against 2%.
- **Mushroom spots, four coins in two rows, three big links and garden scissors** are right in 88% to 97% of guided sprites, against 42% to 65%. Three plain seeds already gave a right one in 88% to 100% of groups, so at equal cost little is left.
- **Fewer tangled chains**, where the links can't be counted.

### What failed

- **At equal cost**, the number of objects.
- **Four links.** The bronze chain mostly turns into two or three links: 29 of 32 guided sprites.
- **Three silver coins and five bronze coins** are right no more often, and nearly always still touch.
- **The five of hearts** gets five red shapes, but one guided card in 32 had five hearts.
- **Three stars.** Most guided shields still have four.
- **Golden scissors pointing down.** The two handles often become one loop, on Turbo and on Regular.
- **More push.** While choosing the settings, strength 1 and guiding down to noise level 0.3 gave noise, specks and damaged coins.

**Which to use:** draw more seeds and pick. The guidance may be worth a try when shapes must not touch and there are only two of them.

## Limits

- 23 short prompts of objects, very uneven, and 16 groups of each at most. The intervals leave room for a gain or a loss of about 10 points at equal cost.
- Both readers are the same AI model. No person counted the whole sample.
- What counts as a link is a judgement.
- Not tested: characters, LoRAs, the 10-, 5- and 2-step Turbo models, other text encoders.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use.

```sh
python research/topological-guidance/draw.py "four copper coins in two rows" --parts 4 --holes 0 --out coins.png
python research/topological-guidance/draw.py "playing card, five of hearts" --parts 5 --colour b9281e --ground f0eae2 --out hearts.png
```

You get a sheet with a row for each method and a column for each seed, the computed parts and holes under every sprite, and the number of sprites where they match the target. Count the objects yourself. To repeat the Turbo test:

```sh
python research/topological-guidance/draw.py --prompts research/topological-guidance/prompts.csv \
  --seed 600000 --seeds 192 --methods none guided direct --out test.png
python research/topological-guidance/table.py   # the tables above, from our CSV files
```

`draw.py` draws the sprites again and prints how many match the target for each prompt and method. It doesn't write any CSV file, so `table.py` keeps using ours. Under each sprite it writes the computed parts and holes, such as "4, 0", where our sheets have the number of objects we saw.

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
- [`table.py`](table.py): the numbers on this page.
- [`recount.csv`](recount.csv), [`recount-again.csv`](recount-again.csv): what we saw in each sprite, and the second reader's tenth, by [these rules](counting-rules.md).
- [`results.csv`](results.csv): whether the computed count matches the target, for all 64 groups.
- [`eye.csv`](eye.csv): the older marks by eye, on sprites with a computed match.
- [`checks.csv`](checks.csv): the two automatic checks for every sprite, in the order of `results.csv`. `table.py` doesn't read it, and the code that made it isn't here.
- [`prompts.csv`](prompts.csv): the 23 prompts, their targets and colours.

Test: `python -m pytest research/topological-guidance/test_topological_guidance.py`

## Sources

- **Used:** the loss, equation 3 of Clough, Byrne, Oksuz, Zimmer, Schnabel and King, [A Topological Loss Function for Deep-Learning based Image Segmentation using Persistent Homology](https://arxiv.org/abs/1910.01877). They train a network with it. We don't train.
- **Adapted:** correcting a finished diffusion model with a topological loss at every step, from Maksymiuk, Duplessis, Bronstein, Tong, Duarte and Ceylan, [MacroGuide: Topological Guidance for Macrocycle Generation](https://arxiv.org/abs/2602.14977). They guide atom positions.
- **Related.** Published earlier by others:
  - The gradient of a loss on the estimate, back through a finished model to the noisy picture: Chung and others, [Diffusion Posterior Sampling for General Noisy Inverse Problems](https://arxiv.org/abs/2209.14687), and Bansal and others, [Universal Guidance for Diffusion Models](https://arxiv.org/abs/2302.07121).
  - Training with a loss from persistent homology, so that a picture gets the right number of parts and holes: Hu and others, [Topology-Preserving Deep Image Segmentation](https://arxiv.org/abs/1906.05404).
- **Ours:** using that gradient on sprites with this model, the fixed size of the push, leaving sprites that match the target alone, counting by colour, and when it starts and stops. The code is our own.
