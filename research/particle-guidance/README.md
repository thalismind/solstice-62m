# Particle guidance for varied batches

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Ask for 64 bicycles and you get nearly the same bicycle 64 times. Do you get more designs if the sprites of a batch push each other apart while they are drawn? **Short answer: yes, more designs, but worse sprites. It failed the test we set beforehand.** Lowering the guidance to 1 gives about two thirds of that gain at no cost in model runs, with about as many broken sprites (2.9% against 2.8%) and 2.6 points fewer on prompt.

It isn't in `generate.py` or the ComfyUI nodes.

![Five prompts drawn with plain sampling, twice as many draws, lower guidance and particle guidance](experiment-methods.png)

*Random prompts and random sprites, not chosen by eye. In the pushed rows, look for the vase with two necks, the fish seen from the front, and the farmer on wheels.*

## How it works

[Particle guidance](https://arxiv.org/abs/2310.13102) adds a force between the samples of a batch. A kernel says how alike two of them are, and each sample moves the way that makes it less like the others.

- **Where:** we push the model's estimate of the finished sprite, and only in the first 6 of Turbo's 20 steps, where the shape is decided.
- **What counts as alike:** the blurred outline. We also tried the average colours, all pixels, and the model's own 8×8 core features.
- **How hard:** the push is scaled to a fixed size, its root mean square over the batch. Strength 1 is half of the range a channel can take.
- **The canvas edge:** pushed sprites like to grow out of the canvas. The push may therefore not add opacity in the outer 2 pixels. In the tuning round that took broken sprites from 15% to 6% and cost almost no variety.

## Results

Turbo 20-step, Prism 60M, 60 prompts (people, creatures, objects, buildings, vehicles), two batches of 64 sprites each. All settings were chosen on 30 other prompts. Brackets are 95% intervals over prompts.

We fixed one setting and its pass mark before drawing these prompts: outline push, 6 steps, strength 1, guidance 4. It had to pass every line.

| Pass mark | Needed | Measured | |
|---|---|---|---|
| Variety at equal model runs (64 drawn, 32 picked in both) | 10% more, interval above 5% | **+28%** (25 to 31) | pass |
| Variety at half the runs (64 pushed, against 128 drawn and 64 picked) | 10% more, interval above 5% | **+23%** (20 to 25) | pass |
| Variety against guidance 1.5 (64 drawn, 32 picked in both) | more, interval above 0 | **+13%** (11 to 16) | pass |
| Broken sprites, after picking | at most 2 points more | +0.4 points (0 to 1) | pass |
| On prompt, after picking | at most 3 points less, whole interval | **-5.5 points** (-8 to -3) | **fail** |
| Usable sprites, nothing picked | at least 90% | **89.0%** | **fail** |
| By eye, names hidden | not the worst-drawn row more often than chance | **worst in 24 of 30** (chance: 7.5) | **fail** |

Every method, with nothing picked out and with the 32 most varied of 64 kept:

| Method | Variety, all 64 | Broken | On prompt | Usable | Variety, 32 picked | On prompt, picked |
|---|---:|---:|---:|---:|---:|---:|
| Plain, guidance 4 | 2.26 | 2.8% | 99.0% | 96.2% | 2.17 | 98.7% |
| Plain, 128 drawn, 64 picked | 2.30 | 0.5% | 98.7% | 98.2% | - | - |
| Turbo 10-step, 128 drawn, 64 picked | 2.33 | 0.3% | 98.6% | 98.3% | - | - |
| Guidance 2 | 2.45 | 2.8% | 98.0% | 95.2% | 2.36 | 97.3% |
| Guidance 1.5 | 2.53 | 2.8% | 97.3% | 94.6% | 2.45 | 96.4% |
| **Guidance 1** | 2.62 | 2.9% | 96.4% | 93.7% | 2.54 | 94.7% |
| **Outline push** | 2.83 | 6.9% | 95.4% | 89.0% | 2.78 | 93.2% |
| Outline push, guidance 2 | 3.03 | 7.0% | 92.8% | 86.8% | 2.94 | 89.2% |
| Outline and colour push | 2.90 | 7.4% | 93.4% | 87.0% | 2.85 | 90.1% |
| Core feature push | 2.86 | 9.8% | 94.8% | 85.8% | 2.78 | 92.5% |

One prompt's figures can differ a lot from the average: [`results.csv`](results.csv) has them all.

**If you want more variety, lower the guidance.** At guidance 1, Turbo's variety rises by 16% (15 to 18), with about as many broken sprites (2.9% against 2.8%) and 2.6 points fewer on prompt. Turbo has guidance built in, so this costs no extra model runs. Drawing twice as many and picking the most varied adds only 2%: it mostly removes broken sprites.

**Short prompts suffer most.** After picking, prompts such as "fish, side view" lost 10.6 points on prompt. Prompts with the details spelled out lost 0.5, and gained 24% variety. We made this split after seeing the results, so take it as a hint.

### By eye

30 prompts, four rows each in shuffled order with the names hidden, 14 random sprites a row: plain, 128 drawn, guidance 1.5 and the outline push, all after picking. For each prompt the viewer wrote down the most varied row and the worst-drawn row before the names were revealed.

- **Most varied:** the pushed row, 30 of 30.
- **Worst drawn:** the pushed row, 24 of 30. Guidance 1.5 was the other 6.

The faults were mostly whole designs gone wrong, such as a musician without a head, tanks standing upright, a cactus growing beside its pot, and a treehouse without a tree. The automatic checks missed most of these: they called 0.9% of the picked sprites broken.

### Regular

A smaller check on the slower Regular model, with no pass mark: 20 of the 60 prompts, one batch of 64 each, 103 model runs a sprite. The push acts over the same noise levels.

| Method | Variety, all 64 | Broken | On prompt | Usable | Variety, 32 picked | On prompt, picked |
|---|---:|---:|---:|---:|---:|---:|
| Regular, guidance 4 | 2.22 | 1.0% | 100% | 99.0% | 2.14 | 100% |
| Regular, guidance 2 | 2.36 | 0.6% | 99.7% | 99.1% | 2.28 | 99.4% |
| Regular, outline push | 3.07 | 8.0% | 95.8% | 88.6% | 3.04 | 93.1% |

It is the same trade: 42% more variety after picking (34 to 50), and 6.9 points fewer on prompt (-12 to -3). On the sheet, with the names shown, the pushed rows had a hat in place of a wizard, a feather in place of a bird, and a plain cylinder for a tank. Guidance 2 gives 6% more variety (4 to 8) at almost no loss.

## What we tried first

Variety against plain sampling, and broken sprites, with nothing picked out. 15 prompts in each round; compare within a round only. Plain had 4.3% broken in round 1 and 2.7% in round 2.

| Push, first 6 steps | Strength | Round | Variety | Broken |
|---|---:|---:|---:|---:|
| Outline | 0.5 | 1 | +16% | 11% |
| Outline | 1 | 1 | +29% | 21% |
| Outline | 2 | 1 | +38% | 48% |
| Outline, centred first | 1 | 1 | +26% | 23% |
| Core features, by gradient | 0.25 | 1 | +30% | 23% |
| Core features, moved in place | 2 | 1 | +6% | 5% |
| Colour | 0.25 | 1 | +11% | 4% |
| Colour | 1 | 1 | +39% | 7% |
| All pixels | 1 | 1 | +22% | 12% |
| EDDY | 0.25 | 1 | +11% | 10% |
| EDDY | 1 | 1 | +7% | 48% |
| Outline, off the edge | 0.5 | 2 | +13% | 3% |
| **Outline, off the edge** | 1 | 2 | +29% | 6% |
| Outline, off the edge | 1.5 | 2 | +41% | 10% |
| Core features, off the edge | 0.25 | 2 | +33% | 11% |

- **Centring** the outlines first changes little, so the variety isn't just sprites sitting in different places.
- **Strong colour pushes** go off prompt instead of breaking: at strength 1, 90% of the sprites still matched their prompt, against 98.5%.
- **All pixels** left blown-out black and white patches.
- **[EDDY](https://arxiv.org/abs/2605.06553)** is built to leave the distribution of each sample unchanged. Here it broke sprites at higher strength. That isn't a fair trial of the paper: we scaled its drift ourselves, compared outlines instead of its image features, and used 20 large steps.

## How it was measured

- **Variety** is the [Vendi score](https://arxiv.org/abs/2210.02410), the effective number of different sprites, on [DINOv2](https://arxiv.org/abs/2304.07193)-small features. Sprites are centred first, and only usable ones count. 1 means all the same.
- **Broken:** [Solstice Sieve](https://huggingface.co/ThalisAI/solstice-sieve) gives a fault score of 0.95 or more, or the checks of the NPC Crowd node find a cut-off, empty or fragmented sprite.
- **On prompt:** of the 60 prompts, [SigLIP](https://arxiv.org/abs/2303.15343) (so400m) ranks the sprite's own first. It doesn't notice a wrong count or a missing part.
- **Usable:** on prompt and not broken.
- **Picking** is what [NPC Crowd](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md) does: drop broken sprites and near copies, then keep the most different.
- **Intervals:** bootstrap over prompts, 10,000 draws.

## Limits

- One viewer, an AI assistant that had also built the method. The names were hidden, but pushed rows give themselves away by their odd poses.
- Batches of 64, one kernel bandwidth rule, and mostly one length of push. Smaller batches, LoRAs, ONNX and the 16 and 64 px heads weren't tested.
- Cost is counted in model runs. Time wasn't measured, because the card was shared. The outline push needs no extra model runs; the core feature push needs 6 extra passes through the encoder and core, forward and back.
- Tuning used one batch per prompt. So did the check on Regular, and its sheet wasn't rated blind.

## How to run

Run this from the top of the repository, after [installing](../../README.md#install). The model downloads on first use.

```sh
python research/particle-guidance/draw.py "fish, side view" --seed 100000 --out fish.png
```

You get two rows that start from the same noise: plain, and pushed apart. `eddy` is the exception: it needs its own start noise, so its row takes the batch average out of that noise first. It draws 64 sprites and shows 16. On a CPU, use a smaller `--batch`, which also changes the push.

| Option | Meaning |
|---|---|
| `--feature` | `outline` (default), `centred-outline`, `colour`, `pixels`, `core`, `core-inside`, `eddy` |
| `--strength` | size of the push (default 1); `colour` and `core` were used at 0.25 |
| `--steps` | how many of the 20 steps push (default 6) |
| `--margin` | outer pixels where no opacity may be added (default 2; 0 turns it off) |
| `--guidance` | default 4 |

The default model is Turbo 20-step. For Regular, add `--checkpoint pytorch/d62-1224/teacher.safetensors`. To join two pushes, pass a list to `sample` in `particles.py`.

The scoring, the picking and the scripts for the sheets aren't in this folder.

## The code

- [`particles.py`](particles.py): the pushes and the sampler.
- [`draw.py`](draw.py): the command and the sheet.
- [`prompts.txt`](prompts.txt): all prompts and seeds.
- [`results.csv`](results.csv): every prompt and method of the results.

Test: `python -m pytest research/particle-guidance/test_particle_guidance.py`

## Sources

- **Used:** the Vendi score, from Friedman and Dieng, [The Vendi Score](https://arxiv.org/abs/2210.02410); [DINOv2](https://arxiv.org/abs/2304.07193), from Oquab and others; SigLIP, from Zhai and others, [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343).
- **Adapted:**
  - The push and its kernel with the median bandwidth: Corso, Xu, De Bortoli, Barzilay and Jaakkola, [Particle Guidance](https://arxiv.org/abs/2310.13102). They guide in pixel or DINO features, with a strength that follows the noise level, over the whole draw.
  - The drift in closed form, and its start noise: Vinograd, Achituve and Fetaya, [Diverse Sampling in Diffusion Models with Divergence-Free Particle Guidance](https://arxiv.org/abs/2605.06553) (EDDY), equations 17 and 33.
- **Ours:** pushing on the finished-sprite estimate at a fixed size, the outline, colour and core features, and keeping the push off the canvas edge.

The code is written from the papers' equations. We didn't use the authors' code.
