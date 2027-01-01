# Functional atlas: do LoRAs that look alike on paper act alike?

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can you tell what a LoRA will do from its trigger words or its weights, without drawing with it? **Short answer: barely.** Neither says much about whether two LoRAs do the same thing when they are triggered. Character LoRAs are the exception. Similar weights do tell you that two LoRAs have similar *side effects*.

There is no node or option for this. It is a measurement, useful for comparing two versions of a LoRA and for choosing which to stack.

![Eight sprites without a LoRA, and with Film, Silhouette, City and Woodblock Print](experiment-pairs.png)

*Same seed everywhere. Film and Silhouette have some of the most similar weights in the collection, and look nothing alike. City and Woodblock Print have almost unrelated weights, and both fill the background.*

## Background

Others compare LoRAs by what they do. [CARLoS](https://arxiv.org/abs/2512.08826) and [LoRA Scope](https://arxiv.org/abs/2612.14821) draw pictures with and without each LoRA, and describe the difference with an image model (CLIP). [A LoRA is Worth a Thousand Pictures](https://arxiv.org/abs/2412.12048) finds that weights alone are a good description of an art style. So a map of LoRAs by behaviour isn't new.

We asked a narrower question: do the trigger words or the weights predict the behaviour, and does anything remain once you know the LoRA's category? We compare the model's predictions on the same noisy sprites, without an image model in between.

## Method

The base model draws 44 subjects with 2 seeds, and we keep the noisy sprites at 6 noise levels: 528 of them. On each one there are three predictions of the finished sprite:

- the base model with the plain prompt: "red apple"
- the base model with the trigger: "solid gold, red apple"
- the LoRA with the trigger

The step from the second to the third is what the LoRA adds. Part of it points the same way as the step from the first to the second, and a stronger prompt would give you that. We take it out.

**Behaviour:** two LoRAs act alike when what is left points the same way, measured as a cosine and averaged over the noisy sprites. 1 is the same, 0 unrelated, -1 opposite.

**Trigger words:** the cosine between the directions in which the two triggers move the text embedding.

**Weights:** the cosine between the two full weight changes.

59 released LoRAs with a trigger: 19 styles, 15 characters, 10 holiday, 7 posters, 6 scenes and 2 tools. All on Regular at strength 1, with the T5Gemma text encoder. They are listed in [`loras.json`](loras.json), each pinned to a commit.

## Results

### Is behaviour a stable thing to measure?

| Comparison | Behaviour |
|---|---:|
| One half of the subjects against the other, over all pairs of LoRAs | r = 0.985 |
| A LoRA and an earlier version of itself (54 LoRAs) | 0.78 on average, median 0.84 (0.39 to 0.98) |
| Two LoRAs of the same category | 0.19 |
| Two LoRAs of different categories | 0.12 |

Yes. No other LoRA came closer to an earlier version than the LoRA itself. By weights, at least one other LoRA did for 4 of the 54. The versions differ in training data and settings as well as in the training run, so this is a low estimate of how repeatable a LoRA is.

### Does anything predict it?

Rank correlation between each kind of likeness and behaviour, over all pairs of LoRAs. In brackets: p.

| Predictor | All 59 | Within category | 44 without characters | Within category | 15 characters |
|---|---:|---:|---:|---:|---:|
| Trigger words | 0.31 (0.0001) | 0.03 (0.65) | 0.27 (0.0001) | 0.12 (0.16) | 0.57 (0.0002) |
| Weights | 0.18 (0.0025) | 0.18 (0.015) | 0.11 (0.16) | 0.19 (0.013) | 0.80 (0.0001) |
| What the words do to the base model | 0.31 (0.0001) | 0.09 (0.26) | 0.36 (0.0001) | 0.21 (0.011) | 0.57 (0.0001) |

"Within category" takes out the average of every pair of categories, and asks whether the rest still agrees.

- **Trigger words** mostly tell you the category. Inside a category we find no clear link.
- **Weights** keep a small link inside categories.
- **Characters** are the exception: similar weights do go with similar behaviour. That is 15 LoRAs.
- **The category alone** explains 26% of the variance in behaviour (in ranks). Trigger words alone explain 10%, weights 3% (the squares of 0.31 and 0.18 in the table). The comparison favours the category a little, because it has 21 averages to fit.

**Side effects.** A LoRA also changes sprites a little when its trigger isn't in the prompt. There, weights predict well: the correlation is 0.82. We didn't compute a p for that one.

### Pairs that surprise

| Pair | Behaviour | Weights | Words |
|---|---:|---:|---:|
| Woodblock Print / City | 0.48 | 0.03 | 0.25 |
| Watercolour / Spectral | 0.46 | 0.21 | 0.39 |
| 8-bit Era / Silhouette | 0.40 | 0.07 | 0.09 |
| Film / Silhouette | 0.11 | 0.50 | 0.20 |
| Outline / White Outline | 0.08 | 0.19 | 0.61 |
| Film / Stained Glass | -0.30 | 0.42 | 0.39 |
| Silhouette / Watercolour | -0.43 | 0.31 | 0.15 |

We picked these by hand from the whole list. The first three act more alike than their weights suggest. The rest look close in weights or words and don't act alike. Of all 1,711 pairs, only two have more similar weights than Film and Silhouette.

Most shared behaviour is plain: both fill the background, both make the sprite paler, or both make it darker. The measure works on pixels, so a large flat change counts for more than a small distinctive one.

### Stacking two LoRAs

We merged 70 random pairs at strength 1 with both triggers in the prompt, and fitted the change as a share of the one plus a share of the other, on 264 noisy sprites (one seed). On average 0.52 of the weaker one is left (0.47 to 0.56, a 95% bootstrap interval over the pairs). What predicts how much?

| Likeness of the pair | Correlation with how much is left |
|---|---:|
| The whole change, the prompt's part included | -0.46 (p = 0.0002) |
| Behaviour | -0.28 (p = 0.02) |
| Trigger words | -0.14 (p = 0.24) |
| Weights | 0.06 (p = 0.66) |

In these 70 pairs, less was left of the weaker LoRA when the two did similar things. How similar their weights are showed no clear link with it, but 70 pairs can't rule out a small or medium one.

**LoRAs that fill the background can crowd each other out.** We picked three pairs, outside the 70, because both LoRAs do that. In all three, little is left of one of them. Three hand-picked pairs don't make a rule, though:

| Pair | Left of the first | Left of the second |
|---|---:|---:|
| City + Woodblock Print | 0.19 | 0.89 |
| City + Night Sky | 0.15 | 0.95 |
| Coral Reef + Desert Landscape | 0.88 | 0.17 |

Pairs with different jobs can stack well: of Watercolour + City, one of the 70, 0.89 and 0.99 are left. We measured single predictions here, and didn't draw the stacked sprites. Part of the link is built in: where two changes overlap, the fit can't tell them apart.

## How it was judged

All numbers come from scripts. The p-values of the likeness tables are from shuffling the LoRAs 9,999 times (a [Mantel test](https://en.wikipedia.org/wiki/Mantel_test)), within categories where the table says so. Those of the stacking table are from shuffling the 70 pairs instead. That ignores that some LoRAs are in several pairs, so they may be too small. The interval for the 0.52 isn't printed by `stack.py`: it is the middle 95% of the averages of 10,000 random redraws of the 70 pairs (NumPy's default generator, seed 0). We ran many tests and didn't correct for that, so treat a p of 0.01 to 0.05 as a hint. What the pairs have in common was judged by eye, by an AI assistant (Claude Opus 5.6) that could see the names.

## Limits

- One base model, one strength, 44 subjects and 2 seeds. Not tested: the Turbo models, and sliders, which have no trigger.
- Character triggers were also put in front of objects and animals, which isn't how they are used.
- The categories are ours.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model, the text encoder and the LoRAs download on first use. T5Gemma needs a Hugging Face account that has accepted its licence; `--text-encoder prism-60m` doesn't, and gives other numbers.

```sh
D=research/functional-atlas

# 1. measure every LoRA (GPU, over an hour on ours, which was shared)
python $D/capture.py --out runs/atlas

# 2. print the tables (CPU)
python $D/report.py runs/atlas

# 3. stack 70 random pairs (GPU)
python $D/stack.py runs/atlas
#    or pairs of your own (this replaces the file of the 70)
python $D/stack.py runs/atlas --pairs city/woodblock-print city/night-sky

# 4. draw sprites with some of them
python $D/draw.py --loras film silhouette city woodblock-print --out pairs.png
```

For a quick look:

```sh
python $D/capture.py --out runs/small --loras gold ice film silhouette city --subjects 8 --seeds 1 --text-encoder prism-60m
python $D/report.py runs/small
```

## The code

- [`atlas.py`](atlas.py): the three kinds of likeness and the permutation test.
- [`capture.py`](capture.py), [`report.py`](report.py), [`stack.py`](stack.py), [`draw.py`](draw.py): the four steps above.
- [`loras.json`](loras.json): the LoRAs, their triggers and their commits. `earlier` is the earlier version of the same LoRA.
- [`subjects.txt`](subjects.txt): the 44 subjects.
- [`results`](results): the measurements behind this page, with the three hand-picked pairs in their own file. `python research/functional-atlas/report.py research/functional-atlas/results` prints its tables.

Test: `python -m pytest research/functional-atlas/test_functional_atlas.py`

## Sources

- **Used:** Hu and others, [LoRA](https://arxiv.org/abs/2106.09685). The permutation test for two matrices of likeness, known as the [Mantel test](https://en.wikipedia.org/wiki/Mantel_test).
- **Related.** Published by others, though our code didn't start from them:
  - LoRAs described by what they change: Sarfaty and others, [CARLoS](https://arxiv.org/abs/2512.08826), and Guo and others, [LoRA Scope](https://arxiv.org/abs/2612.14821).
  - LoRAs described by their weights: Liu, Takikawa and Jacobson, [A LoRA is Worth a Thousand Pictures](https://arxiv.org/abs/2412.12048).
  - Comparing what LoRAs predict to combine them better: Foteinopoulou, Budvytis and Liwicki, [LoRAtorio](https://arxiv.org/abs/2508.11624).
  - Weights that don't overlap while the behaviour does, in merging models: Gargiulo and others, [Task Singular Vectors go Functional](https://arxiv.org/abs/2611.35082).
- **Ours:** comparing LoRAs by predictions on the same noisy sprites with the prompt's part taken out. We haven't found it elsewhere, but didn't search exhaustively.
