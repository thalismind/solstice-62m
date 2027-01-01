# Autoguidance: steering away from a weaker copy of the model

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Do sprites get better if the model is steered away from a worse version of itself? **Short answer: with the weak version we tried, they get more regular, not better.** A few odd sprites are repaired, the seeds look more alike, and each sprite takes over half as many model runs again. We leave it off.

**You can try it** in the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#guides), as Pixel Art Autoguidance. `generate.py` doesn't have it.

![Grey teapots and walking knights, eight seeds each, with ordinary guidance and with autoguidance at 1 and 2](experiment-autoguidance.png)

*The same eight seeds in every row. The third knight and the third teapot lose their odd parts. The plate behind the seventh teapot goes too, and the plain pots look more and more alike.*

## Background

Ordinary guidance ([Ho and Salimans](https://arxiv.org/abs/2207.12598)) runs the model with the prompt and without it, and pushes away from the second. It follows the prompt better, but makes the results more alike.

**Autoguidance** ([Karras and others, 2024](https://arxiv.org/abs/2406.02507)) pushes away from a weaker version of the same model instead, with the same prompt. Where the weak model errs more than the strong one, the difference points away from the error. In the paper this gives better pictures without losing variety.

The paper says what the weak model has to be: smaller, trained for less time, or both, so that it makes the *same kind* of mistakes. Weak models made by damaging the finished one did not work there.

## Our weak model

Solstice runs its middle blocks three times in a row. Our stand-in runs them once. It needs no second file and is cheaper than a full run, but it is the kind of weak model the paper warns about: a damaged copy, not a less trained one.

**A less trained checkpoint** would be closer to the paper. This test doesn't have one. `--weak` takes one if you train your own.

The push is added to ordinary guidance:

*v = v(empty) + 4 × (v(prompt) − v(empty)) + scale × (v(prompt) − v(weak))*

The Regular model uses ordinary guidance only at noise level 0.75 and below. Autoguidance runs at every level, unless a row says otherwise.

## Results

Regular, 30 steps, guidance 4, Prism 60M text encoder. 8 prompts and 8 seeds: 64 sprites for each row.

| Setting | Model runs | Canvas changed | Variety between seeds | Change in variety |
|---|---:|---:|---:|---|
| Ordinary guidance | 103 | - | 0.166 | - |
| + autoguidance 0.5 | 162 | 6.6% | 0.149 | -0.017 (-0.036 to -0.003) |
| + autoguidance 1 | 162 | 9.7% | 0.135 | **-0.031** (-0.054 to -0.013) |
| + autoguidance 2 | 162 | 13.7% | 0.124 | **-0.042** (-0.060 to -0.026) |
| Autoguidance 2 alone | 118 | 15.4% | 0.125 | -0.040 (-0.058 to -0.024) |
| + 1, only at noise 0.4 to 1 | 140 | 9.6% | 0.135 | -0.031 (-0.054 to -0.013) |
| + 1, only at noise 0 to 0.75 | 147 | 1.9% | 0.164 | -0.002 (-0.004 to 0.000) |

- **Variety** is how little the outlines of two seeds overlap: 1 minus the shared area over the joint area, averaged over every pair of seeds. 0 means identical outlines. (The script would count two empty sprites as fully different. There are none here.)
- **Canvas changed** is the share of pixels that became opaque or clear, or moved by more than 48 in colour (RGB distance, 0 to 255 per channel), against the same seed with ordinary guidance.
- In brackets: 95% bootstrap intervals over the 8 prompts. The number of colours and their strength didn't clearly change in any row: every interval includes 0.
- A weak run is shorter than a full one, so the extra time is less than the extra runs suggest.

**It acts at high noise.** Limited to noise level 0.75 and below it does almost nothing. Limited to 0.4 and above it does nearly everything. So most of the effect comes from above 0.75, where the sprite's layout is decided and the Regular model has no guidance of its own. Between 0.4 and 0.75, ordinary guidance is on as well.

### Hands

"Open hand, front view, five fingers spread apart", 32 seeds:

| | Five fingers | Ends without a proper wrist |
|---|---:|---:|
| Ordinary guidance | 32 of 32 | 4 |
| + autoguidance 0.5 | 32 | 1 |
| + autoguidance 1 | 32 | 0 |
| + autoguidance 2 | 32 | 0 |

The model already draws hands well, so there was nothing to gain in fingers. Going from 4 to 0 is a hint, not a result: with 32 seeds it could be chance (exact sign test, p = 0.13).

**How it was judged.** The first table comes from a script. The hands were counted by one viewer, an AI assistant, with the settings hidden and the order shuffled; it had seen the sheet with the names before, so this isn't fully blind. What the other sprites look like was judged by eye with the names visible, so we give no rates for it.

## What we saw

- **Repairs.** A knight turned half away faces right like the others. A crab gets its second claw. A hat and a plate disappear from two teapots.
- **Sameness.** Most of those "errors" were also the variety. At 2, seven of the eight teapots have nearly the same shape.
- **Scale 2 goes too far.** A side-view domino turns half red, and another gets a brown end.
- **Dominoes** already have their dividing line in all 16 sprites without it.

## Limits

- 8 prompts, chosen because they have parts that can go wrong, and one weak model.
- We saw no gain in quality, but measured only variety and change. A test on many prompts with a quality score might find one.
- Not tested: LoRAs. The Turbo and Guidance models can't use this, as their guidance is built in.

## How to run

Run this from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU takes minutes; a CPU takes much longer.

```sh
python research/autoguidance/compare_autoguidance.py --out autoguidance.png
```

You get the sheet and a `.json` with the numbers. Your own prompts and seeds work too:

```sh
python research/autoguidance/compare_autoguidance.py "open hand, front view, five fingers spread apart" \
  --seeds 300-331 --methods cfg ag-0.5 ag-1 ag-2 --out hands.png
```

## The code

- [`autoguidance.py`](autoguidance.py): the weak model and the guidance. `generate.py`'s sampler is unchanged.
- [`compare_autoguidance.py`](compare_autoguidance.py): the settings, the measurements and the sheet.
- [`results`](results): every sprite on this page and the numbers the script measured: the sheet of the [8 prompts](results/probes.png) and of the [32 hands](results/hands.png), each with a `.json`. The hand counts and their p-value were made from the hands sheet and are only on this page.
- [`prompts.txt`](prompts.txt): the 8 prompts. The seeds are 0 to 7.

Test: `python -m pytest research/autoguidance/test_autoguidance.py`

## Sources

- **Used:** Karras, Aittala, Kynkäänniemi, Lehtinen, Aila and Laine, [Guiding a Diffusion Model with a Bad Version of Itself](https://arxiv.org/abs/2406.02507): the method. We read the section on which weak models work. The code is ours, written from the paper.
- **Used:** Ho and Salimans, [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598): the ordinary guidance. Kynkäänniemi and others, [Applying Guidance in a Limited Interval](https://arxiv.org/abs/2404.07724): using it only below a noise level.
- **Ours:** running the looped blocks once as the weak model.
