# Self-conditioning injection: a sprite as a hint, without image to image

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

The Regular model looks at its own last guess while it draws. What if that guess is replaced by a sprite of yours? **Short answer: the model follows its shape.** With a fitting prompt you get close variations of the sprite. With an unrelated prompt it keeps the sprite's shape but takes the prompt's colours, and at full strength some sprites come out dark and damaged. Image to image came a little closer to the sprite on average, and its sprites looked cleaner.

**You can use it** in `generate.py`, as `--reference-image`. That replaces the whole guess down to a noise level you choose. It works best for [line art](../../docs/usage.md), together with image to image. Mixing in only a part, as here, isn't an option there.

![Four sources, drawn again with their own prompt and as "blue slime", with five settings and four seeds each](experiment-injection.png)

*Left: the source. Top: its own prompt. Bottom: "blue slime". At 100%, for 15 or all 30 steps, the dragon and the duck keep their shape and turn blue or partly green. Image to image, on the right, keeps more of the source's colours as well.*

## Background

**Self-conditioning** ([Chen, Zhang and Hinton, 2022](https://arxiv.org/abs/2208.04202)) gives the model its previous estimate of the finished picture as an extra input. In training it learns to build on that estimate.

**Image to image** ([SDEdit, Meng and others, 2021](https://arxiv.org/abs/2108.01073)) is the usual way to start from a picture: add noise to it, then draw from there.

## Method

For the first *k* steps of 30, the model sees a mix instead of its own estimate:

*seen = (1 − a) × its own estimate + a × your sprite*

The very first step has no estimate yet, so it sees *a* times your sprite. The noise and the prompt are as usual, and nothing is trained. Three settings: 60% for 8 steps, 100% for 15 steps, and 100% for all 30.

## Results

Regular, 30 steps, guidance 4, Prism 60M text encoder. 8 sources with 4 seeds each: 32 sprites for each number. The model drew the sources itself, from noise that isn't used again. The number is how much the new outline overlaps the source's: the shared area over the joint area, 1 for the same outline.

| Setting | The source's own prompt | "blue slime" |
|---|---|---|
| No source | 0.80 (0.74 to 0.85) | 0.66 (0.62 to 0.70) |
| 60%, 8 steps | 0.90 (0.88 to 0.92) | 0.67 (0.61 to 0.71) |
| 100%, 15 steps | 0.96 (0.94 to 0.98) | 0.88 (0.86 to 0.91) |
| 100%, all 30 steps | 0.96 (0.95 to 0.98) | 0.90 (0.87 to 0.92) |
| Image to image, strength 0.7 | 0.98 (0.96 to 0.99) | 0.91 (0.88 to 0.94) |

In brackets: 95% bootstrap intervals over the 8 sources, for each row alone. We didn't test the differences between rows. The last three rows are close, so their order could change with other sources.

We also measured how much of the outline is dark, as a sign of broken outlines. With the sources' own prompts it is about 99% or more in every row. With "blue slime" it goes from 100% without a source to 97% (95 to 98) at 100% for all steps.

## What we saw

- **With a fitting prompt** the sprite acts as a hint for shape and pose. Without it, three of the four ducks face the other way and one knight punches; with 60% for 8 steps, all of them stand and face like the source. Details still vary.
- **60% for 8 steps is weak** when the prompt doesn't fit. The slimes stay slimes, with a few odd additions: some get wheels.
- **100% with another prompt** is shape from the sprite and colour from the prompt: a blue dragon, a blue or partly green duck. It is not reliable. At 30 steps some knights, chests and houses turn almost black, and stray pixels appear around a few sprites.
- **All 30 steps** gives about the same overlap as 15 and, by eye, darker sprites, with the fitting prompt too.
- **Image to image** is what we would try first. It had the highest average overlap with both prompts, though only 0.01 to 0.02 above all 30 steps, and clean outlines.

## How it was judged

The overlaps and the dark outlines come from a script. The rest was judged by eye by an AI assistant (Claude Opus 5.6) that could see the names of the settings, so we give no rates for it.

## Limits

- 8 sources and one unrelated prompt.
- The sources are drawn by the same model, so they are easy for it.
- Only the Regular model and only at guidance 4. The Turbo models take a reference too, but we didn't compare them here.

## How to run

Run this from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU takes minutes; a CPU takes much longer.

```sh
python research/self-conditioning-injection/compare_injection.py --out injection.png
```

You get the sheet and a `.json` with the numbers. With your own 32×32 sprite on a transparent background:

```sh
python research/self-conditioning-injection/compare_injection.py "green slime" --source sprite.png --out slime.png
```

With `generate.py`, at 100% for about the first half of the steps:

```sh
python generate.py pytorch/d62-1224/teacher.safetensors --prompt "green slime" \
  --reference-image sprite.png --reference-until 0.5 --output slime.png
```

## The code

- [`injection.py`](injection.py): the mix, and the two measurements. `generate.py`'s sampler is unchanged.
- [`compare_injection.py`](compare_injection.py): the settings and the sheet.
- [`results`](results): [the full sheet](results/injection.png) with all 8 sources, and the numbers in a `.json`.
- [`prompts.txt`](prompts.txt): the prompts of the 8 sources. The seeds are 0 to 3, and 1000 to 1007 for the sources.

Test: `python -m pytest research/self-conditioning-injection/test_self_conditioning_injection.py`

## Sources

- **Used:** Chen, Zhang and Hinton, [Analog Bits: Generating Discrete Data using Diffusion Models with Self-Conditioning](https://arxiv.org/abs/2208.04202): the extra input that we write into.
- **Used:** Meng and others, [SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations](https://arxiv.org/abs/2108.01073): image to image, for comparison.
- **Ours:** putting a finished sprite into that input. We haven't found it elsewhere, but didn't search exhaustively.
