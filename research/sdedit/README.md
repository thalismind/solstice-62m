# SDEdit for editing finished sprites

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

SDEdit is the simplest way to edit a picture with a diffusion model: add some noise, then draw it again with a new prompt. Is it good enough for finished sprites, or is it better to hold part of the sprite, or to use FlowEdit? **Short answer: use the other two when the sprite has to stay the same.** For a new colour or material, holding part of the sprite worked more often. For changing a few words, FlowEdit changed far less of the rest. SDEdit is the cheapest, and started at 0.8 it makes the change as often as FlowEdit does, but it redraws the sprite.

**SDEdit is already in Solstice:** as `--init-image` in [`generate.py`](../../docs/usage.md#picture-and-doodle-to-sprite), and as the `sdedit` mode of [Pixel Art Edit](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/example_workflows/README.md#edit) in the ComfyUI nodes. This page tests it on finished sprites only. For turning doodles and pictures into sprites, see the [techniques page](../../docs/techniques.md).

![Five edits of a sprite: the source, SDEdit from four start levels, FlowEdit and RF-Inversion](experiment-sdedit.png)

*Turbo 20-step, the first source sprite and first seed of each edit. At 0.6 the sword and the red potion are still there. By 0.8 the changes are in, and the knight's stance and the dragon's tail have moved. The dragon already has a small gold band on its head in the source.*

## Background

**[SDEdit](https://arxiv.org/abs/2108.01073)** (Meng and others, 2021) starts from a guide picture instead of pure noise. The noise hides small details first and large shapes last, so the start level decides what survives. The paper calls it `t0`: start higher and the result looks more real, start lower and it stays closer to the guide. It recommends 0.3 to 0.6, mostly for turning paint strokes into photos.

The two other ways to edit a sprite have their own pages:

- **Holding part of the sprite**, from [Factorized Diffusion](../factorized-diffusion). The outline and the light and dark (for a new colour), or the outline and its dark edge (for a new material), come from the source for most of the draw.
- **[FlowEdit](../flowedit)**, which adds no noise to the result. It moves the sprite by the difference between what the old and the new prompt ask for.

## Method

1. Mix the sprite with random noise: `(1 - level) * sprite + level * noise`.
2. Draw from there down to 0 with the new prompt. That takes `level` of the usual steps, so 0.7 on Turbo 20-step is 14 model runs.

| | The paper | Here |
|---|---|---|
| What says what to draw | the guide picture | the new prompt, for the whole sprite |
| Sampler | random: fresh noise at every step | the model's own, without fresh noise: Euler on Turbo, Heun on Regular |
| Repeats | can run several times | once |
| Start level | 0.3 to 0.6 | 0.6 to 0.95 |

The noise was never the source's own, as with a sprite you bring yourself.

## Results

Turbo 20-step with the Prism 60M text encoder. In brackets: 95% intervals.

### A new colour or material

The same 28 subjects, 8 colours, 8 materials and automatic check as on the [Factorized Diffusion page](../factorized-diffusion#success-criteria): the right colour or material, and the same outline. Recolours must keep the source's light and dark too. 896 sprites for each number.

| Method | Model runs | Recolour | Retexture |
|---|---:|---:|---:|
| **Hold part of the sprite** | 20 | **98.9%** (98.0 to 99.6) | **78.0%** (73.3 to 82.6) |
| FlowEdit from 0.8 | 64 | 95.4% (93.5 to 97.2) | 66.1% (60.7 to 71.3) |
| **SDEdit from 0.6** | 12 | 58.3% (53.7 to 62.9) | 61.7% (56.6 to 66.7) |
| SDEdit from 0.7 | 14 | 35.8% | 62.3% |
| SDEdit from 0.8 | 16 | 11.3% | 41.1% |
| SDEdit from 0.9 | 18 | 2.1% | 14.3% |
| New prompt alone | 20 | 0.1% | 3.3% |

We chose 0.6 on other subjects, before drawing these. Against holding, it is 41 points behind on recolour (31 to 51) and 16 behind on retexture (13 to 20). On retexture it comes within 4 points of FlowEdit (1 to 8), for a fifth of the model runs.

**There is no good level in between.** The colour arrives only once the outline and shading start to go:

| SDEdit from | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---:|---:|---:|---:|
| Right colour | 76% | 92% | 98% | 100% |
| Outline kept | 99% | 88% | 54% | 20% |
| Light and dark kept | 79% | 43% | 13% | 3% |

![32 recolours picked at random: the source, SDEdit from three levels, holding part of the source, and FlowEdit](experiment-recolour.png)

*Recolours. At 0.6 the orange and red cactuses are still green and the yellow wolf keeps a grey back. At 0.8 the colours are right, and the orange turtle's head has changed.*

![32 retextures picked at random, without people: the source, SDEdit from three levels, holding part of the source, and FlowEdit](experiment-retexture.png)

*Retextures. The apple never turns to chocolate with SDEdit, and the snow barrel stays wood or turns grey.*

**The check favours holding,** because it asks for the two things that holding keeps. If a redrawn sprite is fine for you, SDEdit does much better: with an outline overlap of 0.8 and no check on light and dark, 0.7 gives 91% on recolour and 0.8 gives 71% on retexture. Holding still leads, with 99% and 78%.

### Changing a few words

The five edits of the [FlowEdit page](../flowedit), now on four source sprites each with four seeds: 80 sprites for each number.

| Method | Model runs | Change is there | Pixels changed |
|---|---:|---:|---:|
| SDEdit from 0.6 | 12 | not counted | 11% |
| **SDEdit from 0.7** | 14 | 57 of 80, 71% (58 to 84) | 17% (15 to 19) |
| SDEdit from 0.8 | 16 | 75 of 80, 94% (86 to 100) | 25% (22 to 28) |
| **FlowEdit from 0.8** | 64 | 70 of 80, 88% (74 to 99) | **8%** (4 to 12) |
| RF-Inversion | 40 | 78 of 80, 98% (94 to 100) | 30% (26 to 35) |

By edit, out of 16:

| Edit | SDEdit 0.7 | SDEdit 0.8 | FlowEdit | RF-Inversion |
|---|---:|---:|---:|---:|
| Add a red cape | 7 | 14 | 15 | 15 |
| Sword to axe | 5 | 14 | 7 | 15 |
| Add a gold crown | 16 | 16 | 16 | 16 |
| Brown hair to blonde | 16 | 16 | 16 | 16 |
| Red potion to blue | 13 | 15 | 16 | 16 |

- **From 0.7,** the level we had chosen on other edits, SDEdit made the change less often than FlowEdit (16 points, 6 to 28) and still changed twice as many pixels.
- **From 0.8,** we can't tell the two apart on making the change (6 points more, 5 fewer to 18 more). SDEdit changed three times as many pixels.
- **The axe is where FlowEdit is weak.** It often kept the sword, or gave a faint axe. SDEdit from 0.8 drew one in 14 of 16.

Every sprite is in [the full sheet](test-sheet-words-turbo-20.png).

### Regular

Regular (30 steps) gives the same answer. For colours and materials, one seed of each of the 224 pairs, without FlowEdit:

| Method | Model runs | Recolour | Retexture |
|---|---:|---:|---:|
| **Hold part of the sprite** | 103 | **99.6%** (98.7 to 100) | **81.7%** (76.3 to 86.6) |
| SDEdit from 0.6 | 70 | 70.1% (63.8 to 75.9) | 65.6% (59.4 to 71.9) |
| SDEdit from 0.7 | 82 | 55.8% | 70.1% (63.8 to 75.9) |
| SDEdit from 0.8 | 91 | 25.4% | 51.3% |
| SDEdit from 0.9 | 97 | 2.7% | 17.0% |
| New prompt alone | 103 | 0.9% | 6.7% |

The levels chosen beforehand were 0.6 for recolour and 0.7 for retexture. They are 29 points (21 to 38) and 12 points (6 to 18) behind holding.

For changing words, every edit again on four sources with four seeds ([all sprites](test-sheet-words-regular.png)). The level chosen beforehand was 0.95, which is almost a new draw:

| Method | Model runs | Change is there | Pixels changed |
|---|---:|---:|---:|
| SDEdit from 0.8 | 91 | 73 of 80 | 24% |
| SDEdit from 0.95 | 99 | 79 of 80 | 35% |
| **FlowEdit from 0.8** | 184 | 78 of 80 | **10%** |
| RF-Inversion | 162 | 78 of 80 | 27% |

## What worked

- **Small changes on top of the drawing.** Blonde hair and the crown came out on all 16 sprites, even from 0.7.
- **Cost.** SDEdit from 0.8 takes 16 model runs, against 64 for FlowEdit and 40 for RF-Inversion. It doesn't need the old prompt.
- **Large changes of shape,** such as the axe, if the rest may move.

## What failed

- **The old colour stays.** From 0.6, dark and strongly coloured sprites often kept their colour or changed only in part. The red backpack above kept its green flap.
- **The pose moves.** From 0.8, dragons turned around, the knight's arms and helmet changed, and one of the four seeds gave the woman darker skin on every source. RF-Inversion did the same. FlowEdit shifted her skin only slightly.
- **The seed matters.** One seed left the potion red from 0.7 on three of the four sources, and gave the fourth a brown rim. On Regular, the same seed left red in all four bottles even from 0.8.
- **Words you leave out.** SDEdit only knows the new prompt. With "knight holding an axe" and no mention of blue, a blue knight came out grey from 0.7, while FlowEdit kept him blue. Describe everything that should stay.
- **Odd extras at high levels:** a dark ring around a potion, leaves on another, a shield the knight didn't have.

## Which to use

| You want | Use | Start with |
|---|---|---|
| A new colour or material, same sprite | [hold part of it](../factorized-diffusion) | the defaults there |
| One thing changed, the rest left alone | [FlowEdit](../flowedit) | 0.8 |
| A change FlowEdit leaves out, or a cheap redraw that keeps the idea | SDEdit | 0.8; lower keeps more, higher changes more |

The [RF-Edit page](../rf-edit) suggests starting with SDEdit at 0.7. That was 13 edits on Regular, without FlowEdit in the comparison, and it counted whether the pose and overall shape stayed, not how many pixels changed.

Elsewhere we say that Turbo keeps more of a picture than Regular at the same level. On these finished sprites it didn't: both changed 11% of the pixels from 0.6, 16 to 17% from 0.7, and 24 to 25% from 0.8.

## How it was judged

- **Colours and materials:** the automatic check of the Factorized Diffusion page, unchanged. Nobody rated these by eye. Intervals in the first table are over the 224 pairs of subject and request, with the four seeds of a pair averaged first. Regular has one seed for each pair. The differences from holding are over the 28 subjects, which vary more.
- **Changing words:** by eye, by one viewer, an AI assistant (Claude Opus 5.6). The methods were shuffled and unnamed, and the answers were saved before the key was opened. The question was the FlowEdit page's: is the new thing there, however small? A red shoulder without a cape was a no, and so was a blade on a shaft without an axe's head. Yes doesn't mean that it looks good. The 80 sprites of a method come from only 20 pairs of edit and source, so the 95% intervals, also those for pixels changed and for the differences from FlowEdit, are bootstraps over those pairs: the four seeds of a pair are averaged first, then the 20 pairs are resampled with replacement 10,000 times, and the 2.5th and 97.5th percentiles of the mean are taken.
- **Pixels changed:** by a script. A pixel changed if it became opaque or clear, or its colour moved by more than 48 (RGB distance, 0 to 255 per channel). The change you asked for counts too.
- **Before the test** we wrote down the levels, chosen on other subjects and edits, and what would count as better or worse. On Turbo, which decided, SDEdit from 0.6 was worse than holding on both jobs, and from 0.7 worse than FlowEdit. The other levels are there to show the curve.

## Limits

- Solstice drew every source sprite. Art from elsewhere wasn't tested.
- Five word edits, and one viewer. They can't show a small difference between methods.
- One source knight already wore a small cape. We swapped him for the next seed in the cape edit, before opening any results.
- Not tested: LoRAs, Turbo with other step counts, the 16 and 64 px heads, the paper's random sampler and its repeats, and speed.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU takes seconds; a CPU takes minutes.

```sh
python research/sdedit/compare.py --old "owl, front view" --new "red owl, front view" --hold recolour --out owl.png
python research/sdedit/compare.py --source sprite.png --old "knight holding a sword" --new "knight holding an axe" --out axe.png
```

You get a sheet with a row for each method and a column for each seed. It also prints the model runs, how well the outline and shading were kept, and how many pixels changed. `--levels` sets SDEdit's start levels, and `--hold` takes `recolour` or `retexture`. A sprite of your own must be a 32×32 PNG with a transparent background. For Regular, add `--checkpoint pytorch/d62-1224/teacher.safetensors`.

SDEdit alone, without this folder:

```sh
python generate.py --init-image sprite.png --strength 0.8 --prompt "knight holding an axe" --output axe.png
```

## The code

- [`sdedit.py`](sdedit.py): SDEdit, about 20 lines. The test checks that it draws the same as `--init-image`.
- [`compare.py`](compare.py): the comparison sheet. It uses the guides and FlowEdit from the two other folders.
- [`recolour.csv`](recolour.csv) and [`retexture.csv`](retexture.csv): for each request and method, how many seeds passed each part of the check.
- [`recolour-seeds.csv`](recolour-seeds.csv) and [`retexture-seeds.csv`](retexture-seeds.csv): the same for each seed, 1 for a pass. A sprite counts as a success when all three parts are 1.
- [`words.csv`](words.csv): the answer and the pixels changed for every sprite.

The automatic check for the right colour or material isn't in this code, and the sprites behind the percentages aren't here, apart from the two pictures of 32 above. So the code can draw and compare sprites, and the CSV files give the percentages, but you can't judge our sprites again from this folder.

Test: `python -m pytest research/sdedit/test_sdedit.py`

## Sources

- **Used:** Meng, He, Song, Song, Wu, Zhu and Ermon, [SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations](https://arxiv.org/abs/2108.01073). The code is our own, from the paper's algorithms.
- **Compared with:** Geng, Park and Owens, [Factorized Diffusion](https://arxiv.org/abs/2404.11615); Kulikov and others, [FlowEdit](https://arxiv.org/abs/2412.08629); Rout and others, [RF-Inversion](https://arxiv.org/abs/2410.10792).
- **Used to judge:** Zhai and others, [SigLIP](https://arxiv.org/abs/2303.15343).
