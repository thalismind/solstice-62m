# Symmetry guide

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can a sprite seen from the front be made symmetric while it is drawn, without mirroring half of it by hand? **Short answer: yes, for things that should be symmetric.** Averaging the model's estimate with its mirror image during the first half of the drawing straightens houses, gates and crabs, and costs no extra model runs. It spoils anything that should have two different sides, such as a knight with a sword in one hand.

**The guide is in the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes)**, as the [Symmetry Guide](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#guides). This page has the method and a test on Solstice 62M 1.0.

![Five sprites without the guide, at two strengths, mirrored to the end, and with the model run both ways](experiment-symmetry-guide.png)

*Turbo 20-step, each row from one seed (2, 2, 0, 3, 2 and 0 from the top), cut out of [the full sheet](test-sheet-turbo-20.png) and put side by side. The rows were chosen to show what changes: the house, crab and robot gain, the chest was seen from an angle, and the knights hold a sword.*

## Method

At every step, a diffusion model makes an estimate of the finished sprite. The guide replaces that estimate with a mix of itself and its mirror image:

`estimate + strength * (mirrored - estimate) / 2`

At strength 1 the result is exactly symmetric. It runs from noise level 1 down to 0.5 and then stops, so the layout comes out symmetric and the model is free to draw details such as light from one side.

| Setting | Default | What it does |
|---|---|---|
| Strength | 1 | 0.5 moves the estimate half of the way |
| Noise levels | 1 to 0.5 | 1 to 0 makes the finished sprite exactly symmetric |
| Mirror line | the middle of the canvas | or the middle of the sprite as it is so far |

Mirroring the estimate is our own simple step. We compared it with **running the model both ways**: ask the model about the noisy sprite and about its mirror image, turn the second answer back, and average the two. That is how [Visual Anagrams](https://arxiv.org/abs/2311.17919) (Geng, Park and Owens, 2023) draws pictures that show something else when turned or flipped. "Left" and "right" change places in the second prompt.

## Results

Nine prompts, eight seeds each: eight things that are about symmetric (domino, house, crab, shield, gate, cat face, chest, robot) and a knight with a sword. The number is the overlap of each outline with its own mirror image (IoU), where 1 is exactly symmetric.

| | Regular: eight objects | knight | Turbo 20-step: eight objects | knight | Turbo 10-step: eight objects | knight |
|---|---:|---:|---:|---:|---:|---:|
| No guide | 0.974 | 0.687 | 0.974 | 0.643 | 0.972 | 0.650 |
| Strength 0.5 | 0.986 | 0.724 | 0.983 | 0.709 | 0.984 | 0.708 |
| **Strength 1** | 0.998 | 0.954 | 0.992 | 0.861 | 0.992 | 0.831 |
| Strength 1, to the end | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Strength 1, about the sprite's own middle | 0.997 | 0.806 | 0.987 | 0.718 | 0.988 | 0.732 |
| Model run both ways | 0.971 | 0.692 | 0.972 | 0.652 | 0.973 | 0.658 |

For the eight objects, strength 1 adds +0.024 [+0.008, +0.042] on Regular, +0.018 [+0.007, +0.030] on Turbo 20-step and +0.020 [+0.009, +0.032] on Turbo 10-step. The brackets are 95% intervals from resampling the prompts, worked out by [`table.py`](table.py). The gains are small because most of these outlines are nearly symmetric without the guide.

**How it was judged.** The overlap was computed. It only sees the outline, and it can't tell a good sprite from a bad one. Everything below was judged by eye by one viewer, an AI assistant (Claude Opus 5.6), with the method names shown and no fixed instruction. The overlap of every sprite, and what was seen of each knight's sword, are in [`results.csv`](results.csv). The full sheets are there for [Regular](test-sheet-regular.png), [Turbo 20-step](test-sheet-turbo-20.png) and [Turbo 10-step](test-sheet-turbo-10.png).

### What worked

- **Objects at strength 1.** Most houses seen from a corner turn to face front, with the door in the middle. Gates get matching towers, crabs matching claws, and robots level arms.
- **All three models**, with the same settings.
- **No extra model runs.** The guide is a flip and an average.

### What failed

- **Held items.** Seven of the eight knights had a sword without the guide. At strength 1 on Regular, four of them grew a second one, one lost his, and two kept a small or broken piece. On Turbo the second sword usually comes out as loose pixels, and the knight loses contrast. At 0.5 all seven still hold one sword, though some are shorter or another colour.
- **Subjects drawn at an angle, on Turbo.** On Regular, strength 1 turns a chest and two gates to face front. On Turbo the two chests seen from an angle stay that way and lose contrast.
- **Mirroring to the end.** Shields, gates and crabs look the same as with the default. Where the sprite isn't symmetric already, two halves show through each other: a chest with two locks, a robot with four eyes, a knight with faint second arms.
- **The sprite's own middle** as the mirror line is no better. The outlines end up less symmetric about the middle of the canvas, which is what the overlap measures, and the knights break up too.
- **Running the model both ways** costs twice the model runs in the first half and leaves the overlap where it was. Some sprites change, and a few houses turn to the front, but there is no steady gain. The likely reason is that the model answers a mirrored sprite with a mirrored answer, so the average says nothing new. We didn't measure that.

**Which to use:** strength 1 for front views of objects, buildings and faces. For a character who holds something, 0.5, or no guide.

## Limits

- Nine prompts, all front views.
- One viewer, who knew which method was which.
- Top-to-bottom symmetry wasn't tested.
- Not tested: LoRAs, and the 5- and 2-step Turbo models.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU takes seconds; a CPU takes minutes.

```sh
python research/symmetry-guide/draw.py "stone castle gate, front view" --methods none half full --out gate.png
```

You get a sheet with a row for each method and a column for each seed, and the mean overlap is printed. To repeat the test above, run this for each of the three models: `teacher` (Regular), `student-20-step` and `student-10-step`.

```sh
python research/symmetry-guide/draw.py --prompts research/symmetry-guide/prompts.txt --seeds 8 \
  --checkpoint pytorch/d62-1224/student-20-step.safetensors --out test.png --json test.json
python research/symmetry-guide/table.py   # the table and the intervals above, from results.csv
```

The sheet has every method and seed. The picture at the top of this page was put together from it.

In your own code, the guide goes where a palette would:

```python
from symmetry import Mirror
generate.sample(..., palette=Mirror(strength=1.0))
```

## The code

- [`symmetry.py`](symmetry.py): the guide, the both-ways comparison and the overlap. `generate.py` and `model.py` are unchanged.
- [`draw.py`](draw.py): the sheet.
- [`prompts.txt`](prompts.txt): the nine prompts.
- [`table.py`](table.py) and [`results.csv`](results.csv): the numbers on this page, and the scores behind them.

Test: `python -m pytest research/symmetry-guide/test_symmetry_guide.py`

## Sources

- **Ours, no paper:** averaging the estimate with its mirror image, and where it starts and stops.
- **Adapted, for the comparison:** Geng, Park and Owens, [Visual Anagrams: Generating Multi-View Optical Illusions with Diffusion Models](https://arxiv.org/abs/2311.17919). They average the model's answers over the views of an illusion, each with its own prompt. We use one flip, and the same subject both ways. The code is our own.
