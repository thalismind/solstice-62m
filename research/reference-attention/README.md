# Reference attention

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can the model draw a character again, from another side or in another pose, by looking at a sprite it has already made? Yes for a new colour: it keeps its pose and changes colour. A new pose works too, but the character follows the reference only loosely. For turnarounds it helped little: with the same seed and only the view words changed, the model already drew the sides and the back, and the reference sometimes put the face on the back. Tested on Regular and Turbo 20-step with 12 turnarounds (two seeds), nine new poses and three new colours (four seeds), judged by eye and with two measurements.

**It is in the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes)**, in [Turnaround](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#turnaround), which draws the front, both sides, the back and a three-quarter view. Its default is the row "encoder + decoder, from 0.6" below. This page has the method and a test on Solstice 62M 1.0.

![A blue knight and a red dragon drawn again sitting, running, sleeping, breathing fire and in another colour, with no reference and with three kinds of reference attention](experiment-reference-attention.png)

*Turbo 20-step. The knight uses seed 2 and the dragon seed 0. The sprites were cut out of the [full test sheet](test-sheet-poses-turbo-20.png) and put side by side. The knight with core blocks was asked to sit and didn't.*

## Background

In a self-attention layer, every part of a picture looks at every other part. Let one picture look at a second one as well, and it picks up that picture's colours and details. Nothing is trained.

- **[StyleAligned](https://arxiv.org/abs/2312.02133)** (Hertz and others, 2023) lets each picture in a batch look at the first one, so that they share a style.
- **[MasaCtrl](https://arxiv.org/abs/2304.08465)** (Cao and others, 2023) edits the pose of a picture this way. It waits a few steps before it starts, because the layout is set early and would otherwise be copied too.

## Method

1. Take a finished sprite, the reference, with its prompt.
2. At each step, add noise to the reference until it is as noisy as the sprites being drawn, and run it through the model beside them.
3. In the chosen self-attention blocks, each new sprite looks at itself and at the reference. The reference looks only at itself.

| Setting | Values | What it does |
|---|---|---|
| Blocks | enc and dec, core, pix | Solstice looks at 16×16 positions in its encoder and decoder blocks, at 8×8 in its core, and at every pixel in its pixel blocks |
| Start level | 1, 0.8, 0.7, 0.6, 0.4 | 1 looks at every step. 0.6 leaves the first steps, which set the pose, to the prompt |
| Weight | 1 or 2 | how much the reference counts against the sprite itself |

The reference is added to what a sprite sees, as in StyleAligned. MasaCtrl swaps it in instead. StyleAligned also matches the statistics of the attention layers (AdaIN); we leave that out.

## Results

### New poses and colours

Three references (a blue knight, a wizard, a red dragon), each with three new poses and one new colour, four seeds each. The reference was used at every step. The number is the overlap (IoU) of a new sprite's outline with the reference's: near 1, the pose was copied.

| | Regular: new pose | new colour | Turbo 20-step: new pose | new colour |
|---|---:|---:|---:|---:|
| No reference | 0.64 [0.61, 0.69] | 0.66 | 0.65 [0.61, 0.70] | 0.69 |
| **Core, weight 1** (for poses) | 0.70 [0.66, 0.74] | 0.72 | 0.67 [0.63, 0.72] | 0.71 |
| Core, weight 2 | 0.71 [0.67, 0.76] | 0.75 | 0.68 [0.64, 0.73] | 0.71 |
| **Encoder + decoder, weight 2** (for colours) | 0.86 [0.82, 0.89] | 0.88 | 0.82 [0.77, 0.86] | 0.83 |
| All blocks, weight 1 | 0.90 [0.86, 0.93] | 0.92 | 0.85 [0.80, 0.90] | 0.87 |
| All blocks, weight 2 | 0.91 [0.88, 0.95] | 0.93 | 0.89 [0.85, 0.93] | 0.90 |

The brackets are 95% intervals from resampling the nine poses. Three colours are too few for one. At the core, weights 1 and 2 can't be told apart by this number.

### Turnarounds

Twelve subjects, two seeds, four views each. All views use the seed of the front view. "Colours" is the share of a view's pixels whose colour is also in the front view. "Gain" compares it with the same seed and no reference, with a 95% interval from resampling the subjects. "Faces" counts the back views that show a visor, eyes, nose or beard from the front, for the nine subjects that can have a face.

| | Regular: colours | gain | outline overlap | faces | Turbo 20-step: colours | gain | outline overlap | faces |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Same seed, no reference | 0.87 | | 0.79 | 1 of 18 | 0.88 | | 0.79 | 1 of 18 |
| Image to image, strength 0.85 | 0.89 | +0.02 [+0.00, +0.04] | 0.95 | 1 of 18 | 0.89 | +0.01 [-0.01, +0.03] | 0.95 | 1 of 18 |
| Encoder + decoder, every step | 0.92 | +0.05 [+0.03, +0.08] | 0.97 | 14 of 18 | 0.92 | +0.04 [+0.00, +0.08] | 0.93 | 9 of 18 |
| Encoder + decoder, from 0.8 | 0.90 | +0.03 [+0.01, +0.05] | 0.93 | 14 of 18 | 0.92 | +0.03 [+0.00, +0.08] | 0.90 | 9 of 18 |
| Encoder + decoder, from 0.7 | 0.88 | +0.01 [-0.01, +0.03] | 0.82 | 8 of 18 | 0.91 | +0.02 [-0.01, +0.07] | 0.85 | 8 of 18 |
| Encoder + decoder, from 0.6 | 0.87 | +0.00 [-0.01, +0.02] | 0.80 | 5 of 18 | 0.90 | +0.02 [-0.02, +0.06] | 0.80 | 5 of 18 |
| Encoder + decoder, from 0.4 | 0.88 | +0.01 [-0.02, +0.03] | 0.79 | 1 of 18 | 0.90 | +0.02 [-0.00, +0.05] | 0.80 | 1 of 18 |
| All blocks, from 0.6 | 0.92 | +0.05 [+0.02, +0.09] | 0.81 | 6 of 18 | 0.93 | +0.05 [+0.02, +0.09] | 0.82 | 6 of 18 |
| All blocks, from 0.7 | 0.93 | +0.06 [+0.03, +0.10] | 0.89 | 11 of 18 | 0.94 | +0.06 [+0.03, +0.10] | 0.90 | 10 of 18 |
| Decoder + pixel blocks, from 0.6 | 0.92 | +0.05 [+0.02, +0.07] | 0.81 | 6 of 18 | 0.93 | +0.05 [+0.03, +0.09] | 0.82 | 6 of 18 |

![Five views of a small green dragon and of a knight, with no reference and with three kinds of reference attention](experiment-turnaround.png)

*Turbo 20-step, seed 42. Cut out of the [full test sheet](test-sheet-views-turbo-20.png) and put side by side.*

**How it was judged.** The colours and outlines were computed. They can't tell whether a view is right or a sprite is good. Faces and everything below were judged by eye by one viewer, an AI assistant (Claude Opus 5.6), with the method names shown and no fixed instruction. Some faces are close calls, such as a beard seen from the side. Every score is in [`results/`](results) and every face in [`faces.csv`](faces.csv). The full sheets are there for turnarounds on [Regular](test-sheet-views-regular.png) and [Turbo 20-step](test-sheet-views-turbo-20.png), and for poses on [Regular](test-sheet-poses-regular.png) and [Turbo 20-step](test-sheet-poses-turbo-20.png).

### What worked

- **New colours, with the encoder and decoder at weight 2.** The knight in red, the wizard in green and the dragon in blue stand as the reference does, with every seed on both models. A few blue dragons keep some orange.
- **New poses, with the core blocks.** Dragons sleep and breathe fire, and most knights run. The outlines move only a little towards the reference. Capes and crests that the reference doesn't have still turn up.
- **Starting late keeps the views.** From 0.6, many side views are still side views, but others, such as the chest and one of the houses, turn back towards the front. At every step, nearly all views turn into the front view.

### What failed

- **All blocks at every step copy the sprite.** Knights don't sit or run and dragons don't sleep. At weight 2 even the new colour is ignored: the knight stays blue and the wizard too.
- **New poses with the encoder and decoder at weight 2.** The reference's pose comes back, as with all blocks.
- **Encoder and decoder from 0.6, for turnarounds.** The gain in shared colours can't be told from zero on either model, and five backs of 18 show a face, against one without a reference.
- **More blocks from 0.6.** All blocks, or the decoder and pixel blocks, do bring in more of the front's colours. They also bring in its parts: faces on backs, and houses whose side view has pieces of the front wall.
- **Image to image.** At strength 0.85 most side views stay front views. Its backs are fine.
- **Facing left or right** is sometimes ignored, with or without a reference. So is sitting, with the core blocks.

**Which to use:** the encoder and decoder at weight 2 for a new colour, and the core for a new pose, where weight 2 showed no clear advantage over 1. For a turnaround, try the same seed without a reference first. If the colours drift, add the reference from 0.6 or 0.4 and check the back.

## Limits

- One reference for each of three characters in the pose test, and three new colours in all.
- Every reference was drawn by the model itself. Sprites from elsewhere weren't tested.
- One viewer, who knew which method was which.
- On Regular, the turnaround row "encoder + decoder, from 0.6" was drawn in a second run, with the same prompts, seeds and settings. Its scores and sprites were then put into the full files. `--methods all` draws it along with the others, so a repeat needs no such step.
- Not tested: LoRAs, and the 10-, 5- and 2-step Turbo models.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU is best: each new sprite also runs the model on the reference.

```sh
python research/reference-attention/draw.py poses --old "blue knight" --new "red knight" --methods none enc-dec-2 --out knight.png
python research/reference-attention/draw.py views "knight in silver armour with a red cape, holding a sword" --out views.png
```

`--source sprite.png` takes your own 32×32 sprite as the reference for `poses`; describe it with `--old`. To repeat the tests, run these for each model. This is Turbo 20-step; for Regular, use `teacher.safetensors` and put `regular` in the file names in place of `turbo-20`:

```sh
python research/reference-attention/draw.py views --subjects research/reference-attention/subjects.txt --methods all --seed 42 --seeds 2 \
  --checkpoint pytorch/d62-1224/student-20-step.safetensors \
  --out views-turbo-20.png --json research/reference-attention/results/views-turbo-20.json
python research/reference-attention/draw.py poses --poses research/reference-attention/poses.txt --methods all \
  --checkpoint pytorch/d62-1224/student-20-step.safetensors \
  --out poses-turbo-20.png --json research/reference-attention/results/poses-turbo-20.json
python research/reference-attention/table.py
```

`table.py` makes the tables above from `results/` and `faces.csv`. The new files take the place of ours in `results/`. The faces stay as we counted them: judge your own sheets and edit `faces.csv`.

In your own code, wrap the model:

```python
from reference import Reference
looking = Reference(backend, sprite, sprite_prompt, blocks=("enc", "dec"), weight=2, until=1)
generate.sample(looking, prompt, empty, ...)
```

## The code

- [`reference.py`](reference.py): reference attention and the two measurements. `generate.py` and `model.py` are unchanged.
- [`draw.py`](draw.py): the sheets.
- [`subjects.txt`](subjects.txt) and [`poses.txt`](poses.txt): the prompts.
- [`table.py`](table.py), [`results/`](results) and [`faces.csv`](faces.csv): the numbers on this page and what is behind them.

Test: `python -m pytest research/reference-attention/test_reference_attention.py`

## Sources

- **Adapted:** Hertz, Voynov, Fruchter and Cohen-Or, [Style Aligned Image Generation via Shared Attention](https://arxiv.org/abs/2312.02133). Pictures look at the first one in the batch. We leave out its AdaIN step, and choose which blocks look.
- **Adapted:** Cao and others, [MasaCtrl: Tuning-Free Mutual Self-Attention Control for Consistent Image Synthesis and Editing](https://arxiv.org/abs/2304.08465). Start only after the layout has formed. They replace what the picture sees with the source; we add to it.
- **Ours:** the weights, and the choice of blocks for poses, colours and turnarounds. The code is written from the papers, not from their repositories.
