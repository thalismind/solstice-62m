# FlowEdit for sprites

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can a finished sprite be edited by changing a few words of its prompt, with the rest left alone? **Short answer: yes, for swaps and recolours.** Started at noise level 0.8, FlowEdit turned a red potion blue and brown hair blonde in all 32 tries, and changed far less of the sprite than RF-Inversion did. Small things added to the outline, such as a cape, come out smaller, and the two fastest models often miss an axe.

**FlowEdit is in the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes)**, as mode `flowedit` of [Pixel Art Edit](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#edit-flowedit). This page has the method and a test on Solstice 62M 1.0.

![Five edits of a sprite: the source, FlowEdit from two start levels, RF-Inversion, and a new draw](experiment-flowedit.png)

*Regular, and the first seed of each edit, cut out of [the full sheet](test-sheet.png) and put side by side. The dragon already has a small gold band on its head in the source.*

## Background

The usual way to edit a picture with a diffusion model is to turn it back into noise, then draw it again with the new prompt. [RF-Inversion](https://arxiv.org/abs/2410.10792) (Rout and others, 2024) does this for flow models such as Solstice.

**[FlowEdit](https://arxiv.org/abs/2412.08629)** (Kulikov and others, 2024) skips the noise. It asks the model the same question twice, once with the old prompt and once with the new one, and moves the sprite only by the difference between the answers. Where the prompts agree, the answers mostly cancel out, and the sprite stays as it was.

## Method

From a start level `n_max` down to 0, at each noise level `t`:

1. Add fresh noise to the source sprite: `noisy = (1 - t) * source + t * noise`.
2. Shift that by what has changed so far: `noisy + edit - source`.
3. Run the model on the first with the old prompt, and on the second with the new one.
4. Move `edit` by the difference between the two velocities, times the size of the step.

Steps 1 to 3 run `n_avg` times with different noise, and the differences are averaged. This is algorithm 1 in the paper.

| Setting | Here | In the paper |
|---|---|---|
| Start level `n_max` | 0.8 of the steps | 33 of 50 steps (SD3), 24 of 28 (FLUX) |
| Draws per step `n_avg` | 2 | 1 |
| Guidance | 4 for both prompts | lower for the old prompt: 3.5 and 13.5 (SD3) |

- **`n_max` is the setting to change.** Higher changes more.
- **The model's memory is off.** Solstice Regular normally gets its last estimate of the sprite back at every step ([self-conditioning](https://arxiv.org/abs/2208.04202)). The noise is new each time here, so FlowEdit runs without it.

## Results

Five edits, four seeds each, on one source sprite per prompt. Regular drew the sources, and every model edited the same ones.

| Model | Method | Edit visible (of 20) | Pixels changed | Model runs |
|---|---|---:|---:|---:|
| Regular, 30 steps | FlowEdit from 0.6 | 7 | 3% | 144 |
| | **FlowEdit from 0.8** | 19 | 11% | 184 |
| | RF-Inversion | 20 | 28% | 162 |
| Turbo 20-step | FlowEdit from 0.6 | 8 | 2% | 48 |
| | **FlowEdit from 0.8** | 18 | 9% | 64 |
| | RF-Inversion | 19 | 31% | 40 |
| Turbo 10-step | FlowEdit from 0.6 | 8 | 2% | 24 |
| | **FlowEdit from 0.8** | 16 | 9% | 32 |
| | RF-Inversion | 19 | 29% | 20 |
| Turbo 5-step | FlowEdit from 0.6 | 8 | 2% | 12 |
| | **FlowEdit from 0.8** | 16 | 9% | 16 |
| | RF-Inversion | 16 | 18% | 10 |

A new draw from the source's own noise, with the new prompt, changed 40% of the pixels (Regular, one sprite per edit).

By edit, FlowEdit from 0.8 and RF-Inversion, out of 4:

| Edit | Regular | 20-step | 10-step | 5-step |
|---|---|---|---|---|
| Add a red cape | 4, 4 | 3, 4 | 3, 3 | 2, 2 |
| Sword to axe | 3, 4 | 3, 4 | 1, 4 | 2, 2 |
| Add a gold crown | 4, 4 | 4, 3 | 4, 4 | 4, 4 |
| Brown hair to blonde | 4, 4 | 4, 4 | 4, 4 | 4, 4 |
| Red potion to blue | 4, 4 | 4, 4 | 4, 4 | 4, 4 |

**How it was judged.** One viewer, an AI assistant (Claude Opus 5.6), looked at every sprite with the method names shown. There was no fixed instruction beyond one question for each sprite: is the thing that the new prompt asks for there, however small? A blade on a wooden shaft without an axe's head counted as no. A crown had to be on the head, and hair had to be blonde rather than light brown. A yes doesn't say that the edit looks good. The pixels were counted by a script: a pixel changed if it became opaque or clear, or if its colour moved by more than 48 (RGB distance, 0 to 255 per channel). With five edits, a gap of one or two sprites means nothing. Every answer and pixel count is in [`results.csv`](results.csv), and every sprite is in [`test-sheet.png`](test-sheet.png).

### What worked

- **Recolours.** The potion keeps its bottle, cork and cross, and the woman keeps her face, clothes and pose.
- **The rest of the sprite.** With FlowEdit, the knight's armour and pose stayed put in every cape and axe sprite. RF-Inversion usually redrew him with other arms, another helmet or another pose, and on two of four seeds it darkened the woman's skin (Regular, 20-step and 10-step). FlowEdit darkened one face too, on 5-step.
- **Every model size.** The same settings work on Regular and on Turbo.

### What failed

- **Starting at 0.6 is too low for swaps.** The sword stays a sword, the cape never appears, and the potion stays red. Blonde hair and the crown do work from there.
- **Additions are small.** FlowEdit's cape is a strip behind the knight, where RF-Inversion can draw a full one. The paper names the same limit: FlowEdit keeps the structure, which gets in the way of large changes.
- **The axe on 10 and 5 steps.** Most came out as a sword or spear on a wooden shaft.
- **Turbo's colours are duller.** The blue potion is greyer than on Regular.

**Which to use:** FlowEdit to change one thing and keep the rest. RF-Inversion when the new part needs room of its own and the sprite may change a little.

For changing the colour of a whole sprite, holding its light and dark works better than FlowEdit: see [Factorized Diffusion](../factorized-diffusion), which compares the two on 224 pairs of subject and colour.

## Limits

- Five edits, all of sprites that the model drew itself.
- One viewer, who knew which method was which.
- `n_avg`, guidance and start levels other than 0.6 and 0.8 weren't compared.
- Not tested: LoRAs, and editing several things at once.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU takes seconds; a CPU takes minutes.

```sh
python research/flowedit/edit.py --old "knight holding a sword" --new "knight holding an axe" --out axe.png
```

The source sprite is drawn from `--old`. To edit your own, a 32×32 PNG with a transparent background, describe it in `--old`:

```sh
python research/flowedit/edit.py --source sprite.png --old "knight holding a sword" --new "knight holding an axe" --out axe.png
```

You get a sheet with a row for each method and a column for each seed, and the share of pixels each one changed. `--n-max` sets FlowEdit's start levels. Change as few words as you can between the two prompts.

The default model is Turbo 20-step. To repeat the test above:

```sh
python research/flowedit/edit.py --edits research/flowedit/edits.txt --out test.png \
  --source-checkpoint pytorch/d62-1224/teacher.safetensors \
  --checkpoint pytorch/d62-1224/teacher.safetensors pytorch/d62-1224/student-20-step.safetensors \
  pytorch/d62-1224/student-10-step.safetensors pytorch/d62-1224/student-5-step.safetensors
```

The counts of visible edits were made by eye, so the script doesn't print them. The picture at the top of this page was put together from that sheet, with shorter labels.

## The code

- [`flowedit.py`](flowedit.py): FlowEdit, RF-Inversion and the pixel count. `generate.py` and `model.py` are unchanged.
- [`edit.py`](edit.py): the comparison sheet.
- [`edits.txt`](edits.txt): the five edits.
- [`results.csv`](results.csv) and [`test-sheet.png`](test-sheet.png): the answer for every sprite, and the sprites.

RF-Inversion runs here with gamma 0.5 and eta 0.9 for the first tenth of the steps, at least one.

Test: `python -m pytest research/flowedit/test_flowedit.py`

## Sources

- **Used:** Kulikov, Kleiner, Huberman-Spiegelglas and Michaeli, [FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models](https://arxiv.org/abs/2412.08629). The code is our own, from algorithm 1.
- **Compared with:** Rout and others, [Semantic Image Inversion and Editing using Rectified Stochastic Differential Equations](https://arxiv.org/abs/2410.10792) (RF-Inversion). Our own code, from equations 8 and 15.
- **Part of the model:** Chen, Zhang and Hinton, [Analog Bits](https://arxiv.org/abs/2208.04202), for self-conditioning.
