# Regional prompting

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can one part of a sprite have its own prompt? And can a bigger picture be drawn as a grid of sprites, each with a prompt? For parts of one sprite, a prompt each is rarely worth it: on Turbo 20-step, 21 of 24 sprites came out as asked, against 19 with one prompt. It can help when the side matters, such as a slime that is red on the left and blue on the right, though our single prompts didn't name the sides. A grid works for scenes, where a field can pass through four seasons. A single object repeats in every cell, and tall people mostly fail. Tested on Regular and Turbo 20-step with six sprites and eight canvases, four seeds each, judged by eye.

**The grid is in the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes)**, as the [Region Grid Sampler](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/example_workflows/README.md#region-grid). This page has the method and a test of both on Solstice 62M 1.0.

![Six sprites drawn with one prompt and with three ways to give each part its own prompt](experiment-regional-prompting.png)

*Turbo 20-step, seed 1 for all. Cut out of the [full test sheet](test-sheet-parts-turbo-20.png) and put side by side.*

## Background

A diffusion model draws in steps, and at each step it can be asked more than one question. **[MultiDiffusion](https://arxiv.org/abs/2302.08113)** (Bar-Tal and others, 2023) asks about each region with its own prompt and averages the answers where the regions overlap. The same averaging joins many small windows into one large picture. **[Mixture of Diffusers](https://arxiv.org/abs/2302.02412)** (Barbero Jiménez, 2023) also makes each window count less towards its edges, which hides the borders.

## Method

**Parts of one sprite.** At every step the model runs once for each part, on the whole sprite, with that part's prompt. Each answer counts only inside its part, and the border fades over two pixels. Top means the upper 12 of the 32 rows. Left and right are half each.

**A grid.** Each 32×32 cell has its own prompt. Further windows lie across the borders, half a cell apart, and a window's prompt is the average of the cells it covers. Windows count less towards their edges (a squared sine where Mixture of Diffusers has a Gaussian), and the ones across borders count 0.3 of a cell.

| Setting | Here |
|---|---|
| A part's prompt | the whole prompt, then the phrase: "slime, red slime" |
| The whole prompt beside the parts | not at all, or at 0.3 |
| Windows across borders | 0.3 of a cell, or none (separate cells) |

## Results

### Parts of one sprite

A sprite counts when both parts are as asked, on the side that was asked for, and the subject is whole. Four seeds each.

| | Regular: one prompt | whole + phrase | with the whole at 0.3 | phrase only, whole at 0.3 | Turbo 20-step: one prompt | whole + phrase | with the whole at 0.3 | phrase only, whole at 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Knight: red helmet, blue armour | 4 | 4 | 2 | 3 | 4 | 4 | 4 | 0 |
| Wizard: green hat, purple robe | 4 | 4 | 4 | 2 | 4 | 4 | 4 | 2 |
| Woman: red hair, yellow dress | 4 | 4 | 4 | 3 | 4 | 4 | 4 | 2 |
| Slime: left red, right blue | 0 | 0 | 0 | 1 | 0 | 3 | 1 | 1 |
| Knight: sword left, shield right | 2 | 3 | 2 | 0 | 3 | 2 | 1 | 0 |
| Potions: left red, right blue | 2 | 4 | 4 | 0 | 4 | 4 | 4 | 0 |
| **All, of 24** | 16 | 19 | 16 | 9 | 19 | 21 | 18 | 5 |

The single prompts don't name a side ("half red half blue slime"), so there a sprite on the wrong side is only bad luck. The differences between the first two columns are too small to call from four seeds.

### A grid

![A field through four seasons, cottages, trees and tall figures, each drawn as a grid of cells](experiment-region-grid.png)

*Turbo 20-step, seed 0, windows across the borders at 0.3. Cut out of the [full test sheet](test-sheet-grids-turbo-20.png) and put together. Top: four cells in a row. Below: 2×2 cells, then 1×2.*

A tall figure or tree counts when it is a single one from top to bottom, with no second face, body or crown.

| Two cells, one above the other | Regular | Turbo 20-step |
|---|---:|---:|
| Tree: crown above, trunk below | 0 of 4 | 0 of 4 |
| Knight, the whole prompt in both cells | 0 of 4 | 0 of 4 |
| Knight, only the legs below | 3 of 4 | 1 of 4 |
| Woman, only the legs below | 1 of 4 | 0 of 4 |
| Wizard, only the legs below | 0 of 4 | 0 of 4 |

**How it was judged.** By eye, by one viewer, an AI assistant (Claude Opus 5.6), with the method names shown and no fixed instruction beyond the two rules above. Nothing was measured. Some are close calls, such as armour between grey and blue. Every answer behind the two tables is in [`results.csv`](results.csv). What is said below about the fields, the cottages and the 2×2 trees was read off the full sheets and isn't in that file. The full sheets are there for parts on [Regular](test-sheet-parts-regular.png) and [Turbo 20-step](test-sheet-parts-turbo-20.png), and for grids on [Regular](test-sheet-grids-regular.png) and [Turbo 20-step](test-sheet-grids-turbo-20.png).

### What worked

- **A scene that changes along the way.** In all eight fields the cells join into one strip of fence and path, and spring, summer, autumn and winter follow in order. With seed 3 a pale patch breaks it at one border, on both models.
- **A cluster.** The cottage prompts give a pile of joined houses in all eight canvases, with the seasons in their corners. It is a village, not the one cottage the prompt names.
- **Left and right.** With a prompt for each side, the red potion stands on the left in all eight sprites. On Turbo three of four slimes have red on the left and blue on the right, and with one prompt none do. Only one of the three is split cleanly: another is red with a blue patch, and the third has green in between.

### What failed

- **Colours of clothes and hair gain nothing.** One prompt already gets the helmet, hat, robe and dress right every time in this test.
- **Short phrases alone.** "Sword" on the left and "round wooden shield" on the right make a shield with a sword, and no knight. Write the whole prompt and then the phrase.
- **Adding the whole prompt at 0.3** didn't help. It can fade the colours that the parts ask for: on Regular two knights lose the blue.
- **One object over several cells.** Every window draws the whole subject. One tree becomes two storeys of trees in all sixteen canvases.
- **Tall people.** With the whole prompt in both cells, a second knight stands below the first. Asking only for legs below helps the knight, but seven of eight women and all eight wizards fail, with a second face, a second body or a broken middle.

**Which to use:** one prompt for a sprite. When left and right matter and one prompt gets them wrong, try a prompt for each side. A grid for scenes and rows, with a subject that runs through every cell.

## Limits

- Six sprites and eight canvases, four seeds each. One viewer, who knew which method was which.
- The single prompts for the slime, the sword and shield, and the potions don't say which side is which. One prompt that names the sides wasn't tested, and it may do as well.
- Masks are straight halves and a top strip. Masks drawn to fit the sprite weren't tested.
- One weight (0.3) each for the whole prompt and for the windows across borders.
- Not tested: LoRAs, and the 10-, 5- and 2-step Turbo models.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU is best: the model runs once for each part or window at every step.

```sh
python research/regional-prompting/draw.py parts "two potion bottles side by side" \
  --left "red potion bottle" --right "blue potion bottle" --out potions.png
python research/regional-prompting/draw.py grid "field with a wooden fence in summer with green grass" \
  "field with a wooden fence in winter covered in white snow" --columns 2 --out field.png
```

To repeat the tests, run these for each model. This is Turbo 20-step; for Regular, use `teacher.safetensors` and other file names:

```sh
python research/regional-prompting/draw.py parts --tests research/regional-prompting/parts.txt \
  --checkpoint pytorch/d62-1224/student-20-step.safetensors --out parts-turbo-20.png
python research/regional-prompting/draw.py grid --tests research/regional-prompting/grids.txt \
  --checkpoint pytorch/d62-1224/student-20-step.safetensors --out grids-turbo-20.png
python research/regional-prompting/table.py   # the counts above, from our answers in results.csv
```

The sheets aren't scored by the script. To count your own, edit `results.csv`.

In your own code, prompts are encoded one at a time, as `generate.py`'s `TextEncoder` gives them:

```python
from regions import Parts, noise, part
parts = Parts(backend, [(red, part("left")), (blue, part("right"))])
sprites = parts.sample(noise([0, 1], 32, 32, backend.device), empty)
```

## The code

- [`regions.py`](regions.py): parts and grids. They use the sampling loop of `generate.py`; `generate.py` and `model.py` are unchanged.
- [`draw.py`](draw.py): the sheets.
- [`parts.txt`](parts.txt) and [`grids.txt`](grids.txt): the prompts.
- [`table.py`](table.py) and [`results.csv`](results.csv): the counts on this page and the answers behind them.

Test: `python -m pytest research/regional-prompting/test_regional_prompting.py`

## Sources

- **Adapted:** Bar-Tal, Yariv, Lipman and Dekel, [MultiDiffusion: Fusing Diffusion Paths for Controlled Image Generation](https://arxiv.org/abs/2302.08113). A prompt for each region or window, averaged at every step.
- **Adapted:** Barbero Jiménez, [Mixture of Diffusers for scene composition and high resolution image generation](https://arxiv.org/abs/2302.02412). Windows count less towards their edges. We use a squared sine, not their Gaussian.
- **Ours:** the whole prompt with a phrase, the average prompt for windows across borders, and the weights. The code is written from the papers, not from their repositories.
