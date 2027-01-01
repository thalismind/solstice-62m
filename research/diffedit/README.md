# DiffEdit

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can one item in a sprite be swapped, added or recoloured, with the rest of the sprite left as it was? Outside the mask, every pixel stays exactly the same. Inside it, other things than the item can change too. The edit itself worked in about a third of the swaps (10 of 30), about half of the additions (7 of 12, one of them on a sprite that already had the item) and 4 of 18 recolours on Turbo 20-step. Most of the other recolours, and about half of the other swaps, were only part done. Shields, flower crowns and gowns went best, and staffs, bows and a helmet with horns failed. Tested on Regular and Turbo 20-step with 30 edits of ten characters, two seeds each, judged by eye.

**It is in the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes)**, as [Item Mask and Inpaint](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#equipment-item-mask-inpaint-item-extract-paper-doll). They have the same settings as "room 3" below. The nodes can also cut an item out as its own sprite and layer sprites like a paper doll; this page doesn't test that. For an example, see [Equipment swap](../../docs/techniques.md#equipment-swap-extract-and-paper-doll).

![Ten edits of a knight, a princess, an adventurer, a viking, an archer and a wizard: the sprite, the mask and the result](experiment-diffedit.png)

*Turbo 20-step, seed 43, room 3. The first six count as done, the cloak and crown as partly done, and the last two failed. The sprites were cut out of the [full test sheet](test-sheet-swaps-turbo-20.png) and put side by side.*

## Background

- **[DiffEdit](https://arxiv.org/abs/2210.11427)** (Couairon and others, 2022) finds where an edit belongs without anyone drawing a mask. It adds noise to the picture, asks the model about it with the old prompt and with the new one, and marks where the two answers differ. Only that part is then redrawn.
- **[RePaint](https://arxiv.org/abs/2201.09865)** (Lugmayr and others, 2022) redraws part of a picture and puts the known part back after every step. To make the two fit, it goes back a step and takes it again several times.

## Method

1. **Find it.** Add noise to the sprite at levels 0.4, 0.5 and 0.6, eight times each. Average how much the old and the new prompt disagree at each pixel.
2. **Make a mask.** Blur the map a little, keep what is above half of its highest value, drop specks, fill holes and add one pixel for the outline. Then drop whatever is more than four pixels away from the sprite.
3. **Give it room.** Clear pixels within three of the mask join in, so that the new item can have another shape.
4. **Redraw.** Draw the masked part from new noise with the new prompt. Put the other pixels back after every step, and take each step three more times as in RePaint.

**For a recolour**, the mask keeps only pixels of the old colour, in the mask or within two pixels of it. The redraw starts from the sprite at noise level 0.85, and the outline stays.

| Setting | Here | In the papers |
|---|---|---|
| Noise levels for the mask | 0.4, 0.5 and 0.6, 8 draws each | 50%, 10 draws |
| Threshold | 0.5 | 0.5 |
| What the masked part starts from | new noise, or the sprite at 0.85 for recolours | DiffEdit: the picture, run back to noise |
| Repeats of each step | 3 | RePaint: 10 |

## Results

### Edits

Ten characters, three edits each, seeds 42 and 43. **Done** means the new item or colour is there and the old one is gone. **Partly** means some of it: a crown on top of the hat, or a coat with one blue half.

| | Regular: done | partly | not | Turbo 20-step: done | partly | not |
|---|---:|---:|---:|---:|---:|---:|
| Swap an item, no room | 9 | 9 | 12 | 7 | 13 | 10 |
| **Swap an item, room 3** | 10 | 9 | 11 | 10 | 10 | 10 |
| Add an item, no room | 5 | 4 | 3 | 4 | 5 | 3 |
| **Add an item, room 3** | 6 | 5 | 1 | 7 | 4 | 1 |
| Recolour | 4 | 14 | 0 | 4 | 11 | 3 |

There are 30 swaps, 12 additions and 18 recolours on each model. Of the additions, one cleric on Turbo (seed 42) already had a shield before the edit, so its "done" doesn't show that the edit added one. Without that sprite, room 3 on Turbo gives 6 of 11.

| Swaps and additions with room 3, and recolours: done, of 2 seeds | Regular | Turbo 20-step |
|---|---:|---:|
| Tiara to flower crown, red to blue shield, pink to blue gown | 2 each | 2 each |
| Mace to staff | 2 | 1 |
| Fedora to cowboy hat | 2 | 1 |
| Add an antenna | 2 | 1 |
| Add a shield (knight), add a shield (cleric) | 1 each | 2 each |
| Add a straw hat | 1 | 2 |
| Axe to spear | 0 | 2 |
| Sword to axe, laser gun to sword, whip to torch | 1 each | 1 each |
| Helmet to wizard hat, add a fan | 1 each | 0 |
| Tricorn to bandana | 0 | 1 |
| The other 14 edits | 0 | 0 |

Recolours have a single mask, the colour mask, with no room around it.

### Two ways to ask where an item is

To find an item without changing it, ask for it in another colour ("holding a golden sword"), or leave it out of the prompt. Fifteen items, two seeds. An item counts as found when the mask covers about half of it or more, and no other part of the character.

| | Regular | Turbo 20-step |
|---|---:|---:|
| **The item in another colour** | 25 of 30 | 24 of 30 |
| The item left out | 11 of 30 | 14 of 30 |

**How it was judged.** By eye, by one viewer, an AI assistant (Claude Opus 5.6), with the settings shown and no fixed instruction beyond the rules above. Another viewer would put some edits in another column. Every answer is in [`results.csv`](results.csv) and [`items.csv`](items.csv). The full sheets, with the masks, are there for edits on [Regular](test-sheet-swaps-regular.png) and [Turbo 20-step](test-sheet-swaps-turbo-20.png), and for items on [Regular](test-sheet-items-regular.png) and [Turbo 20-step](test-sheet-items-turbo-20.png). One thing was checked by computer: in all the results on both edit sheets, no pixel outside a mask changed.

### What worked

- **Keeping the rest.** Face, pose and colours outside the mask are the same pixels as before.
- **Items with a clear place of their own:** the viking's shield, the princess's tiara and gown.
- **Room for additions.** With Turbo, the knight's shield is a sliver or missing without room, and whole with room 3 on both seeds.
- **Asking for another colour** to find an item. Leaving it out often marks the face or body as well.

### What failed

- **Recolours that stop halfway.** 25 of 36 over the two models are partly done. The mask finds part of the coat, cloak or robe, and the rest keeps its old colour. To recolour a whole sprite, see [Factorized Diffusion](../factorized-diffusion).
- **Thin items.** Only the top of the wizard's staff is found, so he ends up with a tip on a stick, not a sword. The archer's bow never becomes a crossbow.
- **Hats.** The crown sits on the wizard's hat in all four sprites. The viking keeps his helmet, and once loses his face to a fur collar. With room 3, three of four knights in a wizard hat keep part of the helmet.
- **Items that are already there.** Both archers have arrows on their backs before "add a quiver", and one cleric on Turbo already has a shield. Check the sprite before you ask.
- **More swaps with room 3?** Hardly: 10 against 9 on Regular and 10 against 7 on Turbo.

**Which to use:** room 3 for swaps and additions. Look at the mask first: if it misses part of the item, the edit will too. Try another seed when it fails.

## Limits

- 30 edits of ten characters, two seeds each. One viewer, who knew which setting was which.
- The sprites were drawn by the model from the old prompt. Sprites from elsewhere weren't tested.
- One threshold, and one number of repeats.
- Not tested: LoRAs, and the 10-, 5- and 2-step Turbo models.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU is best: finding the mask takes 48 runs of the model, twice that on Regular, and the redraw takes each step four times.

```sh
python research/diffedit/draw.py --old "knight holding a sword" --new "knight holding a battle axe" --out axe.png
python research/diffedit/draw.py --old "wizard in a blue robe" --new "wizard in a red robe" --recolour blue --out red.png
```

`--source sprite.png` edits your own 32×32 sprite with a transparent background; describe it with `--old`. To repeat the tests, run these for each model. This is Turbo 20-step; for Regular, use `teacher.safetensors` and other file names:

```sh
python research/diffedit/draw.py --swaps research/diffedit/swaps.txt \
  --checkpoint pytorch/d62-1224/student-20-step.safetensors --out swaps-turbo-20.png
python research/diffedit/draw.py --items research/diffedit/items.txt \
  --checkpoint pytorch/d62-1224/student-20-step.safetensors --out items-turbo-20.png
python research/diffedit/table.py   # the counts above, from our answers in results.csv and items.csv
```

The sheets aren't scored by the script. To count your own, edit the two files.

## The code

- [`diffedit.py`](diffedit.py): the difference, the mask, the colour mask and the redraw. `generate.py` and `model.py` are unchanged.
- [`draw.py`](draw.py): the sheets.
- [`swaps.txt`](swaps.txt) and [`items.txt`](items.txt): the edits and items of the tests.
- [`table.py`](table.py), [`results.csv`](results.csv) and [`items.csv`](items.csv): the counts on this page and the answers behind them.

Test: `python -m pytest research/diffedit/test_diffedit.py`

## Sources

- **Adapted:** Couairon, Verbeek, Schwenk and Cord, [DiffEdit: Diffusion-based semantic image editing with mask guidance](https://arxiv.org/abs/2210.11427). The mask from two prompts. We average three noise levels, and redraw from new noise where they run the picture back to noise (DDIM encoding).
- **Adapted:** Lugmayr and others, [RePaint: Inpainting using Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2201.09865). Put the known part back after every step, and repeat steps. We repeat each step 3 times, not 10.
- **Used:** Björn Ottosson, [OKLab](https://bottosson.github.io/posts/oklab/), to tell colours apart in the colour mask.
- **Ours:** the room around the mask, the colour mask, and the clean-up of the mask. The code is written from the papers, not from their repositories.
