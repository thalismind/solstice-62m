# RF-Inversion and RF-Edit for editing sprites

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Change one thing in a finished sprite with a new prompt: give the knight a cape, swap the sword for an axe. We compared two methods that first run the sprite back to noise, RF-Inversion and RF-Edit, with the simpler SDEdit, which only adds noise. **Short answer: start with SDEdit. Use RF-Inversion when SDEdit leaves the change out, and RF-Edit to open something.** None of them could take a dragon's wings off.

**RF-Inversion is in the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes)** as the `rf_inversion` mode of [Pixel Art Edit](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/example_workflows/README.md#edit), next to `sdedit`. SDEdit is also `--init-image` in [`generate.py`](../../docs/usage.md#picture-and-doodle-to-sprite). RF-Edit is only here.

![Thirteen edits of ten sprites, four seeds each, with SDEdit, RF-Inversion and RF-Edit](experiment-edits.png)

*Regular, all 13 edits, seeds 0 to 3 from left to right in each group, nothing left out.*

## How they work

Solstice draws by following a velocity from noise (level 1) to a sprite (level 0). All three methods start part of the way, or all the way, back at the noise:

- **[SDEdit](https://arxiv.org/abs/2108.01073):** mix the sprite with random noise up to a chosen level, the strength, and draw from there with the new prompt.
- **[RF-Inversion](https://arxiv.org/abs/2410.10792):** follow the velocity backwards, from the sprite all the way to noise, so the noise still "remembers" the sprite. Then draw with the new prompt. Two pulls steer it:
  - On the way up, `gamma` pulls towards ordinary random noise, so that the result is easier to edit: `v + gamma ((noise - x) / (1 - t) - v)`.
  - On the way down, `eta` pulls back towards the sprite for the first few steps: `v + eta ((x - sprite) / t - v)`.
- **[RF-Edit](https://arxiv.org/abs/2411.04746):** also runs backwards first, and keeps the self-attention values (V) it meets on the way. In the first steps of the new drawing, those values replace the model's own. The new drawing decides where to look, and sees the old sprite there.

### What differs from the papers

| | The papers | Here |
|---|---|---|
| Solver | RF-Inversion: Euler. RF-Edit: RF-Solver, its own second-order method | the model's own: Heun on Regular, Euler on Turbo. **RF-Solver wasn't tested** |
| Prompt on the way up | RF-Inversion: empty | the sprite's old prompt |
| Pull back (`eta`) | 0.7 to 1.0, until step 5 to 8 of 28 in most tasks | 0.9 for the first 3 of 30 steps |
| Shared values | the last 19 single blocks of Flux, for about 5 steps | the 8 core blocks, in each of their 3 passes, for 5 of 30 steps |
| Guided steps | | the values are shared with the unguided run too |

"RF-Edit" on this page means its shared attention values alone, without the pull (`eta` 0). `both` means the two together.

## Results

Regular, 30 steps, guidance 4, Prism 60M text encoder. Ten sprites, 13 edits, and four seeds of each: 52 sprites for each method. SDEdit has strength 0.7, RF-Inversion `gamma` 0.5 and `eta` 0.9 for 3 steps, and RF-Edit shares values for 5 steps.

Each cell has two counts out of 4: **the change is there / it is still the same drawing** (pose, facing and overall shape).

| Edit | SDEdit | RF-Inversion | RF-Edit |
|---|---:|---:|---:|
| Knight: add a red cape | 1 / 4 | **4 / 4** | 4 / 2 |
| Knight: sword to axe | 4 / 4 | 4 / 4 | 4 / 4 |
| Wizard: add a book | 4 / 4 | 4 / 4 | 3 / 1 |
| Dragon: add a gold crown | 4 / 4 | 4 / 3 | 4 / 1 |
| Dragon: no wings | 0 / 4 | 0 / 3 | 0 / 1 |
| Door: open | 0 / 4 | 0 / 4 | 1 / 3 |
| Bookcase: empty the shelves | 0 / 4 | **2 / 4** | 2 / 2 |
| Woman: blonde hair | 4 / 4 | 4 / 4 | 4 / 4 |
| Woman: add a straw hat | 4 / 4 | 4 / 4 | 4 / 3 |
| Potion: empty the bottle | 0 / 4 | 0 / 4 | 0 / 4 |
| Chair: add a red cushion | 4 / 4 | 4 / 3 | 4 / 2 |
| Wardrobe: open, clothes inside | 0 / 4 | 0 / 4 | **3** / 0 |
| Sword: gold hilt | 4 / 4 | 4 / 4 | 4 / 4 |
| **All 52** | **29 / 52** | **34 / 49** | **37 / 31** |
| Model runs for one sprite | 82 | 162 | 163 |

**How it was counted.** By eye, by one viewer, an AI assistant, who could see which method was which. It isn't a blind test, and four seeds of one sprite are too few for a success rate or an interval. Every sprite it counted is in the picture above, so you can count again. Half-done changes weren't counted: RF-Inversion opened the top half of the door three times and darkened part of the wardrobe three times. The wardrobe counts as open without clothes, because nothing in any of them reads as clothes.

- **SDEdit** kept the drawing every time. It mostly missed the cape, and changed the shelves and the doors very little.
- **RF-Inversion** kept the drawing almost as well and made larger changes, for twice the work. "The same drawing" is a loose mark: the knight keeps his pose, but his arms, helmet and armour shift by some pixels.
- **RF-Edit** often drew a new sprite: another dragon from another side, the wizard turned around, a different wardrobe. It is the only one that opened the wardrobe, but never the same wardrobe.
- **Other things change too.** With blonde hair, the woman's skin came out darker in 3 of 4 seeds, with every method. Say in the prompt what should stay.

## Edits that failed

We tried five of the harder edits again, with a negative prompt ("wings", "books", "closed door", "closed doors"; none for the wizard's book), fewer pulled steps, `eta` 0.7, guidance 6, SDEdit at 0.8, and both methods together. [All of them](sheets/regular-hard-edits.png).

- **Removing a part:** the dragon kept its wings in all 28 sprites. Naming what to leave out doesn't remove it, and neither does a negative prompt.
- **Emptying:** two seeds gave empty shelves with every setting, and one never did. The seed matters more than the setting. The bottle, not tried again, always had something in it.
- **Opening:** the door got a dark upper half in most sprites. On one seed it swung open with fewer pulled steps, `eta` 0.7, or both methods together. The negative prompt gave the wardrobe more dark gaps, but still no clothes.
- **A held object:** the small book appeared in every setting.

To remove or replace one part, redraw only that part with a mask: [Pixel Art Inpaint](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#equipment-item-mask-inpaint-item-extract-paper-doll). We didn't compare it here.

## Other settings on Regular

[All 13 edits](sheets/regular-variants.png) with four more settings. These were looked at, not counted, apart from the cape.

- **Pulling for 6 steps** instead of 3 stays closer to the sprite and edits less: one clear cape in four instead of four.
- **Sharing values for 8 steps** instead of 5 looks the same as 5: new drawings again.
- **Sharing in the decoder blocks** instead of the core redraws less often, but still does.
- **Both:** much like RF-Inversion alone.

## Turbo models

Turbo models have fewer steps, so the pull must be shorter. Sprites with the change, out of 4, in the two edits where the settings mattered most:

| Model | Setting | Red cape | Sword to axe |
|---|---|---:|---:|
| Turbo 20-step | SDEdit 0.7 | 1 | 3 |
| | **RF-Inversion, 2 steps** | 4 | 4 |
| | RF-Inversion, 6 steps | 1 | 3 |
| | RF-Edit, 10 steps | 4 | 4 |
| Turbo 10-step | SDEdit 0.7 | 1 | 3 |
| | **RF-Inversion, 1 step** | 3 | 4 |
| | RF-Inversion, 3 steps | 1 | 1 |
| | RF-Edit, 5 steps | 4 | 4 |
| Turbo 5-step | SDEdit 0.7 | 1 | 3 |
| | **RF-Inversion, 1 step** | 2 | 4 |
| | RF-Edit, 2 steps | 4 | 4 |

Counted the same way, from all 13 edits on [20](sheets/turbo-20-step.png), [10](sheets/turbo-10-step.png) and [5 steps](sheets/turbo-5-step.png). The crown, hair, hat, cushion and gold hilt came out on every seed in every row.

- **Pull for a tenth of the steps**, and at least one. A third of them holds the edit back.
- **RF-Edit redraws the subject here too**, and sharing values in every step looks the same as in half of them.
- **On Turbo 5-step one step is already a fifth of the drawing.** A [weaker pull](sheets/turbo-5-step-weaker-pull.png), `eta` 0 or 0.3, gave three capes instead of two, but turned more dragons to face the viewer. `gamma` 0.3 was worse: no red capes, bluer armour and a faded chair.
- **No Turbo model emptied the shelves cleanly or removed the wings.**

## With a LoRA

We drew five sprites with the [Gradients LoRA](https://huggingface.co/ThalisAI/solstice-gradients-lora) at strengths [0.6](sheets/gradients-lora-0.6.png) and [1.0](sheets/gradients-lora-1.0.png), on Regular. The LoRA is on in both directions.

- **RF-Inversion worked best.** The sword kept its shape and got a red and yellow blade on all four seeds at 0.6. At 1.0 one blade ended in purple. The hilt changed colour too on three of four.
- **SDEdit at 0.5 and 0.7** mixed in blue, green or purple on most swords, and at 0.5 left some of the red potion.
- **RF-Edit** did the blade as well, but redrew the dragon.
- **Large or plain shapes barely took it.** The wizard's robe turned purple without clear bands, and the door got orange edges and usually lost its window.

## Settings to start with

| | Regular | Turbo 20-step | Turbo 10- and 5-step |
|---|---|---|---|
| SDEdit strength | 0.7 | 0.7 or more | 0.7 or more |
| RF-Inversion: `gamma`, `eta` | 0.5, 0.9 | 0.5, 0.9 | 0.5, 0.9 |
| RF-Inversion: pulled steps | 3 | 2 | 1 |
| RF-Edit: steps that share values | 5 | 10 | half |

Describe the whole new sprite in the new prompt, not only the change. We always gave the old prompt too. Turbo keeps more of a picture than Regular at the same SDEdit strength, so the [usage page](../../docs/usage.md#picture-and-doodle-to-sprite) suggests about 0.15 more; the tests here used 0.7.

## Limits

- Ten sprites, all drawn by Solstice itself, one for each subject and picked for being clean. Not tested here on other art.
- One viewer, not blind, and no automatic score.
- The settings come from earlier tests of the same edits, not from a separate set.
- Not tested: RF-Solver, other noise levels for sharing values, ONNX, and canvases above 32×32.
- FlowEdit edits without running the sprite back to noise, and isn't compared here. The [FlowEdit page](../flowedit/README.md) tests it against RF-Inversion on five edits of other source sprites. There FlowEdit changed fewer pixels, and RF-Inversion usually redrew the knight's arms, helmet or pose.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU takes seconds to minutes; a CPU takes longer.

**Edit one sprite** with each method, four seeds each, on Turbo 20-step:

```sh
python research/rf-edit/compare.py --source research/rf-edit/sources/knight.png --out cape.png \
    --old "knight in blue steel plate armour with a visored helmet, holding a sword" \
    --new "knight in blue steel plate armour with a visored helmet, holding a sword, wearing a red cape"
```

Your own sprite must be a 32×32 PNG with a transparent background. Without `--source`, the sprite is drawn from `--old` first. For one setting of your own, add `--eta-steps`, with `--eta`, `--gamma`, `--share-steps` and `--share-in` if you like.

**Redraw the tests** on this page:

```sh
T=pytorch/d62-1224
python research/rf-edit/compare.py --test edits --checkpoint $T/teacher.safetensors --out edits.png
python research/rf-edit/compare.py --test variants --checkpoint $T/teacher.safetensors --out variants.png
python research/rf-edit/compare.py --test hard --checkpoint $T/teacher.safetensors --out hard.png
python research/rf-edit/compare.py --test edits --out turbo-20.png     # and with $T/student-10-step, $T/student-5-step
python research/rf-edit/compare.py --test weak --checkpoint $T/student-5-step.safetensors --out weak.png
python research/rf-edit/compare.py --test gradients --checkpoint $T/teacher.safetensors \
    --lora gradients.safetensors --lora-strength 0.6 --out gradients.png
```

The pictures here were drawn on an NVIDIA GPU. A CPU makes different noise from the same seed, so it draws other sprites. Another card, or another batch size, can change a few pixels.

## The code

- [`rf_edit.py`](rf_edit.py): both methods. `model.py` is unchanged.
- [`compare.py`](compare.py): the methods next to each other, and the tests on this page.
- [`tests.json`](tests.json): the prompts, and the seed of each source sprite. [`sources/`](sources): the sprites, drawn on Regular and picked from 12 seeds each.
- [`sheets/`](sheets): every sprite of the other tests.

Test: `python -m pytest research/rf-edit/test_rf_edit.py`

## Sources

- **Used:**
  - Rout and others, [Semantic Image Inversion and Editing using Rectified Stochastic Differential Equations](https://arxiv.org/abs/2410.10792) (RF-Inversion): equations 8 and 15, and algorithms 1 and 2.
  - Meng and others, [SDEdit](https://arxiv.org/abs/2108.01073): adding noise and drawing from there.
- **Adapted:** Wang and others, [Taming Rectified Flow for Inversion and Editing](https://arxiv.org/abs/2411.04746) (RF-Edit): the shared attention values, equations 10 to 14, without its RF-Solver.
- **Related, not used:** Kulikov and others, [FlowEdit](https://arxiv.org/abs/2412.08629). [ComfyUI-Fluxtapoz](https://github.com/logtd/ComfyUI-Fluxtapoz) has both methods for Flux; the code here was written from the papers, not from it.
- **Ours:** the shorter pull, sharing values in looped blocks, and the tests.
