# Factorized Diffusion for sprite recolouring and retexturing

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Give a finished sprite new colours, or fill its shape with another material, without training anything. **Short answer: hold one part of the sprite and let a prompt draw the rest.** Recolouring worked 98% of the time and retexturing 77%, at the cost of an ordinary draw.

**Both methods are supported** in the [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes): [recolour](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#recolour-a-sprite-with-a-prompt) is Pixel Art Shading Guide, and [retexture](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#retexture-a-sprite) is Pixel Art Structure Guide with a `source`. For everyday use, start with the [techniques page](../../docs/techniques.md#recolour-a-sprite). This page has the method and the test results.

![A green dragon, then the same dragon recoloured red, blue, purple and yellow](../../images/techniques-recolour.png)

## Background

**Factorized Diffusion** ([Geng, Park and Owens 2024](https://arxiv.org/abs/2404.11615)) splits a picture into parts, such as grey and colour or blurred and sharp. It has two ideas we used:

- **One prompt for each part.** The model runs once per prompt, and each result fills its own part of the picture.
- **Hold one part from a real picture**, and let a prompt draw the rest (section 3.5). The paper colours grey photos this way (appendix J), and notes that others had done this before.

We started with the first idea and ended with the second.

## Methods compared

| Method (Turbo 20-step) | Model runs | Recolour | Retexture |
|---|---:|---:|---:|
| **Hold part of the finished sprite** | 20 | **98.1%** (97.0 to 99.0) | **76.9%** (71.9 to 81.5) |
| Two prompts, one per part | 40 | 88.7% (85.6 to 91.5) | 68.2% (63.5 to 72.7) |
| Switch prompts part of the way, at noise level 0.75 | 20 | 80.7% (77.5 to 83.8) | 70.8% (65.8 to 75.6) |
| [FlowEdit](https://arxiv.org/abs/2412.08629), our own code from the paper | 84 | 95.2% (93.2 to 97.0) | not run |
| New prompt, same seed | 20 | 47.0% (42.6 to 51.3) | 40.6% (36.4 to 45.0) |

28 subjects, 8 colours or materials, and 4 seeds of each. In brackets: 95% intervals, explained under [Success criteria](#success-criteria). We chose the settings on other subjects. The held sprites started from noise unrelated to the source, as with a sprite you bring yourself.

On Regular (30 steps, one seed) holding the sprite gave 100% for recolour and 80.4% for retexture. The new prompt alone gave 31% and 50.4%.

**The new prompt alone** got the colour every time and the material 83% of the time. It mostly fails because the sprite changes shape.

### Other variants tested

- **Two prompts as a way to prompt.** One combined prompt ("dragon made of ice") gets both things into the sprite as often as two split ones, or more often, for half the work.
- **Broad shapes from one prompt, fine detail from another**, at several sizes. It gives an embossed look, such as gold skulls on a gold shield, but no more control than a prompt, and weaker outlines.
- **Taking the transparency from the material's prompt.** The outline is lost.
- **Averaging two prompts.** Worse than switching between them, at twice the cost.
- **Turning the hue of the finished sprite.** Grey and brown sprites don't change. A flat tint always takes, but also paints eyes, stems and gold trim.
- **Cutting a second sprite to the first one's shape.** It holds the outline, but leaves black gaps and cuts faces off.

## Method

At each step the model makes an estimate of the finished sprite. The guide edits that estimate, and the model goes on from there. Below noise level 0.2 the guide lets go, and the model finishes the details alone.

### Recolour

1. **Outline.** The transparency is set to the source's, and anything outside it is cleared.
2. **Brightness.** The source's light and dark, the plain average of red, green and blue, is first scaled as a whole to suit the new colour. Black outlines stay black.
3. **Strength.** Each pixel moves 70% of the way to that brightness. The colour stays with the prompt.

Holding the outline and matching the brightness are what matter:

| Setting (first test set) | Success |
|---|---:|
| As above | 96.4% |
| Full strength, or letting go at 0 or 0.4 instead of 0.2 | 95.6 to 96.4% |
| Brightness half matched | 92.2% |
| Brightness not matched | 85.4 to 93.8% |
| Outline not held | 23.2% |

Without matching, dark brown can't become yellow, and white becomes pink instead of red.

### Retexture

1. **Silhouette.** The transparency is set to the source's at full strength (`exact` on), and anything outside it is cleared.
2. **Outline.** Dark pixels on the source's 1-pixel edge keep their colour. Pale ones don't: holding them left a rim of the old colour on sprites without a dark outline.
3. **Prompt.** Everything inside is drawn from `<subject> made of <material>`.

| Setting (first test set) | Success |
|---|---:|
| `exact` on, letting go at 0, 0.2 or 0.4 | 81.6 to 82.4% |
| The same, with the source's edge kept | 82.8% |
| `exact` off | 58.0% |
| `exact` on, but only the material in the prompt | 64.6% |
| New prompt alone | 30.1% |

The 76.9% in the main table is without the edge kept; with the whole edge it was 78.0%. [`guides.py`](guides.py) and the node keep only the dark part of the edge, which is neither of the two. Call `retexture` with `dark=0` for no edge, or `dark=2` for the whole edge. The edge matters more for looks: the dark outline covers all of the edge instead of 81% of it.

### What differs from the paper

| | The paper | Here |
|---|---|---|
| Where the held part goes | into the noisy picture, after each step | into the model's clean estimate |
| How firmly | exactly | brightness at 70%, matched to the new colour |
| Until when | the end | noise level 0.2 |
| Also held | nothing | transparency, and the dark outline for retexture |

Pixel Art Structure Guide, which does the retexturing, is our own and is older than this work. It holds a known part, as the paper does, but wasn't built from it.

## Results by subject and material

| Subject | Recolour | Retexture |
|---|---:|---:|
| Animal | 98% | 86% |
| Person | 96% | 84% |
| Building | 97% | 83% |
| Vehicle | 99% | 80% |
| Furniture or container | 99% | 78% |
| Plant or food | 98% | 73% |
| Weapon or tool | 99% | 55% |

| Material | Retexture |
|---|---:|
| Snow | 97% |
| Pink flowers | 96% |
| Green emerald | 95% |
| Rusty iron | 87% |
| Blue water | 79% |
| Dark red brick | 72% |
| Dark chocolate | 68% |
| Autumn leaves | 21% |

- **Yellow is the weak colour** (91%; the other seven are 98 to 100%). On brown or grey sprites it lands on orange or gold.
- **Recolouring changes the whole sprite**, skin included.
- **Weapons and tools often keep a wooden handle** when retextured, or are too thin to show a material.
- **Windows, faces and patterns** inside the outline can move or go when retextured.
- **Leaves, chocolate and brick** are also weak with an ordinary prompt: the model barely knows them as materials.
- **Near-black sprites** came out too dark in pale colours, because the brightness could rise at most 3 times. These tests and release 0.7.0 of the nodes have that limit. The nodes on GitHub and [`guides.py`](guides.py) now allow 6 times, so they draw these sprites brighter than the tests did. In a later run of the recolour test, both limits scored the same, 98.0%.

On Turbo with fewer steps, recolour stays at 97 to 98%. Retexture is about 75%, and 71% on 2-step.

## Success criteria

By an automatic check, not by eye:

- **Recolour:** the asked colour is the commonest hue and covers over 20% of the sprite, the filled shapes overlap by more than 0.9 (IoU), and light and dark still line up with the source (correlation above 0.8).
- **Retexture:** [SigLIP](https://arxiv.org/abs/2303.15343) ([so400m](https://huggingface.co/google/siglip-so400m-patch14-384)) picks the right material out of 8 and the right subject out of 28, and the filled shapes overlap by more than 0.9 (IoU).

We chose the cut-offs. An overlap of 0.85 or 0.95 instead gives the same result for the held sprites. The intervals in the main table are 95% bootstrap intervals over the 224 pairs of subject and colour, or subject and material. They don't fully cover how much subjects differ from each other.

- **Subjects:** owl, turtle, wolf, snake; wizard with a pointed hat, farmer in overalls, woman in a long dress, skeleton warrior; axe, bow, hammer, magic staff; castle tower, windmill, tent, lighthouse; sailing ship, train engine, motorcycle, hot air balloon; cactus, cupcake, apple, sunflower; barrel, backpack, lantern, armchair.
- **Colours:** red, orange, yellow, green, teal, blue, purple, pink. The materials are in the table above.

## Not tested

- Success rates on art that Solstice didn't draw. We only checked those by eye, and they look right.
- LoRAs together with either method, the 16 and 64 px heads, and 48 px canvases.
- Recolouring a single part this way.

## How to run

Run these from the top of the repository, after [installing](../../README.md#install). The model downloads on first use. A GPU takes seconds; a CPU takes minutes.

**Compare the methods.** `--old` draws the source sprites, `--new` says what they should become:

```sh
python research/factorized-diffusion/edit.py recolour --old "owl, front view" --new "red owl, front view" --out owl.png
python research/factorized-diffusion/edit.py retexture --old "wolf, side view" --new "wolf made of ice, side view" --out wolf.png
```

You get a sheet with a row for each method and a column for each seed. It also prints how well the outline and the light and dark were kept.

**Use your own sprite.** It must be a 32×32 PNG with a transparent background:

```sh
python research/factorized-diffusion/edit.py recolour --source sprite.png --new "blue knight, front view" --out blue.png
```

The default model is Turbo 20-step. For Regular, add `--checkpoint pytorch/d62-1224/teacher.safetensors`.

## The code

- [`guides.py`](guides.py): the two guides, switching prompts, and one prompt for each part. They plug into the sampler in `generate.py`, which is unchanged.
- [`edit.py`](edit.py): the comparison sheet.

FlowEdit, the check for the right colour or material, and the script that added up the success rates aren't in this code. So it can draw and compare sprites, but not repeat the percentages.

Test: `python -m pytest research/factorized-diffusion/test_factorized_diffusion.py`

## Sources

- **Adapted:** Geng, Park and Owens, [Factorized Diffusion: Perceptual Illusions by Noise Decomposition](https://arxiv.org/abs/2404.11615). Both the split into parts and holding a part of a real picture.
- **Compared with:** Kulikov and others, [FlowEdit](https://arxiv.org/abs/2412.08629). Switching prompts part of the way is common practice, best known as [prompt editing](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features#prompt-editing) in the AUTOMATIC1111 web UI.
- **Used to judge:** Zhai and others, [SigLIP](https://arxiv.org/abs/2303.15343).
- **Related, not used:** [RePaint](https://arxiv.org/abs/2201.09865) and [ILVR](https://arxiv.org/abs/2108.02938) also keep a known part of a picture while the model draws the rest. [Composable Diffusion](https://arxiv.org/abs/2206.01714) combines several prompts in another way.
- **Ours:** brightness matching, holding the brightness only partly, holding the transparency and the dark outline, and editing the clean estimate.
