# ControlNet for sprites

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can a small trained network make the model follow a drawing of edges, a depth map or a stick figure, and does it do that better than the guides that need no training? **Short answer: for edges and depth, yes, but it doesn't clearly get the prompt right more often.** Segmentation's gain is very small. Scribble does worse than the free guide by our strict shape check, and about as well if the outline may be a pixel off. For pose we looked at sheets: [most poses carry over](#pose) to another character, but kicks come out lower. A net for [rough art](#rough-art) turns a flat placeholder into a sprite that looks finished more often than with SDEdit, but keeps its colours less well.

[`generate.py`](../../docs/usage.md#controlnet) draws with all of them through `--control`. Our [ComfyUI nodes](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#controlnet) have it in the GitHub version. This folder has the code to train one on your own sprites, and our test with its scores. **The trained nets are on Hugging Face:** [Solstice 62M ControlNet](https://huggingface.co/ThalisAI/solstice-62m-controlnet), pose, [rough art](#rough-art), [inpaint](#inpaint) and [palette](#palette) included. **To draw from your own outline** instead of a finished sprite, see [One outline, a matching set](../../docs/techniques.md#one-outline-a-matching-set). A net for [another view](#another-view) of a character is tested but not released. [Two nets at once](#two-nets-at-once) also work, such as lines from one and colours from the other. [One all-in-one net](#all-in-one-one-net-for-seven-kinds-of-map) reads seven kinds of map, about as well as the separate nets.

![A ship and a backpack, the maps made from them, and the same subjects drawn in a new material after each map](controlnet.png)

*In each pair of rows, the top one has the source and what each method is given, and the bottom one what it drew. The prompts are "sailing ship made of pink flowers, side view" and "backpack made of rusty iron, front view", on Turbo 20-step. Both subjects were picked before drawing, and each has one seed, different from the source's.*

## How it works

[ControlNet](https://arxiv.org/abs/2302.05543) keeps the model frozen and trains a copy of its first half. The copy reads the map. What it finds is added to the frozen model through convolutions that start at zero, so an untrained net changes nothing at all.

- **The copy:** the 32×32 stem and the four blocks at 16×16, 17.4M parameters beside the model's 61.6M. The 8×8 core is left out. It is the largest part and runs three times, and a 32 px map is mostly fine detail.
- **Where it is added:** at the model's 32×32 and 16×16 skip connections, and to the output of the core.
- **Training:** the model's own objective, with half of the captions left empty, as in the paper. A net trained on Regular also loads on Turbo.

## The maps

Every map is made from a finished sprite. Each kind has its own net.

| Map | Made with | What it shows |
|---|---|---|
| `edge` | computed | the outline, clear colour borders, and the filled shape |
| `scribble` | computed | the outline and longer inner lines. In training, they are shifted by about a pixel and have gaps. **In the test and in the drawing command they are clean** |
| `depth` | [Depth Anything V2](https://arxiv.org/abs/2406.09414) Small | what is near and far |
| `segmentation` | [SAM 2](https://arxiv.org/abs/2408.00714), small | which pixels belong together, in random colours and without names |
| `pose` | [ViTPose++](https://arxiv.org/abs/2212.04246) large, or your own marks | a stick figure of 15 joints |

**Enlarge sprites smoothly before you show them to these models.** With hard pixels, the depth map was often a plain ramp from top to bottom, and SAM found few parts.

The maps aren't always right. On mixed sprites, one viewer (an AI assistant) called about 56 of 60 depth maps and about 50 of 60 segmentation maps usable. For pose it was 96 of 120 standing, moving and sitting characters; robes and unusual bodies fail most.

## Results

The comparison is with the free [retexture guide](../factorized-diffusion/README.md#retexture), which only holds the sprite's filled shape. The base model draws a subject, its map is taken from that drawing, and the prompt asks for the same subject in another material. All methods get the same prompts and the same starting noise.

**Turbo 20-step**, 28 subjects, 8 materials, 4 seeds:

| Net (strength) | Follows the map: guide | Follows the map: net | Success: guide | Success: net | Verdict |
|---|---:|---:|---:|---:|---|
| **Edge** (0.6) | 0.68 | **0.83, 0.83** | 77.0% | 76.3%, 76.8% | follows better, no clear cost |
| **Depth** (0.6) | 0.81 | **0.89, 0.89** | 77.0% | 79.1%, 78.7% | follows better, no clear cost |
| **Segmentation** (1.2) | 0.92 | 0.94, 0.94 | 77.0% | 79.0%, 78.0% | follows slightly better, no clear cost |
| **Scribble** (1.2) | 0.91 | 0.94, 0.94 | 77.0% | 67.6%, 65.4% | not better |

**Regular, 30 steps**, the same requests with 1 seed:

| Net (strength) | Follows the map: guide | Follows the map: net | Success: guide | Success: net | Verdict |
|---|---:|---:|---:|---:|---|
| **Edge** (0.6) | 0.68 | **0.80, 0.80** | 82.1% | 80.4%, 82.1% | follows better, no clear cost |
| **Depth** (0.6) | 0.87 | **0.90, 0.90** | 82.1% | 86.2%, 84.8% | follows better, no clear cost |
| **Segmentation** (1.2) | 0.93 | 0.93, 0.94 | 82.1% | 83.5%, 82.6% | follows slightly better, no clear cost |
| **Scribble** (1.2) | 0.90 | 0.90, 0.90 | 82.1% | 70.1%, 67.9% | not better |

Each net was trained twice, so it has two numbers. The plain prompt with this noise succeeds 3.9% of the time on Turbo and 6.2% on Regular, mostly because the sprite changes shape.

Differences from the guide on Turbo, with 95% intervals over the subjects:

| Net | Follows the map | Success, in points |
|---|---:|---:|
| Edge | +0.143 (0.129 to 0.157), +0.141 (0.127 to 0.154) | -0.7 (-3.0 to +2.0), -0.2 (-2.5 to +2.2) |
| Depth | +0.082 (0.067 to 0.097), +0.077 (0.062 to 0.092) | +2.1 (-0.2 to +4.8), +1.7 (-0.2 to +3.7) |
| Segmentation | +0.020 (0.014 to 0.025), +0.017 (0.012 to 0.021) | +2.0 (-0.6 to +4.7), +1.0 (-1.7 to +3.9) |
| Scribble | +0.026 (0.019 to 0.032), +0.025 (0.019 to 0.032) | -9.4 (-14.8 to -4.5), -11.6 (-17.5 to -6.5) |

Differences from the guide on Regular:

| Net | Follows the map | Success, in points |
|---|---:|---:|
| Edge | +0.114 (0.100 to 0.127), +0.116 (0.101 to 0.130) | -1.8 (-5.4 to +1.8), 0.0 (-4.0 to +4.0) |
| Depth | +0.034 (0.024 to 0.044), +0.030 (0.021 to 0.040) | +4.0 (+0.9 to +7.1), +2.7 (-0.9 to +6.2) |
| Segmentation | +0.005 (0.002 to 0.009), +0.012 (0.007 to 0.018) | +1.3 (-2.7 to +4.9), +0.4 (-4.0 to +4.5) |
| Scribble | +0.008 (0.002 to 0.015), +0.010 (0.002 to 0.017) | -12.1 (-21.4 to -3.6), -14.3 (-22.8 to -6.2) |

- **Edge** keeps inner lines, such as pockets and sails, which the guide never sees. A better map score was expected.
- **Depth:** more than half of the gain needs no training. The guide with the sprite's edge colours kept scores 0.86 on Turbo and 0.89 on Regular.
- **Segmentation's gain is very small**, 0.02 at most. Much of what is scored is the outline, which the guide already holds.
- **Scribble** fails on the shape: on Turbo only 85% and 83% of its drawings have a filled shape that overlaps the source's by more than 0.9, against 100% for the guide. With [one pixel of tolerance](#with-one-pixel-of-tolerance) on the outline, that loss is gone. The maps in this test were clean, so loose lines in the map aren't the cause. Training on shifted lines might be, but we didn't test that. Hand-drawn scribbles weren't tested.

**Strength** was chosen on other subjects, from 0.6, 0.8, 1.0 and 1.2. More strength made the edge net follow its lines more closely (0.78 at 0.6, 0.89 at 1.2) and the prompt less (success 77%, then 67%). On those subjects the guide's success was 85%, clearly above the edge net's at every strength, so its cost may not be zero everywhere. 0.6 was the lowest strength tried, and lower might be better.

### With one pixel of tolerance

At 32×32, a line that is one pixel off often looks just as good. So we scored the same drawings again and let the outline and the edge lines be a pixel off. **We added this after we knew the strict results above**, but fixed the definition and the cut-off before computing it.

| Success (right material, right subject, right shape) | Guide | Net, strict | Net, tolerant | Tolerant: net minus guide, in points | Verdict, tolerant |
|---|---:|---:|---:|---:|---|
| Edge, Turbo | 77.0% | 76.3%, 76.8% | 76.3%, 76.7% | -0.7 (-3.0 to +2.0), -0.3 (-2.6 to +2.2) | follows better, no clear cost |
| Depth, Turbo | 77.0% | 79.1%, 78.7% | 79.0%, 78.7% | +2.0 (-0.3 to +4.8), +1.7 (-0.2 to +3.7) | follows better, no clear cost |
| Segmentation, Turbo | 77.0% | 79.0%, 78.0% | 79.0%, 77.9% | +2.0 (-0.6 to +4.7), +0.9 (-1.8 to +3.9) | follows slightly better, no clear cost |
| **Scribble, Turbo** | 77.0% | 67.6%, 65.4% | **77.1%, 75.7%** | +0.1 (-2.6 to +2.9), -1.3 (-3.8 to +1.1) | **follows slightly better, no clear cost** |
| **Scribble, Regular** | 82.1% | 70.1%, 67.9% | **81.7%, 80.8%** | -0.4 (-4.9 to +4.0), -1.3 (-5.4 to +2.7) | **follows slightly better, no clear cost** |

The guide scores the same either way. On Regular, nothing changes for the success of edge, depth and segmentation.

Tolerant differences from the guide on Regular:

| Net | Follows the map | Success, in points | Verdict, tolerant |
|---|---:|---:|---|
| Edge | +0.010 (0.006 to 0.015), +0.012 (0.007 to 0.017) | -1.8 (-5.4 to +1.8), 0.0 (-4.0 to +4.0) | follows better, no clear cost |
| Depth | +0.034 (0.024 to 0.044), +0.030 (0.021 to 0.040) | +4.0 (+0.9 to +7.1), +2.7 (-0.9 to +6.2) | follows better, no clear cost |
| Segmentation | +0.005 (0.002 to 0.009), +0.012 (0.007 to 0.018) | +1.3 (-2.7 to +4.9), +0.4 (-4.0 to +4.5) | follows slightly better, no clear cost |
| Scribble | +0.008 (0.002 to 0.015), +0.010 (0.002 to 0.017) | -0.4 (-4.9 to +4.0), -1.3 (-5.4 to +2.7) | follows slightly better, no clear cost |

- **Only scribble's verdict changes**, on both models. Its success rises to about the guide's once the outline may be a pixel off.
- **The outline score** is the F1 of the two outlines. A pixel counts if the other outline has one within a pixel, diagonals included. It must be above 0.9. Only the tolerant rule uses it: the strict rule asks that the filled shapes overlap by more than 0.9 (intersection over union).
- **It isn't easy to pass:** another subject's source passes 0.4% of the time on Turbo and 0.3% on Regular. The plain prompt's whole success rises from 3.9% to 16.4% on Turbo, and from 6.2% to 16.1% on Regular.
- **For edge lines, the strict score tells more.** With a pixel of tolerance the guide, which never sees the inner lines, already scores 0.95, and the edge nets 0.97 on Turbo and 0.96 on Regular. The lead is still clear, +0.014 and +0.015 on Turbo and +0.010 and +0.012 on Regular, but about a tenth of the strict one.

### How it was judged

By automatic checks. These are the strict ones; the section above says what the tolerant ones change. The rule was fixed before the test: a net is *better* only if both scores are clearly higher in both trainings, and *follows better at no clear cost* if the map score is clearly higher and success isn't clearly lower.

- **Follows the map:** edge lines on the same pixel, scribble lines and segmentation borders within 1 pixel (F1), or the correlation between the two depth maps.
- **Success:** the [retexture check](../factorized-diffusion/README.md#success-criteria): SigLIP picks the right material of 8 and the right subject of 28, and the filled shapes overlap by more than 0.9 (intersection over union).
- Depth and segmentation are scored by the models that made their maps, so shared mistakes don't show.
- The maps come from sprites that Solstice drew. Other art wasn't tested.

### Check the numbers

```sh
# the tables above, and those of rough art, inpaint, palette, another view and two nets below, with every interval, from our scores (seconds, on a CPU)
python research/controlnet/evaluate_controlnet.py table
python research/controlnet/evaluate_inputs.py table inpaint
python research/controlnet/evaluate_inputs.py table palette
python research/controlnet/evaluate_views.py table            # another view
python research/controlnet/evaluate_gamedev.py table rough    # rough art
python research/controlnet/evaluate_multi.py table            # two nets

# score our drawings again: first Turbo, then Regular
python research/controlnet/evaluate_controlnet.py score --kind edge
python research/controlnet/evaluate_controlnet.py score --kind edge --drawings research/controlnet/drawings/regular

# run the same test on nets you trained
python research/controlnet/evaluate_controlnet.py draw --control runs/edge/control.safetensors --strength 0.6 --out my-test/turbo
python research/controlnet/evaluate_controlnet.py score --kind edge --drawings my-test/turbo --out my-test.npz
```

[`scores.npz`](scores.npz) has every score behind the tables, strict and tolerant. [`scores-inputs.npz`](scores-inputs.npz) has those of inpaint and palette, on Turbo, on Regular and from the choice of the strength; their drawings aren't included. [`scores-rough.npz`](scores-rough.npz) has those of rough art, also without the drawings. [`drawings/`](drawings) has all drawings on Regular, and the first of the four seeds on Turbo. On an RTX A6000, scoring these drawings again with this script gave exactly the scores in the file.

The source sprites, the plain prompt and the guide can be redrawn from the public weights. So can one of the two trainings of each net: `edge-2`, `depth-1`, `segmentation-1` and `scribble-1` are [the published files](https://huggingface.co/ThalisAI/solstice-62m-controlnet). The other training's drawings can be scored again but not redrawn. A redraw isn't identical to the last bit: in ours, under 0.4% of the pixels changed by more than 8 of 255 levels.

**Looked at, but not scored:** [pose](#pose). A score needs poses marked by hand. For edge, depth, segmentation and scribble, the strengths other than the chosen one have no published scores.

## Use the trained nets

```sh
hf download ThalisAI/solstice-62m-controlnet --local-dir controlnet

# one sprite, at the recommended strength
python generate.py --control controlnet/edge.safetensors --control-image sprite.png \
    --prompt "snake made of autumn leaves, side view" --output snake.png

# a sheet of four seeds, next to the map, the plain prompt and the free guide
python research/controlnet/draw_controlnet.py --control controlnet/edge.safetensors --strength 0.6 \
    --source sprite.png --prompt "snake made of autumn leaves, side view" --out snake-sheet.png
```

The source is a 32×32 PNG with a transparent background, and both make the map from it. They draw the same pixels for the same seed. In the second command, use strength 0.6 for edge and depth, 1.2 for segmentation and scribble, and 1.0 for pose.

## Pose

![Five characters, their stick figures, and a skeleton and a goblin drawn in the same poses](pose.png)

*Top to bottom: the source sprite, its stick figure, and two new characters. The prompts are "skeleton" and "green goblin in a brown tunic", each with the view. Turbo 20-step, strength 1.0.*

**Most poses carry over.** The punch, the sitting pose and the run come through in both characters. Both kicks came out lower than the ninja's, and the goblin didn't raise its arms like the knight. This is what we saw on sheets, not a score.

## Rough art

![Twelve placeholders in flat colours, and the finished sprites that SDEdit and the rough net made from them](rough.png)

*Top to bottom: the placeholder, [SDEdit](../sdedit/README.md), and this net. The prompts name the colours, such as "blue shield with a gold cross, front view" and "gold key, side view". Turbo 20-step, strength 1.2, the first seed. Every second subject of the test, in its usual colours. The net keeps the shield's flat top and the key's two teeth. Its fish keeps only the upper half of the white stripe, with a few white spots elsewhere. SDEdit's fish has several white stripes instead of one.*

This net gets a flat, blocky placeholder and draws a finished sprite with the same layout. **Draw the rough shape in flat colours, and name those colours in the prompt.**

```sh
# one sprite
python generate.py --control controlnet/rough.safetensors --control-image placeholder.png \
    --prompt "blue shield with a gold cross, front view" --output shield.png

# a sheet of four seeds, next to the plain prompt and SDEdit
python research/controlnet/draw_controlnet.py --control controlnet/rough.safetensors --strength 1.2 \
    --source placeholder.png --prompt "blue shield with a gold cross, front view" --out shield-sheet.png
```

- **The placeholder:** a 32×32 PNG with a transparent background, in a few flat colours, without an outline or shading. [The one for the shield](https://huggingface.co/ThalisAI/solstice-62m-controlnet/blob/main/images/rough-placeholder.png) is on Hugging Face.
- **Map, 4 channels:** the placeholder's colours and its filled shape.
- **Training:** a new placeholder from the sprite at every step. The dark outline goes, and the rest is cut into flat parts by colour or by SAM region. Each part is painted as it is (40%), as a rectangle or oval (40%), or in square blocks (20%), and moved by up to a pixel, with its colour a little off. A tenth of the captions are empty, not half.
- **Held-out loss:** 0.1019 before training, 0.0854 and 0.0863 after it in the two trainings. The first is the published file.

### Is it better than SDEdit?

**Not overall. It looks finished more often, and SDEdit keeps the colours better.** SDEdit is the free method here: it starts from the placeholder instead of pure noise, with no extra file.

24 subjects, each drawn by hand from a few rectangles, ovals and polygons. Each comes in its usual colours and in ones nobody would guess, and each as it is and squashed: 96 requests. **The prompts name the colours.**

**Turbo 20-step,** 4 seeds:

| Method | Layout kept | Colours kept | Looks finished | Success | Success without colours in the prompt |
|---|---:|---:|---:|---:|---:|
| **Net, first training (published)** | 92.7% | 42.7% | 74.5% | 25.5% | 7.8% |
| Net, second training | 90.4% | 41.7% | 73.2% | 24.2% | 6.5% |
| SDEdit | 97.7% | 71.6% | 52.1% | 34.6% | 26.3% |
| SDEdit with the Doodle LoRA | 94.3% | 57.6% | 65.1% | 30.7% | 25.0% |
| The prompt alone | 46.4% | 27.9% | 75.0% | 8.6% | 1.8% |

**Regular,** 1 seed:

| Method | Layout kept | Colours kept | Looks finished | Success | Success without colours in the prompt |
|---|---:|---:|---:|---:|---:|
| **Net, first training (published)** | 87.5% | 37.5% | 80.2% | 21.9% | 4.2% |
| Net, second training | 85.4% | 38.5% | 81.2% | 26.0% | 7.3% |
| SDEdit | 95.8% | 66.7% | 66.7% | 37.5% | 24.0% |
| SDEdit with the Doodle LoRA | 100.0% | 74.0% | 36.5% | 27.1% | 22.9% |
| The prompt alone | 49.0% | 31.2% | 79.2% | 13.5% | 2.1% |

- **Layout kept:** the filled shapes overlap by at least 0.68 (intersection over union).
- **Colours kept:** the mean colours of 4×4 blocks differ by at most 0.110 in OKLab, dark lines left out.
- **Looks finished:** at least 42% of the neighbouring pixels differ clearly, and at least 80% of the outline is dark. This measures contrast and an outline, not beauty.
- **Success:** all three, and SigLIP picks the right subject of 24. The subject was right in at least 99% of every method's drawings with colours named.
- **Where the limits come from:** 90% of real held-out sprites reach each of them, compared with their own placeholders. All of "kept" together is reached by 82% of those sprites, and so is "finished".

Differences of the published net from SDEdit with the colours named, in points, with 95% intervals over the subjects:

| | Layout | Colours | Finished | Success |
|---|---:|---:|---:|---:|
| Turbo | -4.9 (-10.2 to -1.0) | -28.9 (-37.2 to -21.1) | +22.4 (+14.6 to +30.5) | -9.1 (-16.9 to -1.6) |
| Regular | -8.3 (-16.7 to -1.0) | -29.2 (-42.7 to -14.6) | +13.5 (+4.2 to +24.0) | -15.6 (-26.0 to -5.2) |

**The colours in the prompt were added later.** The test was planned with prompts that name only the subject, such as "treasure chest, front view". The rule written before it wasn't met: on both models, the net was not better than SDEdit or the Doodle LoRA. It mostly kept the layout (96.4% on Turbo) but picked its own colours (10.7% kept). After seeing that, we named the colours and ran the same placeholders, seeds, settings and rule again. Every method succeeded more often with it, on both models, and the net gained the most. It still isn't better than either of the two by that rule.

Against the prompt alone, the net is *better* on Turbo with both kinds of prompt. On Regular it is *not better* with the plain prompts, and *keeps the placeholder better, no clear cost* with the colours named.

### Simplified real sprites

217 held-out sprites, turned into placeholders by the training's own code, which favours the net. The prompts are their own captions, which already name colours. Success here means that SigLIP picks the right caption of 16. One drawing each:

**Turbo 20-step:**

| Method | Layout kept | Colours kept | Looks finished | Success |
|---|---:|---:|---:|---:|
| **Net, first training (published)** | 95.9% | 70.5% | 84.3% | 56.2% |
| Net, second training | 94.5% | 69.6% | 83.9% | 55.3% |
| SDEdit | 98.2% | 73.3% | 71.4% | 48.8% |
| SDEdit with the Doodle LoRA | 98.6% | 67.3% | 78.8% | 48.8% |
| The prompt alone | 60.8% | 42.9% | 84.3% | 24.0% |

**Regular:**

| Method | Layout kept | Colours kept | Looks finished | Success |
|---|---:|---:|---:|---:|
| **Net, first training (published)** | 93.1% | 65.4% | 84.3% | 48.8% |
| Net, second training | 92.6% | 63.6% | 87.6% | 51.2% |
| SDEdit | 98.6% | 69.1% | 72.8% | 49.8% |
| SDEdit with the Doodle LoRA | 100.0% | 76.0% | 71.0% | 51.6% |
| The prompt alone | 60.8% | 46.5% | 86.6% | 30.4% |

- **On Turbo it succeeds more often than SDEdit,** by 7.4 points (+0.9 to +13.8) and 6.5 (0.0 to +12.9) in the two trainings. The second interval touches zero, so by our rule it isn't better. It is better than the Doodle LoRA.
- **On Regular there is no clear difference in success** to either of them.

### What else we saw

- **Small parts change or disappear.** On our sheets, the purple fish's narrow mint stripe spread over much of its body, the wizard with the orange beard got a mostly pale one, and a light grey mast turned dark on Turbo.
- **The strength was chosen on 10 other subjects.** 1.2 was the highest of the four we tried, and 0.8 was nearly as good there. Higher ones weren't tried.
- **One author made all the hand-drawn placeholders,** an AI assistant. Placeholders by other people weren't tested.

**The rule,** fixed before the test: *better* if success is clearly higher in both trainings. *Keeps the placeholder better, no clear cost* if layout and colours together are clearly kept more often, and neither the subject nor "finished" is clearly worse. Otherwise *not better*.

The test is [`evaluate_gamedev.py`](evaluate_gamedev.py), and its placeholders and prompts are in [`placeholders.py`](placeholders.py). `table rough` prints these numbers, every interval and the choice of the settings from [our scores](#check-the-numbers). The held-out sprites aren't included.

## Inpaint

![Seven sprites, the area erased from each, and the same sprites with something new in that area](inpaint.png)

*The source, what the net gets (the erased area in magenta) and the new sprite, on Turbo 20-step at strength 0.6. Prompts and the one seed were fixed before drawing.*

This net gets the sprite with an area erased, and the area. You describe the whole new sprite, and it fills the area.

```sh
python generate.py --prompt "knight in silver armour, front view" --output knight.png

# one sprite
python generate.py --control controlnet/inpaint.safetensors --control-image knight.png --control-box 0 0 32 13 \
    --prompt "knight in silver armour wearing a golden crown, front view" --output crown.png

# a sheet of four seeds, next to the plain prompt and the same drawing without the net
python research/controlnet/draw_controlnet.py --control controlnet/inpaint.safetensors --strength 0.6 \
    --source knight.png --box 0 0 32 13 --prompt "knight in silver armour wearing a golden crown, front view" --out crown-sheet.png
```

- **Map, 5 channels:** the sprite's colours and opacity with the area erased, and the area itself.
- **Drawing:** the pixels outside the area are put back into the model's estimate at every step, and at the end.
- **Training:** new areas at every step: one to three neighbouring SAM regions (40%), a box (30%), everything on one side of a line (20%) or the whole canvas (10%). Parts are erased as a box with 1 to 4 pixels of room, so that their old outline doesn't show. A tenth of the captions are empty, not half.
- **Held-out loss:** 0.1019 before training, 0.0572 and 0.0582 after it in the two trainings. The first is the published file.

### Does it fill the area better than the free method?

**On Turbo it joins the new part more smoothly, and gets the new item right about as often.** It isn't better at following the prompt. The free method is the redraw that our [DiffEdit page](../diffedit/README.md) and the ComfyUI Inpaint node use: no extra file, but 77 model steps against 20 (each of the net's steps also runs the net).

We gave 14 characters a new hat or a new item in the hand: 224 requests, 4 seeds each, Turbo 20-step, strength 0.6.

| Method | Success | Join, lower is smoother |
|---|---:|---:|
| **Net, first training (published)** | 89.2% | **48.4** |
| Net, second training | 89.1% | 48.9 |
| Free method | 88.7% | 50.7 |
| The kept pixels put back at every step, no net | 84.9% | 52.4 |
| The prompt alone, a whole new sprite | 93.5% | - |
| The source sprite, at the same place | - | 43.1 |

- **Success:** SigLIP picks the new item out of 8 and the right character out of 14.
- **Join:** the mean step in colour and opacity across the border of the area, from 0 to 255.
- **Against the free method,** with 95% intervals over the characters: join -2.3 (-4.0 to -0.7) and -1.7 (-3.5 to -0.1) in the two trainings, success +0.4 points (-1.0 to +2.1) and +0.3 (-1.5 to +2.2).
- **The gain is in headwear:** join -4.2 (-7.5 to -1.1) and -3.8 (-7.1 to -0.7). For held items there is no clear difference.
- **Put the kept pixels back.** Without that, the net alone keeps only about 78% of them. All our tools do it.
- The strength was chosen on 8 other characters. 0.6 to 1.2 were nearly equal there; higher ones joined more smoothly.

**On Regular there is no clear gain.** The same 224 requests, one seed, strength 0.6:

| Method | Success | Join, lower is smoother |
|---|---:|---:|
| Net, first training (published) | 94.2% | 47.9 |
| Net, second training | 93.8% | 48.2 |
| Free method | 91.1% | 49.1 |
| The kept pixels put back at every step, no net | 93.8% | 50.1 |
| The prompt alone, a whole new sprite | 93.8% | - |
| The source sprite, at the same place | - | 43.5 |

Against the free method: success +3.1 points (0.0 to +6.7) and +2.7 (0.0 to +5.8), join -1.2 (-3.7 to +1.1) and -0.9 (-2.9 to +1.1). Putting the kept pixels back without a net did about as well.

The test is [`evaluate_inputs.py`](evaluate_inputs.py). `table inpaint` prints these numbers from [our scores](#check-the-numbers).

## Palette

![Seven palettes, seven plain sprites, the same with the palette net, and the same with the palette lock](palette.png)

*From top to bottom: the palette, the plain prompt, the palette net, and the [palette lock](../../docs/usage.md#palette-lock). Turbo 20-step, strength 1.2, one seed, subjects and palettes fixed before drawing. The house gets bluer and the chest redder, but the dragon doesn't turn green, the knight keeps his red cape and the ship hardly changes.*

**This one didn't work well.** It moves the colours a little towards the palette, clearly less than naming them in the prompt does. For exact colours, `--palette` needs no extra file.

36 subjects in 8 palettes, 4 seeds each, Turbo 20-step, with 95% intervals over the subjects:

| Method | Distance to the palette, lower is closer | Right subject |
|---|---:|---:|
| The plain prompt | 0.105 (0.102 to 0.108) | 99.7% |
| **Net, first training (published)** | 0.094 (0.092 to 0.097) | 99.2% |
| Net, second training | 0.095 (0.092 to 0.098) | 99.5% |
| The colours named in the prompt | 0.075 (0.074 to 0.077) | 98.4% |
| The palette lock | 0.000 | 98.7% |

- **Distance:** from each opaque pixel to the nearest palette colour in OKLab, averaged.
- **Map, 125 channels:** a 5×5×5 grid of colour space, the same at every pixel. Each colour is spread over the 8 grid points around it, so the order of the colours doesn't matter.
- **Training:** the palette is 4 to 16 of the sprite's own colours, found by k-means. The held-out loss hardly moved: 0.1019 before, 0.1017 after, in both trainings.
- **Regular, one seed:** the same picture. Distance 0.100 and 0.099 with the two nets, 0.075 with the colours named, 0.105 with the plain prompt.
- **Strength:** 1.2 was the closest of 0.6 to 1.2 on 12 other subjects.
- `evaluate_inputs.py table palette` prints these numbers from [our scores](#check-the-numbers).

```sh
python generate.py --control controlnet/palette.safetensors --control-colours "#0b1d3a,#1f4e8c,#4f9bd9,#a9dcf5,#ffffff" \
    --prompt "house, front view" --output house.png
```

## Another view

![Twelve fronts, and the same characters asked for from behind, from the side and in three-quarter view, with three methods](views.png)

*From top to bottom: the front that each method gets, the prompt alone, [reference attention](../reference-attention/README.md), and this net. Asked for: back (columns 1 to 4), side (5 to 8) and three-quarter (9 to 12). Turbo 20-step, strength 0.8. The columns were drawn at random before looking. The net keeps the pirate's sword, but also copies most of the pirate's front pose, leaves a slit for the eyes on the back of the ninja's head, and turns the goblin's loincloth red.*

Can a net draw a character you already have from another side? **By eye, rarely better than the prompt alone, though for a few characters it works well.** Above, it keeps the princess's brown hair, where the prompt alone makes her blonde. But the bear, the skeleton and the woman in red gain little or nothing, and the ninja and the goblin get worse. The scores show a gain in colour for sprites that Solstice didn't draw, and a loss for its own. For a character that Solstice drew, keep the seed and change only the view's words. We didn't release the trained net. `generate.py` and the ComfyUI nodes can't load one; `draw_controlnet.py` can.

### How this one works

Another view doesn't line up with the drawing, so adding it to the input like a map is a poor fit. This branch looks at it instead.

- **The reference sprite goes through the branch's own layers, clean.** In each of the four blocks at 16×16, every position of the drawing attends to the drawing and to the reference, as in [reference attention](../reference-attention/README.md). One learned vector tells the two apart.
- **The rest is the same:** 17.4M parameters, and zero convolutions, so an untrained net changes nothing.
- **Training:** pairs of sprites of one character in one outfit, each from another side. Half of the captions are cut down to the view ("back view, facing away"). Then only the reference can tell who it is. A tenth are empty.
- **Held-out loss:** 0.1475 before training, 0.1081 and 0.1073 after it in the two trainings.

### Does it carry the character over?

Every method gets a front and the same prompt and noise, and draws a back, a side or a three-quarter view. None of the 50 characters was in the training.

- **36 given characters:** the front is a sprite that Solstice didn't draw, and we also have the real other view. 177 requests.
- **14 drawn characters:** the base model drew the front, four of each. The prompt alone then starts from that front's own noise, which makes it a strong free method. 168 requests.

**Turbo 20-step,** strength 0.8, 4 drawings of each given request and 1 of each drawn one. Each character counts the same:

| Method | Colour distance, given | Right view, given | Colour distance, drawn | Right view, drawn |
|---|---:|---:|---:|---:|
| The prompt alone | 0.0214 | 63.9% | 0.0063 | 73.8% |
| Reference attention | 0.0206 | 46.6% | **0.0056** | 32.7% |
| Net, first training | **0.0159** | 68.2% | 0.0111 | 66.1% |
| Net, second training | 0.0161 | 69.5% | 0.0118 | 63.1% |
| The real other view | 0.0076 | 73.6% | - | - |

**Regular,** the same requests, 1 drawing each:

| Method | Colour distance, given | Right view, given | Colour distance, drawn | Right view, drawn |
|---|---:|---:|---:|---:|
| The prompt alone | 0.0216 | 63.0% | 0.0071 | 67.9% |
| Reference attention | 0.0213 | 48.3% | **0.0069** | 33.9% |
| Net, first training | **0.0178** | 69.0% | 0.0127 | 64.3% |
| Net, second training | 0.0179 | 76.1% | 0.0130 | 66.7% |
| The real other view | 0.0076 | 73.6% | - | - |

**The verdict, by the rule fixed before the test, is over all 50 characters:**

| | Against the prompt alone | Against reference attention |
|---|---|---|
| Turbo | colours closer, no clear cost | not better |
| Regular | not better | not better |

The two kinds of character pull in opposite directions. Differences on Turbo, with 95% intervals over the characters:

| Net minus | Colour distance, given | Right view in points, given | Colour distance, drawn | Right view in points, drawn |
|---|---:|---:|---:|---:|
| the prompt alone, first training | -0.0055 (-0.0082 to -0.0034) | +4.4 (+0.3 to +8.4) | +0.0048 (+0.0035 to +0.0060) | -7.7 (-18.5 to +1.2) |
| the prompt alone, second training | -0.0053 (-0.0080 to -0.0032) | +5.6 (+1.4 to +9.8) | +0.0056 (+0.0042 to +0.0070) | -10.7 (-21.4 to -0.6) |
| reference attention, first training | -0.0047 (-0.0077 to -0.0025) | +21.6 (+15.2 to +28.8) | +0.0055 (+0.0044 to +0.0066) | +33.3 (+23.8 to +43.5) |
| reference attention, second training | -0.0045 (-0.0074 to -0.0023) | +22.8 (+16.0 to +30.1) | +0.0063 (+0.0051 to +0.0076) | +30.4 (+22.0 to +39.3) |

- **Given characters: clearly better on Turbo,** against both free methods. On Regular the colours are clearly closer too, but only the second training clearly gets the view right more often than the prompt alone.
- **Drawn characters: clearly worse colours** on both models, about twice the distance of the free methods. On Turbo the second training also gets the view wrong more often than the prompt alone.
- **Reference attention often keeps the front's face,** even on a back. That is why its view is right so rarely, for both kinds of character.
- **Still far from the real view:** on Turbo, 26% of the net's drawings of given characters have both the right view and colours as close as most real pairs. For the prompt alone it is 9%, and for the real views 66%.
- **It leans towards the front's pose:** on Turbo its outline overlaps the front's by 0.69 for given characters, against 0.64 for the prompt alone and 0.70 for the real views. For drawn ones it is 0.85 against 0.79.
- **With only the view as the prompt,** the net's colours are further off: 0.026 and 0.025 for given characters on Turbo. Reference attention gets 0.051. So describe the character as well.
- **Is the attention needed?** One net of the plain kind, with the reference added to its input (`view-map`), came close: 0.0171 and 69.0% for given characters on Turbo, 0.0123 and 70.2% for drawn ones. The attention helps most when the prompt names only the view: 0.026 against 0.034. That is one training, not a proof.
- **The strength** was chosen on other characters. 0.6, 0.8 and 1.0 were nearly equal there, and at 1.2 the view was clearly less often right.

**How it was judged**

- **Colour distance:** the mean OKLab distance from each opaque pixel to the nearest colour of the other sprite, in both directions. Lower is closer. It sees which colours there are, not where they are.
- **Right view:** a small network, [`view_judge.py`](view_judge.py), says which of 8 sides it sees. It agreed with the captions of 80% of other held-out sprites, and of 74% of the real views in this test. So small differences mean little.
- **The rule:** *better* if the colours are clearly closer and the view is clearly more often right, in both trainings. *Colours closer, no clear cost* if the view is at least not clearly less often right. Otherwise *not better*.
- **What the scores miss:** wrong hair, missing ears and details in the wrong place. Some prompts for given characters said little about who it was, which makes the prompt alone look worse there.

`python research/controlnet/evaluate_views.py table` prints all of this with every interval, also by view, from [`scores-views.npz`](scores-views.npz). The drawings of the given characters and the judge's weights aren't included.

### Train one

```sh
# groups.json: {"knight-front.png": ["knight", "front"], "knight-back.png": ["knight", "back"], ...}
# held.txt: sprites to hold out, one name a line, always whole groups
python research/controlnet/train_controlnet.py --kind view --maps groups.json --held-ids held.txt --data my-sprites \
    --steps 5000 --eval-every 1000 --schedule cosine --out runs/view

python research/controlnet/draw_controlnet.py --control runs/view/control.safetensors --strength 0.8 --source knight.png \
    --source-prompt "knight in silver armour, front view" --prompt "knight in silver armour, back view, facing away" --out back.png
```

End each caption with its view, such as "side view, facing right".

## Two nets at once

**Two nets that control different things work together, without training anything.** Give each its own map and its usual strength, and their features add up. In our test on Turbo, five of the seven pairs got both things right more often than either net alone. The other two didn't: depth with segmentation, and a new body under the same head. On Regular we tried three pairs, and the gain wasn't clear for any of them.

![Fourteen sprites: the source, its two maps, and what the first net, the second net and both together drew](multi.png)

*Two requests for each pair, a third and two thirds down its list, with the first seed, chosen before drawing. Turbo 20-step with Solstice Prism 60M, each net at its usual strength. The ninja in the first row takes the new pose, and the key keeps its exact outline. Not everything works: the second viking doesn't raise his arm, the ninja's hood isn't green, the motorcycle gets blue parts that aren't in its palette, and the last bow stays brown.*

```sh
# one small render gives the lines and the colours
python generate.py --control controlnet/edge.safetensors --control-image render.png \
    --control controlnet/rough.safetensors --control-image render.png \
    --prompt "small house with cream walls, a red roof and a brown door, three-quarter view" --output house.png
```

- **Name only what this view shows.** This house has a door on the side that the render shows.
- **Each `--control` starts a new net.** The options after it, such as `--control-strength`, belong to that net.
- **`--control-start` and `--control-end`** limit a net to part of the drawing: 0 is pure noise, 1 the finished sprite. We tried stopping one net halfway. It was the best setting for one pair while tuning, and no better than the plain sum in the test.
- **One net draws the same pixels as before.** More nets take more time, one extra branch for each.
- **In ComfyUI,** chain two [Pixel Art ControlNet](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#pixel-art-controlnet) nodes (GitHub version).

### Which pairs help?

**Turbo 20-step.** Success means the right subject and both maps kept. The last two columns are the differences in points, with 95% intervals over the subjects.

| Nets | For | First alone | Second alone | Both | Both minus first | Both minus second |
|---|---|---:|---:|---:|---:|---:|
| **inpaint + pose** | Keep a character's head, redraw the body in a new pose | 22% | 54% | **52%** | +30 (+19 to +41) | -2 (-10 to +8) |
| **inpaint + pose** | New headwear for a posed character | 47% | 54% | **60%** | +12 (+4 to +21) | +5 (+1 to +9) |
| **edge + rough** | The lines of a sprite and its flat colours | 33% | 0% | **42%** | +9 (+2 to +16) | +42 (+33 to +50) |
| **pose + rough** | A placeholder and a stick figure | 35% | 30% | **56%** | +21 (+15 to +26) | +26 (+16 to +35) |
| **depth + segmentation** | The same object in another material | 35% | 37% | **38%** | +3 (-4 to +9) | +1 (-4 to +6) |
| **scribble + palette** | A scribble and a palette | 41% | 2% | **47%** | +6 (+1 to +12) | +46 (+36 to +54) |
| **edge + palette** | A filled outline and a palette | 55% | 3% | **68%** | +12 (+8 to +17) | +65 (+58 to +71) |

- **Edge or scribble with palette, edge with rough, pose with rough:** one net places the shape, the other the colours. With pose and rough, a sprite can come out paler than with either net alone, like the ninja in the picture. That isn't the rule: over the whole pair, the range from dark to bright stays the same.
- **New headwear on a posed character:** a small gain. Most hats already come out right with one net.
- **A new body under the same head:** the pose net does the work. In this test every method puts the kept pixels back, so the pose net alone keeps the head too, and the inpaint net adds nothing we could measure. `generate.py` still needs the inpaint net for this, since that is what takes the mask.
- **Depth with segmentation:** no clear gain. Both maps describe the same shape, and one of them is enough.
- **Naming the colours is still better than the palette net with a filled outline:** the edge net alone, with the colours in the prompt, succeeds in 85% of the drawings, and edge with palette in 68% (-17, -22 to -12). With a scribble the two are about equal (47% each).

**Regular,** three of the pairs, 1 seed, with the limits and strengths from Turbo:

| Nets | For | First alone | Second alone | Both | Both minus first | Both minus second |
|---|---|---:|---:|---:|---:|---:|
| **edge + rough** | The lines of a sprite and its flat colours | 33% | 0% | **40%** | +6 (-2 to +15) | +40 (+25 to +54) |
| **pose + rough** | A placeholder and a stick figure | 36% | 30% | **54%** | +18 (+0 to +38) | +23 (+5 to +41) |
| **inpaint + pose** | New headwear for a posed character | 47% | 52% | **56%** | +9 (-1 to +18) | +4 (+0 to +8) |

**On Regular the rates are close to Turbo's, but no pair clearly beats both nets alone.** Two of the three tests have fewer drawings than on Turbo, so the intervals are wider. The sum is again clearly better than the average and MaxFusion's rule for edge with rough. For the other two pairs there is no clear difference.

### Sum, average or something smarter?

| Nets | Sum | Average | MaxFusion's rule | Best setting while tuning | The same in the test | No net |
|---|---:|---:|---:|---|---:|---:|
| inpaint + pose (head) | 52% | 32% | 46% | 1+1, second to half | 52% | 15% | - |
| inpaint + pose (hat) | 60% | 54% | 55% | 1+1 | 60% | 23% | - |
| edge + rough | 42% | 12% | 20% | 1+1 | 42% | 0% | - |
| pose + rough | 56% | 43% | 47% | 1+0.75 | 54% | 2% | - |
| depth + segmentation | 38% | 41% | 35% | 1+0.5 | 40% | 1% | - |
| scribble + palette | 47% | 33% | 29% | 1+1 | 47% | 0% | 47% |
| edge + palette | 68% | 43% | 58% | 1+1 | 68% | 1% | 85% |

**Use the sum.** In the setting column, "1+0.75" means the first net at its usual strength and the second at three quarters of it.

- **The average,** each net at half strength, is clearly worse for five of the seven pairs. On our sheets the arms often stay down when the stick figure raises them. Depth with segmentation is the only pair where it scores higher, and not clearly (+4, -2 to +9).
- **[MaxFusion](https://arxiv.org/abs/2404.09977)** takes the mean where two nets agree and one net's features where they don't. It is never clearly better than the sum here, and clearly worse for four pairs. Ours merges only what reaches the model, while the paper also feeds the result back into the nets, so this isn't a test of the full method. [Our page on its rule](../maxfusion-variance) shows that it also ignores how strong each net is.
- **Mixing the velocities** instead of the features, as on [our MixDiffusion page](../multicontrol-velocity), needs one more model run for each net. We didn't run it on these pairs.

### Limits

- **Our own sprites as sources.** The maps come from sprites that Solstice drew, so they are clean and fit what the model can draw. Your own drawings may do worse.
- **Many drawings still miss something.** The best pair reaches 68%, the weakest 38%. Draw several seeds.
- **The scores are strict and indirect.** "Kept" means as close to the map as three quarters of that net's own drawings on the tuning subjects. They don't measure beauty.
- **Maps that contradict each other weren't tested.** All pairs here fit together, or nearly.
- **We didn't test every pair,** and no three nets together.

**The rule,** fixed before the test: *better than either alone* if the 95% interval of the difference in success is above zero against both nets. The plain sum meets it for five of the seven pairs on Turbo, and for none of the three on Regular. Strengths were chosen on other subjects than the test's.

`python research/controlnet/evaluate_multi.py table` prints these numbers and every interval from [our scores](scores-multi.npz), the choice of the settings included. The drawings aren't in the repository. The test is [`evaluate_multi.py`](evaluate_multi.py), and the other ways to combine two nets are in [`combine.py`](combine.py).

**More on combining controls,** none of it tested on sprites: [MixDiffusion](../multicontrol-velocity), [MaxFusion](../maxfusion-variance), [MIControlNet](../micontrolnet-balancing), [AnyControl](../anycontrol-visibility), [Uni-ControlNet](../uni-controlnet-spatial), [UniControl](../unicontrol-routing) and [Cocktail](../cocktail-spatial-guidance).

## All in one: one net for seven kinds of map

**Can one net of the same size do the work of seven, and does it combine two maps better than adding two nets? Nearly, and no.** It is about level with the separate nets. It follows a scribble clearly less closely, by a small step. Two maps come out about as well as with two nets added up. So we release it as an extra choice: one file of 71 MB, and two maps in one pass. The separate nets stay as they are.

![Seven sprites, the map made from each, and what the separate net and the all-in-one net drew](all-in-one.png)

*Top to bottom: the sprite, or for rough art the placeholder; its map; the separate net; the all-in-one net. The prompts are, from left to right: snake made of autumn leaves, skeleton warrior made of green emerald, hammer made of autumn leaves, tent made of green emerald, princess in a pink gown, green goblin holding a wooden bow, and gold crown with red gems. Only part of the skeleton turned green, and the hammer's head stayed stone with both. Turbo 20-step, both at their recommended strengths, the first seed. Places in the lists fixed before looking: one eighth down the first test, two eighths down the second, and so on.*

```sh
hf download ThalisAI/solstice-62m-controlnet all-in-one.safetensors --local-dir controlnet

# one map
python generate.py --control controlnet/all-in-one.safetensors --control-kind edge --control-image sprite.png \
    --prompt "snake made of autumn leaves, side view" --output snake.png

# two maps in one pass
python generate.py --control controlnet/all-in-one.safetensors --control-kind edge --control-image render.png \
    --control controlnet/all-in-one.safetensors --control-kind rough --control-image render.png \
    --prompt "small house with cream walls, a red roof and a brown door, three-quarter view" --output house.png

# a sheet, as for the other nets: FILE@KIND
python research/controlnet/draw_controlnet.py --control controlnet/all-in-one.safetensors@edge --strength 0.6 \
    --source sprite.png --prompt "snake made of autumn leaves, side view" --out snake-sheet.png
```

- **It reads** edge, scribble, depth, segmentation, pose, inpaint and rough art. Palette is left out.
- **Strength, one map:** 0.6 for edge, 0.8 for depth and inpaint, 1.0 for rough art, 1.2 for scribble, segmentation and pose.
- **Strength, two maps:** one for both, 1.0, or 1.2 if one is a pose.

### How the all-in-one net works

The design follows xinsir's [ControlNet++ (Union) for SDXL](https://github.com/xinsir6/ControlNetPlus): the separate nets' trained copy and links, with two parts in front.

- **Which maps are there:** one on/off number for each kind, through two layers, added to what the time tells every block.
- **Fusion:** each map's features are averaged over the whole picture into one vector. One transformer layer lets these vectors see each other and the drawing, and gives each map a shift for every channel, the same at all positions. Then the maps are added up, and the copy runs once.
- **Ours:** every kind has a small reader of its own, because the maps have 3, 4 or 5 channels. The on/off numbers come from the maps themselves, so a kind without a map leaves no trace.
- **Size:** 17.8M parameters.

**Fusion can't settle a conflict at one spot,** because its shift is the same everywhere. Only the layers after it can.

**Training:** 20,000 steps on Regular at batch 32, where each separate net had 5,000. AdamW at 1e-4 with cosine decay to 0.1×. Every sprite gets a first kind, each kind equally often, and then one map in all (50%), two (35%) or three (15%). Half of the captions are empty, or a tenth with inpaint or rough art. All maps of a row come from the same sprite. We trained it twice and tested the save with the lowest mean held-out loss, which was the last one both times.

**The released file is the second training, chosen by eye** on the sheets of both. The scores don't separate the two.

### Against the separate nets

The same requests, sources, maps, noise and scores as in the tests on this page. Both sides were drawn in the same run. The differences are all-in-one minus separate, with 95% intervals over the subjects. Success is in points.

**Turbo 20-step** decides:

| Map | Score | Separate | Released file | Difference, first training | Difference, released file | |
|---|---|---:|---:|---:|---:|---|
| Edge, at 1.0 | map | 0.825 | 0.878 | +0.056 (+0.050 to +0.062) | +0.053 (+0.047 to +0.059) | clearly better, but [only through strength](#strength-explains-the-gains) |
| | success | 76.8% | 75.8% | -1.9 (-3.7 to -0.2) | -1.0 (-2.6 to +0.7) | no clear difference |
| Scribble | map | 0.936 | 0.930 | -0.004 (-0.006 to -0.001) | -0.007 (-0.010 to -0.004) | **clearly worse** |
| | success | 67.7% | 71.5% | +2.5 (-0.4 to +5.7) | +3.8 (+0.7 to +7.4) | no clear difference |
| Depth | map | 0.893 | 0.894 | 0.000 (-0.003 to +0.004) | +0.001 (-0.004 to +0.006) | no clear difference |
| | success | 78.8% | 77.9% | -0.6 (-2.0 to +1.0) | -0.9 (-2.3 to +0.4) | no clear difference |
| Segmentation | map | 0.944 | 0.939 | -0.003 (-0.007 to 0.000) | -0.005 (-0.007 to -0.002) | no clear difference |
| | success | 78.8% | 78.0% | -0.6 (-1.9 to +0.9) | -0.8 (-2.2 to +0.7) | no clear difference |
| Inpaint | success | 89.2% | 89.5% | -0.6 (-1.6 to +0.4) | +0.3 (-1.0 to +1.8) | no clear difference |
| | join, lower is better | 48.4 | 50.0 | -0.14 (-1.02 to +0.76) | +1.65 (+0.83 to +2.49) | no clear difference |
| Rough art | success | 25.5% | 25.0% | -0.8 (-6.0 to +4.7) | -0.5 (-5.5 to +4.7) | no clear difference |
| | layout and colours kept | 39.1% | 34.6% | -4.7 (-9.9 to +1.0) | -4.4 (-9.6 to +1.0) | no clear difference |
| Pose | joints, px, lower is better | 2.20 | 2.05 | -0.13 (-0.38 to +0.15) | -0.16 (-0.36 to +0.06) | no clear difference |
| | right character | 98.2% | 97.6% | +0.6 (0.0 to +1.8) | -0.6 (-1.8 to 0.0) | no clear difference |

**"Clear" means clear in both trainings.** The released file alone also joins an inpainted part a little less smoothly and follows a segmentation map slightly less closely.

| Two maps, success | Two nets added up | Released file | Difference, first training | Difference, released file | |
|---|---:|---:|---:|---:|---|
| Inpaint + pose, new pose | 52.4% | 59.5% | +6.5 (-6.0 to +19.6) | +7.1 (-7.1 to +21.4) | no clear difference |
| Inpaint + pose, new hat | 59.8% | 55.4% | -3.6 (-9.8 to +2.7) | -4.5 (-10.7 to +0.9) | no clear difference |
| Edge + rough art | 41.1% | 52.1% | +13.0 (+5.2 to +21.9) | +10.9 (+3.6 to +18.8) | clearly better, but [mostly through strength](#strength-explains-the-gains) |
| Depth + segmentation | 36.6% | 38.8% | +0.4 (-4.5 to +5.4) | +2.2 (-4.0 to +8.5) | no clear difference |
| Pose + rough art | 56.0% | 51.8% | +0.6 (-6.0 to +7.1) | -4.2 (-10.7 to +1.2) | no clear difference |

**Regular,** the same requests with 1 seed for the single maps: none of the 12 comparisons is clearly worse in both trainings. Edge success is clearly lower in the first training (-5.4, -9.4 to -1.8) and not in the released one (-2.2, -5.4 to +0.9).

![Ten sprites, two maps for each, and what two separate nets and the all-in-one net drew](all-in-one-two.png)

*"Parts" is segmentation. A third and two thirds down each list, the first seed, chosen before drawing. The ninja raises his arms and the key keeps its outline with both. The all-in-one net gave the second viking an axe in each hand and hid his face, and the last one got a few stray purple pixels beside his raised hand.*

### Strength explains the gains

The all-in-one net's strengths were tuned for each task, and the separate nets kept their usual ones. So after the first results we tuned the separate nets the same way, with every pair of the four strengths.

- **Edge:** the tuning gave the all-in-one net 1.0, against 0.6 for the separate net. At the same strength, the separate net follows the lines slightly more closely: 0.887 against 0.881 and 0.878 at 1.0, and 0.825 against 0.823 and 0.822 at 0.6. 0.6 and 1.0 tied in the tuning, and our tie rule took 1.0. At 1.0 the prompt suffers a little, so **we recommend 0.6.**
- **Edge + rough art:** against two nets tuned for this pair, the gain is +5.7 (+1.0 to +10.4) in the first training and +3.6 (-1.6 to +9.4) in the released one. On Regular it is gone: -5.2 (-14.1 to +3.6) and -1.0 (-9.4 to +6.8).

### Maps that disagree

Looked at, not scored: one sprite's lines with another's colours, a pose against an outline, and so on. Such pairs never came up in training.

- **Edge wins** over rough art and over pose, as with two nets added up. **Pose** mostly wins over rough art.
- **Depth against segmentation:** the all-in-one net keeps the depth map's shape, two nets added up keep the segmentation's. The all-in-one net leaves stray pieces of the other map.

So give it two maps that fit together.

### Limits of this test

- **No clear difference isn't the same as equal.** For rough art, for example, a loss of 6 points in success would still fit the result.
- **The separate nets have a small advantage:** they were the better of two trainings, picked on these tests. The all-in-one net had more training steps than any one of them, but fewer for each map.
- **Strengths were tuned on the first training** and used for both.
- **The maps come from our own sprites** and hand-drawn placeholders by one author, an AI assistant. The other [limits of these tests](#limits) apply too.
- **Not tested:** three maps at once, a blank map, and the all-in-one net beside a separate one.

**The rule,** fixed before training: *clearly worse* if the 95% interval of a score's difference is on the bad side in both trainings. The all-in-one net could replace the separate ones if it were clearly worse in none of the 12 comparisons. It is in one, so it doesn't. It would be *better for two maps* if it were clearly better for at least one pair and clearly worse for none. Edge with rough art meets that, but as shown above, mostly through strength, so we don't count it as better.

### Check and train it

```sh
# the tables above, with every interval (seconds, on a CPU). Here union-1 is the first training and union-2 the released file
python research/controlnet/evaluate_union.py table research/controlnet/scores-union/turbo
python research/controlnet/evaluate_union.py table research/controlnet/scores-union/regular
python research/controlnet/evaluate_union.py table research/controlnet/scores-union/curve    # edge and scribble at every strength

# train one on your own sprites
python research/controlnet/train_controlnet.py --kind union --maps depth.npz segmentation.npz pose.npz --data my-sprites \
    --val-frac 0.05 --steps 20000 --eval-every 1000 --schedule cosine --out runs/union
```

The scores of the tuning are in [`scores-union/`](scores-union) too. The drawings aren't in the repository. Drawn again with this code, the first 64 drawings of each of the 12 Turbo tasks were identical to the recorded ones of the released file.

**Sources.** Adapted: xinsir's [ControlNetPlus](https://github.com/xinsir6/ControlNetPlus) code and its [controlnet-union-sdxl-1.0](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) weights' page, for the on/off numbers and the fusion. We read the code and wrote our own. It comes without training code or measurements, so the training shares are ours. It isn't the paper [ControlNet++](https://arxiv.org/abs/2404.07987), which trains one net for each map with another loss. Also read, for other ways to build such a net: InstantX's [FLUX.1-dev Union](https://huggingface.co/InstantX/FLUX.1-dev-Controlnet-Union), which tells the net the kind with a learned token and runs once for each map, and Shakker-Labs' [Union-Pro-2.0](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0), which doesn't tell it at all. We read both in [diffusers](https://github.com/huggingface/diffusers).

## Train one on your own sprites

Install as for [training](../../docs/train-your-own.md). Your sprites are a folder of 32×32 PNGs with captions, as for a LoRA.

```sh
# edge and scribble need no preparation
python research/controlnet/train_controlnet.py --kind edge --data my-sprites --val-frac 0.05 \
    --steps 5000 --eval-every 1000 --schedule cosine --out runs/edge

# rough: no preparation either, but --maps segmentation.npz lets half of the placeholders follow whole parts
python research/controlnet/train_controlnet.py --kind rough --data my-sprites --val-frac 0.05 \
    --steps 5000 --eval-every 1000 --schedule cosine --out runs/rough

# depth, segmentation and pose: make the maps first
python research/controlnet/estimate.py depth --data my-sprites --out depth.npz
python research/controlnet/train_controlnet.py --kind depth --maps depth.npz --data my-sprites --val-frac 0.05 \
    --steps 5000 --eval-every 1000 --schedule cosine --out runs/depth

# draw after a sprite
python research/controlnet/draw_controlnet.py --control runs/edge/control.safetensors --source sprite.png \
    --prompt "snake made of autumn leaves, side view" --strength 0.6 --out snake.png
```

- **Watch `overlap` in the log.** It compares the filled shape of held-out sprites with the one asked for (intersection over union). It stays flat at first and then jumps.
- **`--compile default`** took a step from about 1.5 s to 0.6 s on a busy RTX A6000, after three minutes of compiling. Training needs about 3 GB of GPU memory at the default batch of 32.
- **Ctrl-C** pauses a run, and `--resume` goes on from there.
- **Pose** needs scipy, and sprites that each show one person. `--least 0.7` drops the figures the detector is unsure of.

## The code

- [`controlnet.py`](controlnet.py): the net, and how it is joined to the model.
- [`maps.py`](maps.py): the kinds of map.
- [`estimate.py`](estimate.py): makes depth, segmentation and pose maps.
- [`train_controlnet.py`](train_controlnet.py), [`draw_controlnet.py`](draw_controlnet.py): the two commands.
- [`evaluate_controlnet.py`](evaluate_controlnet.py): the test, its scores and the tables. [`evaluate_inputs.py`](evaluate_inputs.py): the test for nets that read something else than a shape. [`evaluate_views.py`](evaluate_views.py) and [`view_judge.py`](view_judge.py): the test for another view. [`evaluate_gamedev.py`](evaluate_gamedev.py) and [`placeholders.py`](placeholders.py): the test for rough art. [`evaluate_multi.py`](evaluate_multi.py): the test for two nets. [`evaluate_union.py`](evaluate_union.py): the test for the all-in-one net.
- [`combine.py`](combine.py): other ways to combine two nets than adding them up.

[`solstice_control.py`](../../solstice_control.py) in the main folder is the part that `generate.py` needs.

Test: `python -m pytest research/controlnet`

## Sources

- **Adapted:** Zhang, Rao and Agrawala, [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543): the frozen model, the trainable copy, the zero convolutions and the empty captions. They copy the middle block too, and work on a latent U-Net.
- **Two nets at once:** the sum is section 3.4 of the same paper. Nair, Valanarasu and Patel, [MaxFusion](https://arxiv.org/abs/2404.09977): the rule for merging two nets, of which we use the last step only.
- **One net for several maps:** xinsir's [ControlNetPlus](https://github.com/xinsir6/ControlNetPlus), and others, [listed with that test](#check-and-train-it).
- **Used for the maps:** Depth Anything V2 Small, SAM 2.1 small and ViTPose++ large, all with Apache-2.0 on their model cards.
- **Compared with:** Meng and others, [SDEdit](https://arxiv.org/abs/2108.01073), in [our version](../sdedit/README.md), alone and with our [Doodle LoRA](https://huggingface.co/ThalisAI/solstice-doodle-lora). Lugmayr and others, [RePaint](https://arxiv.org/abs/2201.09865), in [our version](../diffedit/README.md): the free method for inpaint.
- **Related, not compared:**
  - Small trained adapters: Mou and others, [T2I-Adapter](https://arxiv.org/abs/2302.08453), for maps such as sketches and colours, and Ye and others, [IP-Adapter](https://arxiv.org/abs/2308.06721), for a reference picture.
  - Training a net to follow its map more closely: Li and others, [ControlNet++](https://arxiv.org/abs/2404.07987).
  - Control without training: Bansal and others, [Universal Guidance](https://arxiv.org/abs/2302.07121), and Tumanyan and others, [Plug-and-Play Diffusion Features](https://arxiv.org/abs/2211.12572).
  - An object seen from another side: Ruoshi Liu and others, [Zero-1-to-3](https://arxiv.org/abs/2303.11328).
  - Inpainting from a prompt and a shape: Xie and others, [SmartBrush](https://arxiv.org/abs/2212.05034).
- **Used to judge:** Zhai and others, [SigLIP](https://arxiv.org/abs/2303.15343).

The code is written from the paper. We didn't use the authors' code.
