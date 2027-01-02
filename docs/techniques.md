# Techniques cookbook

What Solstice 62M can do beyond a plain prompt, each with a command or workflow to start from, settings for the Regular and Turbo models, and what to expect. Every command uses the d62-1224 (1.0) files from this repository and runs from its root, except those that load a LoRA trained on the beta, which use the d62-1211 files. They use the default Prism 60M text encoder; add `--text-encoder t5gemma` for the gated encoder Solstice was trained with (see [Text encoders](usage.md#text-encoders)).

| Technique | Where | Section |
|---|---|---|
| Sample Regular in 19 or 15 model calls (Prism 60M only) | `generate.py`, `generate_sieved.py` | [BNS and fitted schedules](usage.md#bns-and-fitted-schedules) |
| Draw inside a fixed palette, or lean toward a colour scheme | `generate.py`, ComfyUI, browser | [Palette lock and colour guidance](#palette-lock-and-colour-guidance) |
| Replace part of a sprite, follow another sprite's edges or depth, or finish a rough placeholder | `generate.py`, ComfyUI | [ControlNet](usage.md#controlnet) |
| Draw one outline and get a matching set of objects from it, in stone, ice, gold... | `generate.py`, ComfyUI | [One outline, a matching set](#one-outline-a-matching-set) |
| Turn a picture or doodle into a sprite | `generate.py`, ComfyUI, browser | [Picture or doodle to sprite](#picture-or-doodle-to-sprite) |
| Make a sprite lighter or darker, warmer or cooler | `generate.py`, ComfyUI | [Sliders](#sliders) |
| Restyle any sprite: tarot card, watercolour, gold, ugly sweater... | `generate.py`, ComfyUI | [Style and holiday LoRAs](#style-and-holiday-loras) |
| Recolour a finished sprite with a prompt | ComfyUI | [Recolour a sprite](#recolour-a-sprite) |
| Keep a sprite's shape and make it of ice, gold, flowers... | ComfyUI | [Change the material](#change-the-material) |
| Idle loops, walk cycles, turnarounds, equipment swaps, enemy tiers, a whole game-jam asset pack | ComfyUI | [ComfyUI techniques](#comfyui-techniques) |
| 64×64 sprites from the 32 px model (experimental) | `cascade64.py` | [Experimental: 64 px cascade](#experimental-64-px-cascade) |
| 64×64 sprites straight from text, with a model trained further at that size (experimental) | `generate.py`, ComfyUI | [Experimental: 64 px model](#experimental-64-px-model) |
| 48×48 sprites from the 32 px model, without training (experimental) | ComfyUI | [Experimental: 48 px](#experimental-48-px) |
| Try it all with nothing installed | browser | [Browser playground](#browser-playground) |
| Teach it your own style or character | `train_lora.py` | [Train your own LoRA](#train-your-own-lora-in-about-2-minutes) |

**Regular or Turbo?** The Regular model (`teacher.safetensors`, 30 Heun steps) is the reference most recipes were tuned on. The Turbo models (20-, 10-, 5- and 2-step) run every technique below unless a section says otherwise, sometimes with different settings; Turbo 20-step is the usual choice. Turbo 2-step is the weakest at anything that steers the sampler, because it has only two steps to steer.

## Palette lock and colour guidance

![One treasure chest drawn from the same seed four times: no palette, PICO-8, Game Boy and the colours of a reference picture](../images/techniques-palette.png)

*No palette, PICO-8, Game Boy, and a palette taken from a reference picture. Same prompt and seed in each.*

**What it does:** draws the sprite inside a palette while it samples, instead of quantising a finished sprite, so the shading and outlines stay coherent. Built-in palettes are `pico8`, `gb`, `nes` and `endesga32`, or give your own `"#rrggbb,#rrggbb,..."`.

```sh
python generate.py pytorch/d62-1224/student-20-step.safetensors --palette pico8 \
  --prompt "a potion bottle" --output potion.png
```

| Mode (`--palette-mode`) | What it does |
|---|---|
| `lock` (default) | pulls the sampler toward the palette from halfway through (`--palette-start 0.5`), then snaps every opaque pixel to it. Exact palette colours |
| `guide` | a soft pull, no snap: the sprite leans toward the palette but keeps in-between colours |
| `scheme` | give 2-4 colours (`--palette "#c03030,#3050c0"`); the sprite's hues lean toward them, its lightness and shading are kept |
| `snap` | plain drawing, then nearest colour (what most tools do afterwards) |

| | Regular | Turbo 20 / 10 / 5 | Turbo 2 |
|---|---|---|---|
| `lock`, `scheme`, `snap` | defaults | defaults | defaults (`lock` acts like `snap`) |
| `guide` | defaults | defaults | `--palette-start 1.0 --palette-strength 0.5`, or the lean is barely visible |

- **Game Boy and two-colour palettes** are matched by tone (`--palette-match auto`, the default; colours are compared in [OKLab](https://bottosson.github.io/posts/oklab/)): each sprite's light-to-dark range is spread over the palette's, so a red apple reads as a light apple in four greens.
- **Big palettes** (NES, Endesga 32): `--palette-max-colors 6` keeps the six entries each sprite uses most, which looks cleaner.
- **Palettes with no black:** `--palette-outline 0.2` keeps dark outlines black.
- **Limits:** a colour the model draws between two entries can land on the "wrong" one (a dark red dragon can lock to PICO-8 brown, more often on Turbo, which draws some colours a little darker). Dithering (`--palette-dither`, `snap` only) adds speckle at 32 px and is not recommended.
- **ComfyUI:** the **Pixel Art Palette** node (presets, hex lists or a reference picture) plugs into the samplers' `palette` input; example workflow `palette`.

## Picture or doodle to sprite

![A marker doodle of a red mushroom on the 32×32 grid, then the clean sprite drawn from it with the Doodle LoRA](../images/techniques-doodle.png)

*A marker doodle put on the grid, and the sprite drawn from it (Regular model, Doodle LoRA at 0.6, strength 0.7).*

**What it does:** starts from your picture with noise added instead of from pure noise (image to image, the SDEdit method of [Meng et al. 2021](https://arxiv.org/abs/2108.01073)), so the sprite keeps its shape, pose and colours but is redrawn clean on the 32×32 grid.

```sh
python generate.py pytorch/d62-1224/teacher.safetensors --init-image cat-cutout.png --strength 0.7 \
  --prompt "a tabby cat sitting, side view" --output cat.png
```

| Input | Regular | Turbo (all step counts) |
|---|---|---|
| Coloured picture or doodle | `--strength 0.7` | `--strength 0.85` |
| Rough pen or crayon doodle | [Doodle LoRA](https://huggingface.co/ThalisAI/solstice-doodle-lora) `--lora doodle.safetensors --lora-strength 0.6`, `--strength 0.7` | LoRA 0.6, `--strength 0.85` |
| Uncoloured line art | `--strength 0.85 --reference-image drawing.png --reference-until 0.2` | the same, Safetensors files only |

- **Cut the subject out first** (transparent background). A picture with a background becomes a filled rectangle. Pictures over 32×32 are shrunk so the long side spans 28 pixels; a 32×32 picture is used pixel for pixel.
- **Strength** is how much is redrawn: lower keeps more of your picture (0.55 keeps a sketch looking sketchy), higher gives a cleaner sprite that drifts from it. Turbo models keep more of the picture at the same strength, so add about 0.15 (Turbo 0.85 is close to Regular 0.7). Name the subject in the prompt.
- **Uncoloured line art** stays white with plain image to image; the reference picture guides the early steps and the prompt's colours fill it in.
- **Train your own picture-to-sprite LoRA** from pairs of input pictures and finished sprites, the way the Doodle LoRA was made: see [Paired image-to-image training](fine-tuning.md#paired-image-to-image-training).
- **Limits:** the Doodle LoRA darkens a little; on Turbo below strength 0.8 the sprite comes out dark and soft, worse at LoRA strength 1.0. The Turbo ONNX exports have no input for the reference picture. Image to image runs only `steps × strength` steps, so it is faster than a full draw.
- **ComfyUI:** Load Image → Connected Corner Chroma Key → **Pixel Art Image To Sprite Grid** → **Pixel Art Edit** (`sdedit`, strength as above); example workflow `doodle-to-sprite`. **Browser:** the playground's Doodle tab.
- **Other grid sizes:** the Krea 2 pixel-art LoRA draws N×N sprites at 16·N px (512 px for 32×32, 1024 px for 64×64, read out with block centres); see its [card](https://huggingface.co/ThalisAI/Krea-2-Pixel-Art-LoRAs#grid-size-any-n-from-one-lora).

## One outline, a matching set

![Four outlines, each drawn in two materials with the edge net alone and with the Isometric LoRA added](../images/techniques-outline.png)

*Left: the outlines, 1-pixel lines at 32×32. Then two prompts for each outline, first with the edge net alone, then with the edge net and the [Isometric LoRA](https://huggingface.co/ThalisAI/solstice-isometric-lora) at 0.5. Turbo 20-step, Prism 60M, seed 42 everywhere, not retouched.*

**What it does:** you draw a plain outline, and the prompt chooses the material. The [edge ControlNet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) keeps your lines, so every object made from one outline has the same angle and size. With only a prompt, each object gets an angle of its own.

**For a line drawing, always add `--control-lines`** (in ComfyUI, turn on `line_drawing`). The net also needs to know what is solid. Without the option, black lines on a transparent background give hollow sprites, and no error.

```sh
hf download ThalisAI/solstice-62m-controlnet edge.safetensors --local-dir controlnet
hf download ThalisAI/solstice-isometric-lora isometric.safetensors --local-dir loras

# the edge net alone
python generate.py --control controlnet/edge.safetensors --control-image images/outline-crate.png --control-lines \
  --prompt "grey stone crate" --seed 42 --output crate.png

# the same with the Isometric LoRA
python generate.py --control controlnet/edge.safetensors --control-image images/outline-crate.png --control-lines \
  --lora loras/isometric.safetensors --lora-strength 0.5 \
  --prompt "isomtrx, grey stone crate" --seed 42 --output crate-lora.png
```

**The outlines to try,** all 32×32, black on white: [crate](../images/outline-crate.png), [block](../images/outline-block.png), [house](../images/outline-house.png), [chest](../images/outline-chest.png).

| | Setting |
|---|---|
| Edge net | `--control-strength 0.6`, the default. Follows your lines closely |
| Scribble net, for a loose sketch | `controlnet/scribble.safetensors` at 1.2, its default. Changes more |
| All-in-one net, for lines and colours together | `controlnet/all-in-one.safetensors` with [two maps](usage.md#controlnet): your outline as `edge`, a flat placeholder as `rough` |
| Isometric LoRA with the net | 0.5 keeps the contrast of stone. 1.0 is flatter on stone |
| Model | Turbo 20-step with Prism 60M. Regular works with the same settings |

- **Drawing:** a 32×32 canvas, a black pen of 1 pixel, and a white or transparent background. Close the outline: what the lines close off is filled. A hole, such as the one in a cup's handle, is filled too.
- **Already filled?** A drawing with a white fill on a transparent background is read like a sprite and works without the option.
- **Prompt:** the object and its material, such as `block of light blue ice`. Name only parts that you drew.
- **Only a prompt, no drawing?** Use the [Isometric LoRA](https://huggingface.co/ThalisAI/solstice-isometric-lora) alone at 1.0. It works best for boxy things.
- **Other views** work the same way. We tried a shield and a bottle from the front, and a boat from the side:

![A shield, a boat and a bottle, each drawn as an outline and in two materials with the edge net](../images/techniques-outline-views.png)

*The edge net alone, seed 42, with a view in the prompt, such as `blue shield with a gold cross, front view`. Outlines: [shield](../images/outline-shield.png), [boat](../images/outline-boat.png), [bottle](../images/outline-bottle.png).*

- **Limits:** chest lids come out rounder than drawn with the net alone; with the LoRA they stayed flat in our sheets. The model adds parts of its own, such as panels on a crate or a window in a wall. A colour or material can miss one part: one of our golden boats kept white sails. Stone drawn with the LoRA sometimes gets a few pixels in a stray colour. Draw a few seeds.
- **ComfyUI:** the [`controlnet-outline`](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/example_workflows/README.md#controlnet-outline) example workflow draws both, with and without the LoRA. It needs the GitHub version of the nodes.

## Sliders

![The Light slider: eight captions from strength -1.5 to +1.5, the base model in the middle](https://huggingface.co/ThalisAI/solstice-light-slider/resolve/main/images/showcase.png)

*The [Light slider](https://huggingface.co/ThalisAI/solstice-light-slider): negative strengths darken, positive lighten; the middle column is the base model.*

**What it does:** one LoRA that moves one property both ways. There is no trigger word: the strength is the control, and 0 is the base model exactly. One LoRA is trained at + on one end and at - on the other, as Concept Sliders does with image pairs ([Gandikota et al. 2023](https://arxiv.org/abs/2311.12092)).

| Slider | -1 | +1 |
|---|---|---|
| [Light](https://huggingface.co/ThalisAI/solstice-light-slider) | darker, deeper tones | lighter, paler |
| [Warm](https://huggingface.co/ThalisAI/solstice-warm-slider) | cooler, toward blue | warmer, toward orange and gold |
| [Scary](https://huggingface.co/ThalisAI/solstice-scary-slider) | cute: rounder, softer, friendly faces (-1.5 cute) | scary: darker, glowing eyes, fangs (+1.5 scary) |
| [Flatten](https://huggingface.co/ThalisAI/solstice-flatten-slider) | more shading and contrast (the weaker side) | flat: one colour per area, fewer colours, same shapes (use 0 to +1 to flatten; -1.25 to +1.25 tested, -1.5 melts shapes). Regular model only tested |
| [Grease and Grime](https://huggingface.co/ThalisAI/solstice-grime-slider) | polished: clean and shiny, brighter metal, glossy colours (-1.5 most polished) | grimy: stains, rust spots and dirt in the seams, outline and silhouette kept (use -1 to +1.5; -1.5 to +2 tested). Add rusty, mossy, greasy, dirty or with chipped paint to pick the kind. Regular model only tested |
| [Wear and Tear](https://huggingface.co/ThalisAI/solstice-wear-tear-slider) | close to the base model | worn: chips, dents and broken edges cut into the outline (use 0 to +1.5; +2 and beyond break into speckle). Regular model only tested |

```sh
python generate.py pytorch/d62-1224/student-20-step.safetensors --lora light-slider.safetensors --lora-strength -1 \
  --prompt "red dragon with spread wings, side view, facing right" --output dragon-dark.png
```

| | Regular | Turbo 20 / 10 | Turbo 5 | Turbo 2 |
|---|---|---|---|---|
| Light | -1.5 to +1.5 | -1.5 to +1.5 | -1.5 to +1.25 | -1.5 to +1.0 (pale, outlines lost above) |
| Warm | -1.5 to +1.5 | -1.5 to +1.5 | -1.5 to +1.5 | ±1.0 is calmer; +1.5 gets busy |
| Scary | -1.5 to +1.5 | untested | untested | untested |

- **Load it only while you want the change:** with no trigger, any non-zero strength changes every prompt.
- **Train your own:** `train_lora.py train --data light --neg-dir dark --slider-names dark,light` takes two folders of the same sprites with identical file names and captions, one at each end of the property (a programmatic edit of each sprite works well), and `--data hf:OWNER/NAME` trains straight from a slider dataset repo. See [Double-ended sliders](fine-tuning.md#double-ended-sliders).
- **ComfyUI:** the **Pixel Art LoRA** node takes strengths from -8 to 8.
- **All sliders:** the [Tools and Sliders collection](https://huggingface.co/collections/ThalisAI/solstice-loras-tools-and-sliders-6b22fb77bd31ee27b1f27e9c).

## Style and holiday LoRAs

![Twelve captions at one seed under eleven LoRA triggers](../images/lora-showcase.png)

*The same twelve captions and seed in every row: the base model on top, then one LoRA per row at strength 1.0 with its trigger in front.*

**What it does:** a LoRA ([Hu et al. 2021](https://arxiv.org/abs/2106.09685)) adds one look to any subject. Load it with `--lora`, put its trigger at the start of the prompt, describe the subject as usual.

```sh
python generate.py pytorch/d62-1224/teacher.safetensors --lora tarot.safetensors --lora-strength 1.0 \
  --prompt "tarot card, orange cat with a white chest, sitting, side view, facing left" --output cat-tarot.png
```

Every style, poster, scene, holiday and subject LoRA, with its trigger, strengths and sheets on its card:

- [Styles and Materials](https://huggingface.co/collections/ThalisAI/solstice-loras-styles-and-materials-6b22fb6f7a7a4481173aaf47)
- [Posters and Prints](https://huggingface.co/collections/ThalisAI/solstice-loras-posters-and-prints-6b22fb725cba837c9c1c9260)
- [Scenes and Backgrounds](https://huggingface.co/collections/ThalisAI/solstice-loras-scenes-and-backgrounds-6b22fb747d950870b33d897e)
- [Holidays and Seasons](https://huggingface.co/collections/ThalisAI/solstice-loras-holidays-and-seasons-6b22fb753b000eb3f528b58c)
- [Subjects](https://huggingface.co/collections/ThalisAI/solstice-loras-subjects-6b234e49b8d918609ea84409)
- [Tools and Sliders](https://huggingface.co/collections/ThalisAI/solstice-loras-tools-and-sliders-6b22fb77bd31ee27b1f27e9c)

- **On Turbo** the LoRAs work and are usually stronger: start about 0.25 lower if it overshoots. The Scary slider is untested on Turbo. The Tileset LoRA follows its corner layout only on the Regular model.
- **One LoRA at a time** with `generate.py`. Each card shows its sheets, its effect on prompts without the trigger, and its training recipe.
- **Limits:** a style LoRA can leave a colour the prompt names; drop the colour word ("round apple", not "round red apple") if it does. LoRAs fit only the release they were trained on (the 1.0 files at the top of each LoRA repository fit d62-1224).
- **More:** [every LoRA for Solstice 62M](https://huggingface.co/models?other=base_model:adapter:ThalisAI/solstice-62m-pixel-art), including portraits and characters.

## Characters and portraits

**What it does:** a character LoRA draws one recognisable character (or a small cast) from its name; the Portrait LoRA draws busts (head and shoulders) with an expression and a direction. Load it with `--lora` and put the trigger in the prompt. **Use a character LoRA at strength 0.9 to 1.0:** in a blind test of the released characters, both ends drew the right character and outfit about equally often (Turbo 20-step, Prism 60M). 0.9 follows a new hair colour more often. Keep Scooby-Doo, Yae Miko, Bulbasaur and Karlach at 1.0, because they lose their look below it. For the recipes see [Character LoRAs](character-lora.md).

Every character LoRA is in the [Characters collection](https://huggingface.co/collections/ThalisAI/solstice-loras-characters-6b22fcce621ad018fb2c5742), and the Portrait LoRA is in [Tools and Sliders](https://huggingface.co/collections/ThalisAI/solstice-loras-tools-and-sliders-6b22fb77bd31ee27b1f27e9c). Each card lists its trigger names and outfits. Framing words: `portrait` (face only), `bust` (head and shoulders), `waist-up` and `full body`.

## ComfyUI techniques

These run in [Pixel Art Nodes](https://github.com/thalismind/comfyui-pixel-art-nodes) (install it from ComfyUI Manager). Each example image on its [example workflows page](https://github.com/thalismind/comfyui-pixel-art-nodes/tree/main/example_workflows) embeds its graph: drag it onto the canvas. All options are in [docs/nodes.md](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md). Most recipes were tuned on the Regular model (Recolour and Change the material on Turbo 20-step); Turnaround and Walk Cycle need the native Safetensors models (no ONNX).

### Idle animation

![A black cat idle loop: the upper body bobs one pixel and one eye blinks](../images/techniques-idle.gif)

**Pixel Art Idle Animation** turns one sprite into a 2-4 frame loop: a 1 px motion drawn the way pixel artists do it, plus a model redraw of only the part that should move, every frame in the sprite's own colours. The blink is an edit with FlowEdit ([Kulikov et al. 2024](https://arxiv.org/abs/2412.08629)). `auto` picks the mode from the prompt: `body` (bob and blink), `flame` (torches, campfires), `liquid` (potions), `float` (ghosts, fairies), `sway` (plants). Example workflow: `idle-animation`.

- **Turbo:** squash, float, flame, liquid and sway work on every Turbo model with the defaults. The blink is weaker: set `blink_strength` 1.0, and on Turbo 5-step and up guidance 8 closes the eyes much more often; on Turbo 2-step it is unreliable.
- **Limits:** no silhouette changes (no wing flaps); helmets without visible eyes blink little or nothing.

### Walk cycle

![A small grey robot walking to the right, four frames looped](../images/techniques-walk.gif)

**Pixel Art Walk Cycle** makes a 4, 6 or 8 frame walk from one sprite, or from a prompt and seed: side view strides, front and back steps, a hop for slimes. The legs are moved by hand-style shears and only the leg pixels are lightly redrawn, so everything above the hips stays exactly. Cats, dogs and horses move both leg pairs. Example workflow: `walk-cycle`.

- **Turbo:** not tested; use the Regular model.
- **Limits:** arms do not swing; a cape or weapon reaching the ground counts as a foot. Front and back steps want a standing sprite with visible feet.

### Turnaround

![A knight in silver armour with a red cape drawn from the front, both sides, the back and three-quarter](../images/techniques-turnaround.png)

**Pixel Art Turnaround** draws front, left, right, back and three-quarter views of one character: the front first, then every view from the same seed with only the view words changed, while attending to the front sprite so its colours and details carry over (the back keeps the cape). Attending to a reference this way is adapted from the shared attention of StyleAligned ([Hertz et al. 2024](https://arxiv.org/abs/2312.02133)). Connect your own sprite to `front` to turn an existing one. Example workflow: `turnaround`.

- **Turbo:** 20-, 10- and 5-step work with the defaults. On 2-step only one step falls inside the reference window, so the views are close to "same seed only".
- **Limits:** size is not held between views; backs sometimes get a face; if a view comes out wrong, reroll just that view (`reroll` `back: 1`).

### Equipment swap, extract and paper doll

![A knight with a sword; with a battle axe; his helmet alone; bareheaded; the helmet layered back on](../images/techniques-equipment.png)

**Pixel Art Item Mask** finds where an item is by comparing two captions ("holding a sword" against "holding a battle axe"), the mask step of DiffEdit ([Couairon et al. 2022](https://arxiv.org/abs/2210.11427)); **Pixel Art Inpaint** redraws only those pixels, with the repeated steps of RePaint ([Lugmayr et al. 2022](https://arxiv.org/abs/2201.09865)); **Pixel Art Item Extract** cuts an item out and completes it as its own sprite; **Pixel Art Paper Doll** layers it back on. Example workflow: `equipment-swap`.

- **Turbo:** same settings and results on 20-, 10- and 5-step; 2-step leaves stray blobs more often.
- **Limits:** recolours and weapon swaps are reliable; new hats on bare heads are weak; held weapons come back when removed; thin items (staff, whip) extract poorly.
- **Related:** **Pixel Art Edit** redraws a whole sprite with a new prompt ("..., wearing a long red cape"). On Turbo its `rf_inversion` mode ([Rout et al. 2024](https://arxiv.org/abs/2410.10792)) needs fewer pulled steps (`eta_steps` 2-3 on 20-step, 1-3 on 10-step, 1 on 5-step; on 2-step use [FlowEdit](https://arxiv.org/abs/2412.08629)), and `sdedit` needs about 0.15 more strength, as in image to image.

### Enemy tiers

![A green slime with flames in green, blue, red, purple and gold tiers](../images/techniques-enemy-tiers.png)

**Pixel Art Enemy Tiers** makes the classic RPG palette tiers of one monster: the main hue is turned to each tier's hue (in [OKLab](https://bottosson.github.io/posts/oklab/)) with the shading ramp kept, outlines and eyes unchanged, and an optional effect (flames, aura) drawn around it. Without a model it is pure image processing and needs no GPU; with one, `refine` 0.5 redraws a 4 px ring around the body with the effect. Example workflow: `enemy-tiers`.

- **Turbo:** the recolour does not use the model. The `refine` ring is tested on the Regular model only.

### Recolour a sprite

![A green dragon, then the same dragon in red, blue, purple and yellow](../images/techniques-recolour.png)

*The green dragon is the source. Each of the others is the first seed for its colour, on Turbo 20-step.*

**Pixel Art Shading Guide** keeps a finished sprite's outline and its light and dark, and a new prompt gives the colour. It works on a sprite you just drew or on your own PNG with a transparent background, and costs the same as a normal draw. Example workflow: `recolour`. It needs [Pixel Art Nodes](https://github.com/thalismind/comfyui-pixel-art-nodes) 0.7.0 or newer; if ComfyUI Manager doesn't offer that version yet, install the pack from GitHub.

**How it works:** at each step the guide resets the outline and moves the brightness toward the source's, and leaves the colour to the prompt. It is adapted from Factorized Diffusion ([Geng, Park and Owens 2024](https://arxiv.org/abs/2404.11615)), which splits a picture into parts such as grey and colour and can hold one part while a prompt draws the rest. [More](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#recolour-a-sprite-with-a-prompt), and [methods compared and results](https://github.com/thalismind/solstice-62m/tree/main/research/factorized-diffusion).

- **Prompt:** `<new colour> <subject>, <view>`, such as "red dragon with spread wings, side view". Put the new colour first and leave the old one out.
- **Start with:** the defaults (`strength` 0.7, `match_brightness` on), and four seeds to pick from.
- **How often it works:** 98% of sprites got the asked colour and kept their outline and shading, over 28 subjects and eight colours (Turbo 20-step, automatic check).
- **Turbo:** 20-, 10-, 8-, 5-, 4- and 2-step all work with the same settings and at the same rate. So does the Regular model.
- **Limits:** it changes the whole sprite, skin included, and small details can shift. Yellow is the least reliable colour. Near-black sprites come out too dark in pale colours: lower `strength` to 0.3 for yellow, 0.1 for white or pink.
- **Which recolour tool?** Enemy Tiers turns one main hue without a model and keeps every other pixel. This one can also colour grey, white and dark sprites, which have no hue to turn. To change one part only, use Equipment swap.

### Change the material

![A brown owl, then the same owl made of ice, green emerald, gold and pink flowers](../images/techniques-retexture.png)

*The brown owl is the source. Each of the others is the first seed for its material, on Turbo 20-step.*

**Pixel Art Structure Guide** with a finished sprite on its `source` input keeps the shape and the dark outline, and the prompt fills it with another material. Your own PNG works here too. Example workflow: `retexture`. The `source` input also needs 0.7.0 or newer.

**How it works:** at each step the guide resets the silhouette and the dark edge pixels to the source's, and the prompt draws everything inside. This is our own guide, not Factorized Diffusion. It shares one idea with [that paper](https://arxiv.org/abs/2404.11615): hold a known part and let the prompt draw the rest. [More](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#retexture-a-sprite), and [methods compared and results](https://github.com/thalismind/solstice-62m/tree/main/research/factorized-diffusion).

- **Prompt:** `<subject> made of <material>, <view>`, such as "owl made of ice, front view". Always name the subject, or its features are lost.
- **Start with:** `shape` `mask`, `strength` 1, `t_end` 0.2 and `exact` **on** (it is off by default), and four seeds to pick from.
- **How often it works:** about three times in four, over 28 subjects and eight materials (Turbo 20-step, automatic check). Animals and people do best, at about 85%.
- **Turbo:** 20- to 4-step work alike with the same settings; 2-step misses slightly more often. The Regular model works too, at about the same rate.
- **Limits:** everything inside the outline is redrawn, so windows, faces and patterns can move or go. Autumn leaves rarely work, chocolate, brick and water less often than the rest. Weapons and tools work about half the time: the handle often stays wood. Clothed people can keep their own belts, boots and skin.

### Game-jam kit

![A haunted forest asset pack: a ranger in four views, a torch, four enemies, ten items, the enemies in two more tiers, UI panels and terrain tiles](../images/techniques-game-jam-kit.png)

*One theme file in, one asset pack out: the haunted forest theme on the Regular model.*

**Pixel Art Game Jam Theme** reads a short theme (hero, 3-4 enemies, 8-12 items, two terrain materials, a torch, a UI colour) and one workflow draws the hero's turnaround and idle loop, the enemies with idle loops and two extra tiers, the items with inventory slots, a torch loop, a 16-tile terrain set and 9-patch UI panels. **Pixel Art Asset Pack Export** writes one `atlas.png` and a `manifest.json` (frames, fps, tile corners, 9-patch insets) that a game can load. The pack ships a playable browser demo built from it. Example workflow: `game-jam-kit`.

- **Turbo:** use the Regular model; the turnaround, idle and tileset recipes inside it were tuned there.
- **Palette lock:** add a Pixel Art Palette node to the samplers' `palette` inputs for a one-palette pack.

## Experimental: 64 px cascade

[Solstice 62M 64 px Head](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental) is a small add-on (2.5M parameters) that redraws a Solstice 32×32 sprite at 64×64, keeping the 32 px design and giving smoother curves and diagonals than a plain 2× enlargement. It is experimental and the gain is modest: it adds little new detail inside the shapes. Holding the coarse part of the picture to the 32 px sprite is close to the idea of ILVR ([Choi et al. 2021](https://arxiv.org/abs/2108.02938)). It works with the 1.0 (d62-1224) Regular model only, and an older head for d62-1211 is in its `d62-1211/` folder. Run it with `python cascade64.py --solstice path/to/solstice-62m --prompt "..."` from that repository.

## Experimental: 64 px model

[Solstice 62M 64 px](https://huggingface.co/ThalisAI/solstice-62m-64px-experimental) is the Regular model trained further on 64×64 sprites, with its positions stretched over the larger canvas. It draws a new sprite straight at 64×64, where the plain model adds extra parts more often. The head in the section above is something else: it keeps a 32×32 sprite's design and redraws its edges.

```sh
python generate.py --size64 --prompt "grey owl with yellow eyes perched on a brown branch, front view" --output owl64.png
```

- **From a 32×32 sprite:** `--size64 hires` lets the Regular model draw the 32×32 sprite first and redraws it at 64×64. The result is close to what the plain model gives that way.
- **In ComfyUI:** pick release `d62-1224-64px` in Pixel Art Model, and draw with [Pixel Art Large Sampler](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#the-64-px-model) at `size` 64. This is newer than Pixel Art Nodes 0.7.0: until the next release, install the pack from GitHub.
- **Settings and limits:** [64 px sprites](usage.md#64-px-sprites), and the model's card for pictures.

## Experimental: 48 px

![A knight, a cat, a cottage and a pickup truck at 32x32, then at 48x48 drawn direct, with hires fix and with a partial first pass](../images/techniques-48px.png)

*All at the same display size. `direct` draws a new sprite; the other two keep the design of the 32×32 one.*

The 32 px model can also draw 48×48 sprites without training, if its positions are stretched over the larger canvas. In ComfyUI, use [Pixel Art Large Sampler](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#48-px-sprites), which is newer than Pixel Art Nodes 0.7.0: until the next release, install the pack from GitHub. [Stretched position encoding](https://github.com/thalismind/solstice-62m/tree/main/research/stretched-position-encoding) has the test behind it.

## Native 16 px sprites

[Solstice 62M 16 px Head](https://huggingface.co/ThalisAI/solstice-62m-head16) is a small add-on (2.5M parameters) that draws 16×16 sprites straight from text, on the 16 grid with a 1 px outline, around the frozen 1.0 (d62-1224) Regular model. It draws a related sprite, not a copy of the 32 px one, and some come out mirrored. Two heads are in that repository, and `generate.py` draws with either by name:

- **Downscale head** (`--head 16px`, the default): trained on 32 px sprites reduced to 16 px and redrawn at that size.
- **Atlas head** (`--head 16px-atlas`): trained on sprites drawn at 16 px from the start, from [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m).

```sh
python generate.py --head 16px-atlas --prompt "red apple with a green leaf" --output apple16.png
```

[16 px sprites](usage.md#16-px-sprites) has the options. To shrink a sprite you already have, a mechanical reduction is the better tool.

## Browser playground

The [WebGPU Space](https://huggingface.co/spaces/ThalisAI/solstice-62m-webgpu) runs Solstice 62M in the browser with nothing to install: every model from Regular to Turbo 2-step, free-text prompts through the small Prism text encoder, palette lock, doodle to sprite (draw on a canvas or upload a picture, with the Doodle LoRA), idle animation, any LoRA file, prompt sweeps, and PNG, sheet and atlas downloads. It defaults to Turbo 20-step; on Turbo use image-to-image strength 0.85, as above.

## Train your own LoRA in about 2 minutes

![The Spectral LoRA: its trigger at strength 0.5 to 1.0 on 16 coloured captions](https://huggingface.co/ThalisAI/solstice-spectral-lora/resolve/main/images/showcase.png)

*The [Spectral](https://huggingface.co/ThalisAI/solstice-spectral-lora) LoRA, one of the LoRAs trained this way: prompts with its trigger turn into see-through spirit forms; [prompts without it](https://huggingface.co/ThalisAI/solstice-spectral-lora/blob/main/images/untriggered.png) stay as the base model drew them.*

[`train_lora.py`](../train_lora.py) trains a style or character LoRA on 20 to 10,000+ of your own 32×32 sprites with a caption each: 1,500 steps in about 2 minutes on a fast card with `--compile reduce-overhead` (10-15 minutes without), in under 4 GB of GPU memory with the text encoder on the CPU and `--batch 4`. These are different setups; [Pick a training setup](lora-quickstart.md#pick-a-training-setup) has the flags and measured numbers for each.

```sh
python train_lora.py train --model d62-1224 --blocks all+pix --text-encoder mixed --data my-sprites --trigger "my style" \
  --compile reduce-overhead --out runs/my-style
python generate.py pytorch/d62-1224/teacher.safetensors --lora runs/my-style/lora.safetensors \
  --prompt "my style, round apple with a green leaf, front view" --output apple.png
```

- **Captions describe the subject, not the style**, and the trigger should be plain words the model half-understands already ("verdigris style", not a made-up token).
- The recipe, time, memory and every option: [Train your own LoRA](lora-quickstart.md) and [Fine-tuning](fine-tuning.md#loras). For one recognisable character: [Character LoRAs](character-lora.md). On a rented GPU: [LoRAs on Runpod](runpod.md).
