# Character LoRAs

Two recipes for teaching Solstice 62M (d62-1211) one or more recognizable characters, both worked out on released examples:

- **From pictures** (about 20 cartoon frames, book illustrations or screenshots larger than 32 px): [Popeye](https://huggingface.co/ThalisAI/solstice-popeye-lora), 18 sprites from four 1950s cartoons, and [Winnie-the-Pooh](https://huggingface.co/ThalisAI/solstice-pooh-lora), 19 sprites from E. H. Shepard's 1926 book illustrations. Both characters are in the public domain in the United States. This is [the recipe](#the-recipe) below.
- **From text prompts** (120 curated sprites in the [five-outfit recipe](#five-outfit-recipe), 250-350 in some earlier sets, for a character the image model can already draw): [Tifa](https://huggingface.co/ThalisAI/solstice-tifa-lora), [2B](https://huggingface.co/ThalisAI/solstice-2b-lora), [Lucy](https://huggingface.co/ThalisAI/solstice-lucy-lora), [Lola Bunny](https://huggingface.co/ThalisAI/solstice-lola-bunny-lora), [Frozen](https://huggingface.co/ThalisAI/solstice-frozen-lora) (Elsa and Anna), [Pokémon](https://huggingface.co/ThalisAI/solstice-pokemon-lora) and [Scooby-Doo](https://huggingface.co/ThalisAI/solstice-scooby-doo-lora). See [From text prompts](#from-text-prompts).

Each card shows the prompts, sample sprites and what the LoRA does to prompts without its trigger. For LoRAs in general (time, memory, rank, data size, and every `train_lora.py` option), see [Fine-tuning](fine-tuning.md#loras).

## The recipe

1. **Gather 20-25 pictures.** Vary outfit, pose and view: front, side left and right, three-quarter, **back**, sitting, holding things. A view missing from the set will not be learned. Popeye had no back view, and his LoRA draws a back view as a front view; Pooh had five back views and draws them every time. Leave out frames where other characters overlap or the character is too small.
2. **Cut the character out** onto a plain background. A background remover works for coloured frames. For black-on-white line drawings, close the outline and key out the white that reaches the border. Small scenery fragments that survive are harmless.
3. **Redraw each cut-out as a 32×32 sprite.** We used Krea 2 with our [pixel-art LoRA](https://huggingface.co/ThalisAI/Krea-2-Pixel-Art-LoRAs), image-to-image at strength 0.85, prompted with a description of the character and the picture's caption on a plain background, then read the sprite back from the pixel grid. Check the sheet and drop off-model sprites. Drawing the sprites by hand works too; what matters is that they agree with each other.
4. **Caption what varies.** Write outfit, pose and view, such as `white sailor uniform with a sailor cap, walking, side view facing left`, and let `--trigger` add the name. Do not describe the character's fixed look: that is what the trigger has to learn.
5. **Train short, then pick by validation.**

   ```bash
   python train_lora.py train --model d62-1211 --data my-character --out runs/popeye --trigger "popeye" \
       --text-encoder mixed \
       --prior-n 400 --prior-frac 0.5 --rank 16 --blocks all+pix --lr 2e-4 \
       --steps 800 --eval-every 50 --val-frac 0.15 --seed 0
   ```

   `--text-encoder mixed` (the default) trains on T5Gemma and both Prism encoders, so the LoRA learns the character's name as each of them reads it; trained on T5Gemma alone, a character can get lost when you draw with Prism ([numbers](fine-tuning.md#train-on-several-text-encoders)). The LoRAs on this page were trained before that option, on T5Gemma alone (`--text-encoder t5gemma`).

   Hold out about three sprites and use the checkpoint that `val_best.json` names. For both characters that was step 300-350. Mirroring is on by default.
6. **Check a sheet and the drift.** Draw the character in views, outfits and scenes it has not seen, next to a few prompts without the trigger, with `train_lora.py sheet`. Then measure how much the LoRA changes ordinary sprites with `train_lora.py leak`.

**Optional:** training on two redraws of every picture (strengths 0.7 and 0.85, held out together) overfits more slowly and keeps more pose variety, at the cost of slightly busier portraits.

## Why these settings

### Redraw strength: 0.85

![Pooh's line drawings redrawn at strength 0.55, 0.7 and 0.85](../images/character-lora-krea-strength.png)

*Each row is one book illustration: the cut-out, then its redraw at strength 0.55, 0.7 and 0.85.*

| Strength | Popeye | Pooh |
|---|---|---|
| 0.55 | pose and outfit kept, noisy, background specks | line art stays white or pink: a white bear, not Pooh |
| 0.7 | good balance | mostly golden; 4 of 26 still pink or white |
| 0.85 | sailor suit almost everywhere (costumes lost), consistent face and forearms | consistently golden; poses drift toward front-facing |

The 0.85 sets made the best LoRAs. They give the most recognizable identity, they are the only sets whose portraits follow the prompt, and they have the lowest validation loss (Pooh 0.072 against 0.128 at 0.7). Consistent sprites teach one identity; the 0.7 sets teach "this pose of this frame". The 0.55 sets fail: the Pooh LoRA draws white and pink bears.

### Small flat pictures (stamps, labels, cards): block first, then a low strength

Strength 0.85 suits a character, where the redraw may invent the pose as long as the identity holds. It fails for a small flat picture whose colour, frame and layout are the point, such as a scanned postage stamp: the redraw keeps "a stamp" and replaces everything on it. Lower strengths on the plain scan fail the other way, with checkerboard noise and stray bars. What works is to give the image model something that is already on the sprite grid:

1. **Average the scan onto the grid.** Shrink it with a box (area) filter so its longer side is 28 cells, leaving a 2-cell margin in the 32×32 sprite.
2. **Blow it back up with nearest-neighbour**, 16× here, onto a 512×512 plain magenta canvas, aligned to the 16 px grid. The input is now a blurry-looking but grid-true 32×32 picture.
3. **Redraw at strength 0.45-0.55**, 8 steps, with Krea 2 and the [pixel-art LoRA](https://huggingface.co/ThalisAI/Krea-2-Pixel-Art-LoRAs) at 0.7, then read the sprite back from the grid. The prompt names only the kind of object and the background, with no subject words: `pixel art 32x32 game icon, vintage postage stamp, white border with perforated toothed edges, plain magenta background`. Subject words pulled from titles or file names show up literally in the sprite.

![Twelve public-domain United States stamps redrawn six ways](../images/picture-to-sprite-blocked.png)

*Top to bottom: the scan, the blocked input, then redraws of the plain scan at strength 0.45 and 0.55, and of the blocked input at 0.45, 0.55, 0.65 and 0.55 with 12 steps.*

| Input | Strength | Result |
|---|---|---|
| plain scan | 0.45-0.6 | broken: checkerboard noise and bars across the picture |
| plain scan | 0.75-0.85 | a clean stamp with a different subject, usually a generic portrait |
| blocked | 0.45 | closest to the scan in colour, frame and layout; slightly soft |
| blocked | 0.55 | cleaner pixels and a crisper edge; colour and frame still right |
| blocked | 0.65 | the subject starts to be replaced |
| blocked, 12 steps | 0.55 | same as 8 steps |

Fine detail does not survive 32 pixels. A portrait stays a portrait in the right colour and frame; a busy engraved scene comes back as a different small scene in the same colours. So **caption the sprite, not the source**: describe what is actually drawn, and mention marks you want to be promptable, such as a postmark on a cancelled stamp. Rendering both 0.45 and 0.55 and keeping the better of each pair costs little. This was worked out on a pilot of twelve stamps while building a stamp set; it has not yet been through a LoRA.

### Steps for about 20 pictures: 300-400, not 1,500

Every 1,500-step run had its best validation at step 200-400, then overfit steadily:

| Popeye, first round | best step | best validation | validation at 1,500 |
|---|---|---|---|
| lr 2e-4, rank 16 | 200 | 0.1767 | 0.3039 |
| lr 1e-4 | 400 | 0.1761 | 0.2388 |
| lr 4e-4 | 200 | 0.1780 | 0.3224 |
| rank 32 | 200 | 0.1756 | 0.3231 |
| sprites redrawn at 0.85 | 400 | 0.1581 | 0.2217 |

At 1,500 steps, portraits come out as full-body sprites, the face gets noisy, and drift on other prompts rises from about 2% to 6-8%. A learning rate of 1e-4 only moves the minimum later, to the same place. Rank 32 is no better than 16.

### Captions: describe the variation, keep the trigger

Captions that are only the trigger follow prompts better but give a weaker identity: Popeye turns into a generic sailor with a pipe, and the hat and jacket change between seeds. Full captions bind the identity to the trigger and leave outfit and view to the prompt.

### Prior preservation: 0.5

Half of every batch is ordinary sprites with their own captions and no trigger. A share of 0.25 gave the same validation loss but put a face on an untriggered apple.

### Mirroring

Mirroring swaps "left" and "right" in the caption and doubles the views. It also flips asymmetric details (Popeye's squinting eye, the side of his pipe). Pass `--flip 0` if those matter more than the extra views. Training without mirroring was not tested.

## Results

| LoRA | Validation loss | Drift on 256 ordinary held-out sprites, no trigger |
|---|---|---|
| Popeye, redrawn at 0.85, step 350 (**released**) | 0.2203 | +5.0% |
| Popeye, both strengths, step 550 | 0.2040 | +4.7% |
| Pooh, redrawn at 0.85, step 300 (**released**) | 0.0980 | +2.2% |
| Pooh, both strengths, step 400 | 0.1089 | +2.4% |

Drift is higher than for concept LoRAs (under 1% with the same prior share), and Popeye drifts more than Pooh. On sheets it shows as a stray pixel or two near untriggered sprites. Untriggered "old sailor with a pipe" and "brown teddy bear" stay generic. Not tried: a prior share of 0.75, or a prior that includes near neighbours (sailors, bears).

## From text prompts

When the image model already knows the character, or draws it from a description, the sprites can be generated from prompts, with no source pictures. That makes large, balanced sets cheap: every outfit in every direction.

### Five-outfit recipe

Start with a question: **would you recognize the character in somebody else’s clothes?** For [Jill Valentine](https://huggingface.co/ThalisAI/solstice-jill-valentine-lora), the useful test was a navy business suit without the beret. A good beret alone tells you very little.

1. **Test the likeness before filling the grid.** Check a reference for the silhouette, hair and signature accessories. Compare the name alone with the name plus two or three concrete cues, using the same seeds. Try a familiar outfit and a different one, front, back and in portrait. Specifying Jill’s chin-length brown bob tucked behind one ear helped when the beret came off.
2. **Choose five outfits that differ at 32 pixels.** Change the outline as well as the colour: a jacket, a long gown and a short skirt read differently from behind. If two outfits look alike even side by side, change one before training.
3. **Draw eight directions per outfit:** front, three-quarter left and right, profile left and right, rear three-quarter left and right, and straight back. Repeat for `game proportions`, `film proportions` and a separate head-and-shoulders portrait. That’s 24 slots per outfit, **120 per character**.
4. **Render two candidates per slot, keep one.** We used Krea 2 Turbo at 512×512, 8 steps, with the [pixel-art LoRA](https://huggingface.co/ThalisAI/Krea-2-Pixel-Art-LoRAs) at 0.7. That’s adapter strength, not image-to-image strength. Extract the native 32×32 RGBA sprite and inspect it enlarged with nearest-neighbour scaling. The second seed gives you a spare, not another training example.
5. **Hold out one direction from each group of eight.** Rotate the held-out direction across outfits and framings. That leaves 35 game sprites, 35 film sprites and 35 portraits for training, plus 15 for validation. Keep variants of the same source together. This split tests missing views of known outfits; it cannot tell you whether a new outfit works.

### What to fix before training

Look across each row as a turnaround, then down each column for consistency. Check the selected sprites again after replacing any rejects.

| What you see | What to try |
|---|---|
| A face looking over the shoulder in a straight back view | Put `rear view, facing away, back of head visible` first. Check the back of the clothes too. Retry or drop it rather than teaching “back” with a front view. |
| The signature outfit keeps replacing the requested one | Remove the name **from the image prompt** and describe the silhouette, hair and new clothes explicitly. Keep the name in the **training caption** if the result matches. |
| A portrait includes the legs | Ask for `close-up portrait cropped at the shoulders, head fills the frame`. Remove boots, trousers and full-body cues. |
| Portraits with no mouth, or hair over the face | Spell the face out in the image prompt: `face clearly visible, two green eyes and a small smiling mouth drawn on the face` (use the character's eye colour). For long or front-falling hair add `hair swept back away from the face, whole face uncovered`; for profiles, `one eye visible, hair swept back behind the ear`. Our first Aerith portraits mostly had no mouth and Albedo's hair covered her face; redrawing them this way fixed both. Check every portrait for eyes and a mouth before training. |
| A wing or accessory vanishes in the large-head build | Redraw only the affected views with that feature explicit. For [Morrigan](https://huggingface.co/ThalisAI/solstice-morrigan-aensland-lora), we asked for the back wings when generating but left them out of the captions so the name could carry them. |
| A face seems blank | Inspect it by eye. A couple of pixels can be enough in a film sprite. Redraw a genuinely empty visible face, not the back of a head, a helmet or a face hidden by hair. |

Keep a record of the source, generation prompt, model and adapter versions, seed and chosen file for each slot. Check for duplicate images, mismatched captions and missing holdouts. When adding outfits, check that the exported turnarounds and the training folder include the new ones, not just the original set.

### Larger sets

1. **Check that the image model knows the character.** Render eight sprites from the name alone. Tifa came out right by name. Lucy needed her look described (her name alone gave a dark bob and no likeness); 2B needed her blindfold stated.
2. **Lay out a grid:** six or seven outfits × eight directions (front, three-quarter left and right, side left and right, back three-quarter left and right, back) × framings. We drew each outfit as head-and-shoulders portraits and as full-body sprites, 250-350 sprites per character.
3. **Name upper-body garments only in portrait prompts.** Mentioning boots or leggings makes the image model draw the whole figure.
4. **Ask for plain shapes.** Lace, embroidery, knit, emblems and thin hair strands are drawn finer than the 32×32 grid. Describing an outfit as "plain" with "flat colours, large simple shapes, no fine details" cleared most of it. What remains is mostly lost when the sprite is read from the grid, and did not stop any of these LoRAs from working.
5. **A second seed adds little variety.** The same prompt with a new seed gives nearly the same sprite, so add variety with another outfit or pose, not more renders.

### Two builds, two keywords

Generated figures come out with realistic proportions: about seven heads tall, with a face only four pixels wide at this size. Asking the image model for "large head, short stocky body, game sprite proportions" gives the build of a classic game sprite, with a readable face.

We put both in one LoRA. Every full-body sprite is drawn in both builds and its caption says which: `game proportions` for the large-head sprite, `film proportions` for the slim figure, right after the name. Portrait captions have neither.

- **The keyword switches the build on demand,** front and back, and the outfit holds in both. With no keyword, full-body sprites default to the large-head build.
- **Portraits did not weaken,** although full-body sprites outnumber them two to one.
- **Keyword wording, tried on one character:** "game / film proportions" and "game / film size" both switch cleanly and leave other subjects alone. "chibi / tall" and "short stocky / tall slim" switch too, but those words already mean something to the base model: with them an ordinary knight comes out squat.
- **A character that already has a large head changes little** (Lola Bunny).

### Captions

`<name>, <game proportions | film proportions>, <outfit>, <framing>, <pose>, <view and facing>`, such as:

```
Tifa Lockhart, game proportions, white cropped tank top, black suspenders, black miniskirt, black gloves and red boots, full body, standing, front view, facing the viewer
2B, plain black dress with a high collar and puffed sleeves, head-and-shoulders portrait, three-quarter view facing left
```

The name starts every caption; there is no separate trigger. This trains the same thing as the picture recipe above, where `--trigger` adds the name to captions that leave it out; writing it in the caption is what lets the keyword follow the name, and lets one set hold more than one character. Describe the outfit, not the face or hair: those are what the name has to learn.

### Train the five-outfit set

Run these Bash examples from the repository root after [setup](https://huggingface.co/ThalisAI/solstice-62m-pixel-art). Put the 120 PNGs and `captions.jsonl` in `jill/`. Write one JSON object per sprite, for example:

```jsonl
{"file":"jill-01-game-front.png","caption":"Jill Valentine, game proportions, blue tank top, shoulder holster, dark trousers and boots, full body, standing, front view, facing the viewer"}
{"file":"jill-01-film-back.png","caption":"Jill Valentine, film proportions, blue tank top, shoulder holster, dark trousers and boots, full body, standing, rear view, facing away"}
{"file":"jill-01-portrait-left.png","caption":"Jill Valentine, blue tank top, head-and-shoulders portrait, side view facing left"}
```

List the 15 held-out PNG filenames in `jill/val.txt`, one per line. Leave the files and their captions in place. The trainer adds `pixel art, 32px, `; don’t write it into the captions or repeat the name with `--trigger`.

```bash
python train_lora.py train --model d62-1211 --data jill --out runs/jill \
    --text-encoder mixed \
    --val-list jill/val.txt --eval-every 250 --steps 2000 \
    --rank 16 --alpha 16 --blocks all --layers attn+mlp \
    --batch 16 --lr 2e-4 --warmup 100 --p-empty 0.1 --flip 1 \
    --prior-n 400 --prior-frac 0.5 --seed 0 --compile reduce-overhead
```

The teacher draws 400 ordinary sprites for prior preservation. To reuse an existing captioned set, pass `--prior-dir prior` instead of `--prior-n 400`. Eight of the 16 examples in each batch come from the prior. `--compile reduce-overhead` compiles training forwards and leaves validation eager. Omit it if compilation isn’t supported or the first-run cost outweighs the savings.

### Pick a checkpoint

Use a fresh output directory for each run. The command above evaluates and saves every 250 steps. Compare all eight numbered saves, not just the last file or the minimum in `val_best.json`.

Make `jill-test.txt` with one prompt per line. Include every outfit and both builds. Add tests like these, keeping the **same prompts, seeds and strengths** for every save:

```text
Jill Valentine, game proportions, blue tank top, shoulder holster, dark trousers and boots, full body, standing, front view, facing the viewer
Jill Valentine, film proportions, blue tank top, shoulder holster, dark trousers and boots, full body, standing, rear view, facing away
Jill Valentine, navy business suit with a white blouse, head-and-shoulders portrait, three-quarter view facing left
Jill Valentine, film proportions, winter coat and red scarf, full body, walking, side view facing right
game proportions, blue tank top, shoulder holster, dark trousers and boots, full body, standing, front view, facing the viewer
knight in armour, front view, facing the viewer
red apple
```

For `leak`, prepare a separate `ordinary-test/` folder of 256 captioned 32×32 sprites without the name, **not** the training prior or the character validation set.

```bash
saves=(runs/jill/lora_??????.safetensors)
for save in "${saves[@]}"; do
    python train_lora.py sheet --model d62-1211 --lora "$save" \
        --prompts jill-test.txt --strengths 0.5 1.0 --seeds 2 \
        --out "${save%.safetensors}.png"
done
python train_lora.py leak --model d62-1211 --lora "${saves[@]}" \
    --data ordinary-test --n 256 --out runs/jill/leak.json
```

Read the sheets first. Does the character survive the new outfit? Does the jacket change when asked? Are the back views actually backs? Does the portrait fill the frame? Compare the unnamed costume with the unrelated controls: the costume can bring out the character even when the apple looks unchanged.

Then match the **exact filename** in `leak.json` to `vs_base_pct`. This is the percentage change in flow loss on ordinary sprites at strength 1.0, not a percentage of changed pixels or an identity score. We aimed for less than +5% in these runs. If two saves look equally good, prefer the one with less drift.

| Five-outfit run | Training / held out | Selected step | Drift |
|---|---:|---:|---:|
| [BloodRayne](https://huggingface.co/ThalisAI/solstice-bloodrayne-lora) | 105 / 15 | 1,500 | +3.92% |
| [Morrigan Aensland](https://huggingface.co/ThalisAI/solstice-morrigan-aensland-lora) | 105 / 15 | 1,500 | +3.77% |
| [Jill Valentine](https://huggingface.co/ThalisAI/solstice-jill-valentine-lora) | 105 / 15 | 1,750 | +4.41% |

For Jill, `lora_001750.safetensors` gave better business portraits and walking poses than step 1,500. Step 2,000 raised drift to +4.70% without reliably fixing running or handheld props. Dataset size alone won’t tell you when to stop.

### One adapter or two?

Train each character separately first. Then combine equal numbers of sprites per character, keeping unique filenames, the original holdouts and the full name first in each caption. Use the same rank and step budget. With two equally represented characters, each gets about half as many training examples per run as in its individual baseline.

Test both names in both signature outfits, then in the same unfamiliar outfit and portrait. Change **only the name** within each pair. Compare each character’s individual adapter with the combined one at the same step, strength and seed. If the hair follows the jacket rather than the name, the pack hasn’t separated the identities.

For [Lollipop Chainsaw](https://huggingface.co/ThalisAI/solstice-lollipop-chainsaw-lora), each sister contributed 126 training sprites and 18 holdouts. At step 1,750 we saw no identity swaps in 20 samples (five conditions × two names × two seeds). Drift was +3.71% for the pack versus +4.17% and +4.09% for the individual adapters. That’s a small test of one character at a time, not evidence that both can share a scene.

### Show what the adapter learned

- Put one outfit in each column and use four rows: game front, film front, film back and portrait. Repeat the grid on the base model with identical prompts and seeds. Show unnamed controls separately. Our sheets use Regular, 30 Heun steps, guidance 4.0 and LoRA strength 1.0. The same weights work with Regular and Turbo.
- Include the exact prompts in sheet order, a copyable example, the trigger names, the outfit wording and the limitations you saw. Record the base model, split, training settings, selected step, validation loss and drift in the card and configuration.
- Export both fp32 and bf16 from the **selected numbered save**. Reload each file, check its metadata, and compare every tensor with the source cast to that precision. Check for non-finite values. Users load one file, not both.
- Document how the sprites were made and what the licence covers. After publishing, check that the linked images render and the downloaded weights match the reviewed files by SHA-256.

### Earlier runs and results

These numbers describe the original runs. Some linked cards now show retrained versions with more outfits. We used the picture recipe with two changes: every attention and MLP linear without the pixel layers (`--blocks all`), and 2,000 steps with a save every 250.

| LoRA | Training sprites | Released save | Validation loss, base to LoRA | Drift on 256 ordinary sprites |
|---|---|---|---|---|
| [Tifa](https://huggingface.co/ThalisAI/solstice-tifa-lora) | 252 | 1,750 | 0.126 to 0.085 | +3.8% |
| [2B](https://huggingface.co/ThalisAI/solstice-2b-lora) | 307 | 2,000 | 0.143 to 0.074 | +4.6% |
| [Lucy](https://huggingface.co/ThalisAI/solstice-lucy-lora) | 308 | 1,750 | 0.155 to 0.095 | +3.9% |
| [Lola Bunny](https://huggingface.co/ThalisAI/solstice-lola-bunny-lora) | 266 | 1,750 | 0.212 to 0.108 | +4.0% |
| [Cloud](https://huggingface.co/ThalisAI/solstice-cloud-strife-lora) | 182 | 1,250 | 0.192 to 0.126 | +3.4% |
| [Aerith](https://huggingface.co/ThalisAI/solstice-aerith-gainsborough-lora) | 182 | 1,250 | 0.167 to 0.104 | +3.3% |
| [Lara Croft](https://huggingface.co/ThalisAI/solstice-lara-croft-lora) | 224 | 1,250 | 0.125 to 0.083 | +3.3% |
| [Samus](https://huggingface.co/ThalisAI/solstice-samus-aran-lora) | 132 | 1,000 | 0.195 to 0.121 | +3.9% |
| [Batman](https://huggingface.co/ThalisAI/solstice-batman-lora) | 182 | 750 | 0.126 to 0.087 | +2.8% |
| [Joker](https://huggingface.co/ThalisAI/solstice-joker-lora) | 169 | 1,250 | 0.136 to 0.091 | +3.9% |
| [Eve](https://huggingface.co/ThalisAI/solstice-eve-lora) | 182 | 1,250 | 0.174 to 0.098 | +3.1% |
| [Harley Quinn](https://huggingface.co/ThalisAI/solstice-harley-quinn-lora) | 181 | 1,250 | 0.171 to 0.114 | +3.5% |
| [Poison Ivy](https://huggingface.co/ThalisAI/solstice-poison-ivy-lora) | 182 | 750 | 0.113 to 0.072 | +2.5% |
| [Kerrigan](https://huggingface.co/ThalisAI/solstice-sarah-kerrigan-lora) | 182 | 1,250 | 0.117 to 0.084 | +3.3% |
| [Yor Forger](https://huggingface.co/ThalisAI/solstice-yor-forger-lora) | 177 | 1,250 | 0.147 to 0.087 | +3.2% |
| [Chun-Li](https://huggingface.co/ThalisAI/solstice-chun-li-lora) | 182 | 1,250 | 0.182 to 0.113 | +3.4% |
| [Ada Wong](https://huggingface.co/ThalisAI/solstice-ada-wong-lora) | 182 | 750 | 0.104 to 0.068 | +2.7% |
| [Jinx](https://huggingface.co/ThalisAI/solstice-jinx-lora) | 181 | 1,250 | 0.175 to 0.113 | +3.0% |
| [Yae Miko](https://huggingface.co/ThalisAI/solstice-yae-miko-lora) | 182 | 1,250 | 0.167 to 0.102 | +3.0% |

- **The first four runs landed at 1,750-2,000 steps** (the fifteen later sets of 132-224 sprites were picked at 750-1,250, where later saves drifted more without looking better), far later than the 300-400 of a 20-sprite set. Saves from 750 on already look alike; pick on a fixed-seed sheet.
- **Going further did not help.** Continuing 2B from 2,000 to 3,000 steps left validation flat (0.074 to 0.073), changed nothing on the sheet and raised drift from 4.6% to 6.0%.
- **Use strength 0.9 to 1.0.** At 0.5, 2B and Lucy are barely the character. [Which characters need 1.0](techniques.md#characters-and-portraits).
- **Name the outfit in the prompt.** The LoRA learns the face and hair and takes the clothing from the prompt; new outfits and actions (a raincoat, a winter coat, reading, holding a sword or a lantern) work.
- **A prompt that describes the character's look without the name picks up the character.** Unrelated subjects stay close to the base model, with stray pixels beside one or two.

## Time, start to finish

Expect about 45 minutes of machine time for one character LoRA from text prompts on a shared RTX A6000: roughly 20 minutes to make and check 128 sprites, 15 to train 2,000 steps, and 5 to render checkpoint sheets and measure drift. A 300-sprite set takes longer to render, about a minute per eight sprites. Smaller sets with fewer steps train faster. Review by eye and any extra runs (a second learning rate, a comparison between sets) come on top: each further training-and-test pass adds 15 to 20 minutes.

## Limits

- **Views must be in the data.** Popeye's back view is a front view.
- **The redraw decides the colours when the source has none.** Pooh's book drawings are uncoloured; the LoRA learned a golden bear with no shirt because the redraw prompt said so. A red-shirt Pooh would need the shirt in that prompt and in every caption.
- **Validation sets are small** (three sprites in the picture recipe, 15 in the five-outfit recipe). Treat the loss as a stopping rule, and make the decision from the sheet.
- **Rights are yours to check.** A character can be out of copyright in one country and not another, and names and likenesses can still be trademarks.
