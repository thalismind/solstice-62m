# The Solstice training data

This page covers what the Solstice training sets look like, how big they were for each release, what more data bought, how sprites are captioned, and what kinds of sprites hurt a model. It is written for anyone building a data set to train Solstice from scratch or to fine-tune it.

Every number here was measured on our data or runs unless it says "estimate", "policy" (a rule we follow, judged by eye but not measured as a loss) or "not measured".

## Contents

- [Sprite format](#sprite-format)
- [Designs and sprites](#designs-and-sprites)
- [Data set sizes by release](#data-set-sizes-by-release)
- [How many designs are enough: the knee](#how-many-designs-are-enough-the-knee)
- [Duplicates](#duplicates)
- [Held-out splits](#held-out-splits)
- [Captions](#captions)
- [Colour and transparency](#colour-and-transparency)
- [Framing: centring and size](#framing-centring-and-size)
- [What hurts](#what-hurts)

## Sprite format

- **32×32 RGBA, drawn at 32 px.** Every sprite is native pixel art at its real size, with one art pixel per image pixel. A grid check on every candidate rejects art whose true pixel grid is coarser than 1×. Downscaled art passes that check (it has no coarser grid), so it has to be caught by eye (see [What hurts](#what-hurts)).
- **Binary transparency.** Each pixel is either opaque or fully transparent.
- **Indexed colour.** The pack stores each sprite as a palette of up to 255 colours plus an index image. The beta's (d62-1211) pack of about 424,000 sprites is a 172 MB compressed array plus 270 MB of per-sprite records (captions, design, split, source, flip flag).

## Designs and sprites

A **design** is one subject as written in one design prompt. A design's **sprites** are its separate drawings: different seeds, poses, colours or framings of the same subject. In the d62 training set, the median design has 4 sprites, 21,206 designs have exactly one sprite and 1,380 have two.

**Designs, not sprites, are what teach the model to generalise** (see [the knee](#how-many-designs-are-enough-the-knee)). A mirrored sprite is the same design: horizontal flips double the pixel variety the model sees, but they add no designs. Don't spend drawing effort on mirror images. Direction-specific art (back views, side views) still has to be drawn, because a flip turns left into right but never front into back.

**Variation follows frequency** (policy). The more often people will prompt for a subject, the more distinct versions of it the set should hold:

- **Common subjects** (people, creatures, animals, everyday objects, weapons, food): keep every sprite that differs by eye. Siblings that change clothing, colour, hair, pose or framing are variety, not duplicates.
- **Rare concepts** (a subject with no other example in the set): 20-40 of the most distinct sprites per concept, spread over views, colours and framings, is our target. Draw them from several different prompts with a few images each, not from one prompt many times.
- **Crowded groups are variety.** Image-similarity measures over-group people and patterned designs. Don't trim crowded designs by similarity.

## Data set sizes by release

| Release | Training sprites | Training designs | Steps at batch 256 | Result |
|---|---:|---:|---:|---|
| r80-1202 | about 227k | not recorded | 176.5k (released at 168k) | held-out designs 0.1238 on its own split. The final checkpoint memorised (0.1276) |
| l62-1204 | about 300k | about 45k | 250k | held-out designs 0.032 below a Nyx-36M baseline on the same split. Binding about 0.80 against about 0.55 for the run before it |
| d62-1211 (beta) | **421,181** (423,907 with held-out) | **86,659** | 280k | held-out designs 0.0887 at 210k on its own split. Train/held-out gap 0.0016-0.0020 through 140k. Released: EMA at 268k, held-out designs 0.0854 |
| d62-1224 (Solstice 62M 1.0) | nearly three times the beta's | — | 336k | held-out designs 0.0803 for the 0.9995 EMA at 332k on its own new split. Released: slow EMA at 332k |

Loss levels on different held-out splits can't be compared across rows. The gains between releases also mix data with other changes (layout, captions, schedule), so this table shows scale, not cause.

**For a fine-tune or a LoRA** you need far less. A LoRA works with anything from 20 to 10,000+ sprites (see [fine-tuning.md](fine-tuning.md)).

**Small data memorises.** With 4,299 designs (27,642 sprites), held-out design loss bottomed at 12k steps (about 110 passes per sprite) and then rose while training loss kept falling. With 8,506 designs it was still improving at 24k steps. More designs move the memorisation point later. For a size comparison, l62 ran about 213 passes per sprite over ~45k designs and d62 about 170 passes over ~87k designs.

## How many designs are enough: the knee

We trained the l62 layout (61.6M) on 1/8, 1/4, 1/2 and all of one training set, cutting whole designs (every sprite of a kept design stays) and keeping the held-out set fixed. Each run had 24k steps, the same recipe as the long runs, and flips on.

| Share | Designs | Sprites | Held-out designs at 24k |
|---|---:|---:|---|
| 1/8 | 4,299 | 27,642 | 0.1262 (best 0.1212 at 12k, then rising: memorised) |
| 1/4 | 8,506 | 57,563 | 0.1107, still improving |
| 1/2 | 17,041 | 114,008 | 0.1047, still improving |
| all | about 34k | 225,869 | 0.1009, still improving |

A power-law fit through the four points:

    held-out design loss ≈ 0.0959 + 16.5 × designs^−0.775

| Designs | Predicted held-out design loss |
|---:|---|
| 34k | 0.1009 (measured) |
| 70k | about 0.0988 |
| 100k | about 0.0981 |
| floor | about 0.096 |

**The knee is about 90,000 designs at this model size:** past it, each doubling of the design count buys less than 0.001 of held-out loss. An earlier three-point fit put it at about 70k, and was superseded when the fourth run landed (the three-point fit predicted 0.1014 for the full run; it measured 0.1009). The same four runs fitted against **sprite** count put the knee near 815,000 sprites, but the design fit is the cleaner one.

What this means in practice:

1. **Distinct designs drive generalisation, not sprite count.** Below the knee, new designs are the best thing you can add. A ~45k-design set (l62) was still on the steep part of the curve.
2. **Past ~100k designs, a bigger model is the next lever, not more data.** An earlier grid found 36M, 80M and 160M models within about 1% of each other at 24k steps on ~200k sprites. That grid was data-limited, so it says little about model size above the knee.
3. d62 trained on 86,659 designs, at the knee. Its held-out loss fell at every eval up to 210k, where l62 (about 45k designs) had been flat at full learning rate from 96k to 210k. That fits the fit, but the two runs also differ in layout, captions and schedule, so it isn't a clean test.

**Limits of this result.** Four points, three fitted parameters, a 24k-step budget per run, one model size and one data mix. Whether the ~0.096 floor is set by the data or by the model at this size is still open.

## Duplicates

Within a design, two sprites count as duplicates only if they match nearly pixel for pixel **and** in colour:

- RMS difference per sprite pixel under 0.14, allowing a shift of up to 2 px or a mirror, **and**
- mean colour within 0.035 per channel, **and**
- every member of a group matches every other member (complete linkage).

Different colours of one design are never duplicates: they teach colour-word binding. We cap each duplicate group at 3 sprites. On l62's set this found 3,169 groups holding 7,397 sprites, and the cap dropped 432. Clustering-based thinning (k-means, farthest-point) was tried first and rejected by eye, because it grouped different designs and colours together. Run the check on every large generated batch: several images drawn from one prompt make the most copies.

**Fill thin designs instead of keeping copies** (policy). Drawing new variants of single-sprite designs, starting with common subjects, adds variety that duplicates don't.

## Held-out splits

- **Held-out designs:** whole designs that never appear in training. For d62, 634 designs (2,555 sprites). This is the main generalisation measure, and no design is in both training and this split.
- **Held-out sprites:** single unseen sprites of designs that are in training. For d62, 171 sprites from 140 designs.
- **Leak check:** held-out sprites are checked against training sprites for exact-pixel and near-duplicates, and leaks are removed.
- **Freeze the split when comparing runs.** When a split changes between runs, earlier held-out sprites can end up in the next training set. In one case, 73 of an older run's 1,108 held-out design sprites (16 of its 179 designs) were in the next run's training data. That made the two runs' held-out numbers incomparable.

## Captions

**Every caption is written by eye** from the sprite itself: what is drawn, not the prompt it was made from, a file name, or another data set's label.

- **Say:** the subject, its parts, colours, materials, pose or action, the **view** (front, side, back, three-quarter) and **which way it faces** (facing left or right), counts that are visible (fingers, legs, pips), and any readable text, in quotes.
- **Leave out:** proper nouns (character names, brands, franchises; a place name tied to an object such as "greek yogurt" is fine), booru-style tags, the generator or source, and the word "centred". Describe people by visible features (skin, hair, clothing), never by ethnicity.
- **Length:** full captions are 12-25 words (5th to 95th percentile).

**Four caption forms, mixed in training.** Each training sample uses one form of its sprite's caption. The trainer draws them in this order (the empty draw comes last and overrides the others):

| Form | Share of samples (d62) | Example |
|---|---:|---|
| Full caption | 63% | "red potion bottle with a cork stopper and a white label, front view" |
| Design row (`p_row` 0.15): the first comma clause | 13.5% | "red potion bottle with a cork stopper" |
| Short form (`p_short` 0.15): a 1-5 word name cut from the caption. A quarter are the head noun phrase, a quarter the head with "a"/"an", half the tail | 13.5% | "red potion bottle" |
| Empty (`p_empty` 0.1) | 10% | "" (trains the unconditional branch for classifier-free guidance) |

- **Why short forms:** the previous model followed bare names ("red potion bottle") worse than descriptive prompts, judged by eye on bare-name sheets. With short forms, 18.8% of samples carry a caption of five words or fewer, against 7.8% without them. Their effect on held-out loss alone: not measured.
- **Mirrored captions:** a flipped sprite is trained on its caption with left and right swapped. That only works if the captions say which way things face.
- **Caption quality matters.** l62's switch to by-eye captions came with held-out text gain staying flat at about 0.023, where the previous run's fell to 0.015, and binding rising from about 0.55 to about 0.8. The data set grew at the same time, so the two effects are not separated.
- **Check probe coverage before a run.** For every eval prompt, count the training captions that match both its subject and its attribute (direction, view, count). If a probe asks for "side view" crates and almost no crate caption says "side view", fix the data, not the model. Turnarounds (front/side/back of one subject) failed on our models largely because too few captions carried view words.
- **Counts must be stated to be learned.** Of 1,227 hand sprites in our set, only 12.5% stated a finger count, and miscounted fingers were a visible failure. The fix is in the data: more hand sprites with by-eye finger counts, and a frozen set of held-out hand designs to measure it.
- **The same caption on different sprites is a captioning error.** Each sprite gets its own description.

## Colour and transparency

- **Keep the sprite's real colours.** Don't flatten gradients, opalescent or rainbow colouring that the caption describes.
- **Clean keyed backgrounds.** Sprites whose transparency came from keying out a magenta background are cleaned: near-magenta pixels (largest channel distance from (255, 0, 255) at most 40) touching transparency or the image edge are cleared. Sprites with real alpha are never cleaned this way. Stray magenta fringes that survive get flagged by eye and repaired or redrawn.
- **Palette size.** We prefer 5 or 6 bits per channel with similar colours merged. That is a preference: its effect on training is not measured. At inference, palette quantization of the output is recommended (see the main [README](https://huggingface.co/ThalisAI/solstice-62m-pixel-art)).

## Framing: centring and size

- **Sprites should be centred** in the 32×32 frame, with the subject whole (policy). Portraits cut at the frame edge and off-centre subjects are kept only when they are drawn that way on purpose.
- **Sprite size is learned.** Ordinary training sprites are about 26 px tall. A LoRA trained on sprites about 20 px tall learned to shrink subjects, and starting those captions with "small" (largest side 19-24 px) or "tiny" (18 px or less) kept the size. The same words help in a base data set.

## What hurts

The training data was curated, and the people depicted are adults. Blurry, downscaled or cut-off art teaches the model the same flaws, so it is worth removing; the captions are written by eye so that counts, facing and colours match the pixels.

**Text and letters:** readable text is captioned (quoted or "with text") and sprites that contain it are never mirrored, so the writing stays readable.
