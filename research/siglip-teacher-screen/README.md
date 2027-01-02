# SigLIP teacher screen

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Would a frozen image encoder make a useful teacher for 32 px sprites? We asked whether changing a detail moves its patch features more than changing the background or the way we enlarge the sprite.

**Mixed.** Moving colours around, removing a door handle and erasing a wizard's hat band beat both controls in every view. Deleting a single contour pixel did so in just 16 of 40 views. Matching the same sprite across backgrounds looked perfect, but even flat silhouettes nearly always matched. **That's not enough evidence to use these features as training targets.**

**See also:** [Representation alignment (REPA)](../repa/README.md) explains a loss that uses such features as targets, and what it can't notice.

![The original sprites beside their silhouettes, shuffled colours, shifts, reflections, pixel deletions and individual edits](edits.png)

*Preview only. In the door row, `binding` swaps the window with a block of wood below it. The outline and the number of pixels of each colour stay the same. `handle` removes the handle instead.*

## What we tested

A teacher can provide a target vector for each patch of an image. If a change in background moves that vector more than a change in the drawing, matching the teacher could reward the wrong thing.

- **Encoder.** [SigLIP](https://arxiv.org/abs/2303.15343) (Zhai, Mustafa, Kolesnikov and Beyer) learns from image–text pairs. We used only the vision encoder of Google's [SigLIP Base, patch 16, 224 px](https://huggingface.co/google/siglip-base-patch16-224), through [Transformers](https://huggingface.co/docs/transformers/model_doc/siglip). We took the final `last_hidden_state` in evaluation mode, FP32 on CPU. Each patch gives 768 numbers. We didn't use the pooled output or text scores. The edits and tests below are ours.
- **Sprites.** Ten subjects, one preselected Solstice Regular drawing per subject from [RF-Edit](../rf-edit/README.md). We reused the [32×32 PNGs](../rf-edit/sources) and their [source seeds](../rf-edit/tests.json), not the RF-Edit outputs. These are development examples, not a random sample of artwork.
- **Views.** A pixel is visible if alpha exceeds 127. Fill the rest with dark or light grey (RGB channels 32 or 224), then enlarge to 224×224 with nearest neighbour or bicubic and scale RGB to [−1, 1]. That gives four views of each drawing. They share the same pixels and seed, so we report paired counts, not independent trials or confidence intervals.

This is a **SigLIP feature test**, not a DINOv2 result. SigLIP's 16 px patches form a 14×14 grid here, not the 16×16 grid of the [Solstice outer blocks](../../model.py). We didn't resample the features or train anything. Neither an alignment loss nor a handoff between teachers was tested.

## Which changes moved the features?

For each edit we measured cosine distance between the original and edited patch vectors at the same position. We averaged over **only patches touching a changed pixel**. To find them, expand the native change mask sevenfold and intersect it with the 16×16 patches, regardless of resize filter.

We used those **same patches** to measure changing only the background, switching only the resize filter, or shifting the original one native pixel right without realigning it. The numbers are medians across views. The last column counts views where the edit's distance strictly exceeded **both background and resize** in that view. The shift is a separate comparison.

| Edit | Edit distance | Background | Resize | Shift 1 px | Exceeded both |
|---|---:|---:|---:|---:|---:|
| Swap colour blocks | 0.367 | 0.059 | 0.207 | 0.176 | 16/16 |
| Remove door handle | 0.674 | 0.054 | 0.365 | 0.406 | 4/4 |
| Remove wizard hat band | 0.287 | 0.030 | 0.099 | 0.131 | 4/4 |
| Raise forearm | 0.393 | 0.207 | 0.271 | 0.301 | 3/4 |
| Delete one contour pixel | 0.146 | 0.147 | 0.177 | 0.246 | 16/40 |
| Delete one interior pixel | 0.421 | 0.052 | 0.238 | 0.281 | 23/40 |
| Mirror horizontally | 0.382 | 0.153 | 0.263 | 0.262 | 24/40 |

- **Colour placement mattered.** The swaps used two equal-sized opaque blocks on the door, knight, potion and wizard. The two accessory edits and the arm rotation each used just one drawing. A raw mirror moves details as well as reversing the pose, so it doesn't isolate facing direction.
- **One missing pixel depended on the sprite and the view.** We removed the darkest contour pixel or the most central pixel surrounded by eight visible neighbours. The contour edit beat both controls in all four views of the bookcase, door and wardrobe, but none of the chair, dragon, potion or sword. Interior deletions ranged from 2/10 with nearest neighbour on light grey to 8/10 with bicubic on dark grey.
- **Averaging the whole grid hid local changes.** Median distance fell to 0.006 for contour deletions and 0.008 for interior holes, versus 0.293 for switching resize. Background changes moved fully transparent patches (0.220) and partly covered ones (0.196) more than opaque interiors (0.086).

## Can it match the same drawing across backgrounds?

For each view we summed unit patch vectors weighted by the fraction of each patch covered by the sprite, then normalized the sum. We compared its cosine similarity to **the same drawing on the other background** against its similarity to every other drawing. Resize stayed fixed. The alternatives were either all on the query background or all on the opposite one.

Each cell counts views in which the correct match beat the strongest alternative. In parentheses: the median margin across **all** queries, including losses (correct similarity minus highest alternative similarity).

| Drawing | Alternatives on query background | Alternatives on opposite background |
|---|---:|---:|
| Original | 40/40 (0.446) | 40/40 (0.447) |
| Flat silhouette | 39/40 (0.233) | 40/40 (0.252) |
| Fixed shuffle | 37/40 (0.098) | 38/40 (0.116) |
| Original vs its own shuffle | 40/40 (0.539) | 40/40 (0.553) |

In the first three rows we used the same transformation throughout each comparison. Flattening paints every visible pixel grey. Shuffling permutes the visible pixels once per sprite and keeps that permutation across views. Both controls narrowed the margins but left matching easy. In the last row the only alternative was the query sprite's own shuffle. The shuffle itself can leave obvious artifacts.

**Matching an instance isn't recognizing a subject.** There was no second drawing of the same subject to recognize. These automatic scores don't tell us whether SigLIP understands a door handle or which edit looks better.

## How to run

From the repository root, [rebuild both tables](summarize_siglip.py) from [patch distances](distances.csv) and [retrieval pairs](retrieval.csv) with Python alone. No model or network is needed:

```sh
python research/siglip-teacher-screen/summarize_siglip.py
```

With NumPy and Pillow, [the screen script](siglip_teacher_screen.py) verifies the public source and edit hashes in [inputs.json](inputs.json) and recreates the preview. The [CPU tests](test_siglip_teacher_screen.py) use synthetic features and saved scores, not model weights.

```sh
python research/siglip-teacher-screen/siglip_teacher_screen.py --out runs/siglip
python -m pytest -q research/siglip-teacher-screen
```

**Optional: recompute the scores.** The recorded environment was Python 3.14.3, NumPy 2.5.5, Pillow 13.0.0, PyTorch 2.15.0, Transformers 5.24.1 and safetensors 0.8.0. Use the Hugging Face CLI to fetch just the pinned public config and weights. No Solstice weights or new sprite draws are needed.

```sh
hf download google/siglip-base-patch16-224 config.json model.safetensors \
  --revision 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed --local-dir runs/siglip-model
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python research/siglip-teacher-screen/siglip_teacher_screen.py --weights runs/siglip-model --out runs/siglip
python research/siglip-teacher-screen/summarize_siglip.py runs/siglip
```

The script checks both file hashes, saves each variant's four feature grids together and resumes from those files in the same output directory. Use a fresh directory if you change environments. Floating-point results can vary slightly across systems.
