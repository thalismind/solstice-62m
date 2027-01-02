# Graph-vector shading for pixel art

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

If swapping two neighbouring colours and tinting the whole sprite cost the same under the pixel loss, can a shading loss tell the edits apart?

**Yes.** Across 926 matched pairs from 1,000 Solstice priors at 32 px, the swap cost more than the tint in **96.2%** of pairs with the graph term, **89.6%** with the joint loss and **71.9%** with the vector term. Neither term noticed a detached extra pixel.

We used previously generated sprites and measured how the losses responded to synthetic edits on CPU. We didn't train a model or judge which edit looks better.

![A two-shade rectangle, then a neighbouring colour swap, a moved edge and a detached dot. Orange boxes mark the edits.](edits.png)

*Illustration from the [synthetic ramp](ramp.png), enlarged and cropped. The graph compares colours where they touch. The vector term also checks changes along the outline. Neither looks for new shapes far from the target.*

**Supplement:** [Gradient normalization and local ramps](prior-gradients.md) tests transparent padding and one-pixel peak erasures on 35 public priors, with exact PNG hashes and a CPU replay.

**Supplement:** [Unsigned profiles across traced seams](seam-profiles.md) tests how gradients respond to changes in band spacing and endings on the same 35 public priors. These profiles differ from the signed rays below.

**Supplement:** [Transparent padding and gradient support](padding-support.md) shows why a transparent border and a frame-touching edge give different gradients for the same edit.

**Supplement:** [Pixel replication and shared gradients](replication.md) turns every pixel of a made-up panel into a 2 × 2 block and checks which losses still ask for the same correction.

**Supplement:** [Width and depth in source pixels](width.md) changes the edge and profile rules so that exact copies give the original correction back, and shows what skipping pixels can miss.

**See also:** [Material-specific adjacency](../material-specific-adjacency) checks on synthetic panels how a shared colour average carries a gradient from one material to another.

**See also:** [Nearest-palette reversal](../nearest-palette-reversal) checks when the palette penalty in step distillation pulls a pixel towards the wrong colour. [Palette margin](../palette-margin) compares masks and margins for that penalty.

## Background

Solstice learns red, green, blue and alpha (RGBA) pixels. In step distillation, an optional penalty measures how far a pixel is from the nearest colour in the teacher's sprite. Swapping two shades already in that palette costs nothing under that penalty alone. The ordinary pixel loss still sees the swap.

A long border between two materials can be the most frequent colour pair in a sprite. A short border inside a brass buckle can matter more for its shading. We compare the steps between shades within each patch and give short and long borders a vote. The second term checks how the shading changes as you move inward from an edge.

## How it works

[`graph_vector_shading.py`](graph_vector_shading.py) exposes two functions:

```text
shading_terms(clean, target, *, ink_l=0.2, chroma_gap=0.065)
add_shading(velocity_loss, zt, velocity, t, target, *, graph_weight=0., vector_weight=0.)
```

`shading_terms` takes matching straight RGBA tensors `[B, 4, H, W]` in `[-1, 1]` and returns `Shading(graph, vector)`, two batch means. Call it outside autocast. Only the **detached target** decides which pixels to compare. Gradients flow through the clean estimate.

1. **Find patches.** Convert RGB to OKLab, lifting black slightly to keep its derivative finite. Target alpha above zero in the input range means visible. Visible pixels with lightness below `ink_l` are ink. Link side neighbours in the remaining fill if their distance in the two colour axes `(a, b)` is at most `chroma_gap`. Each connected patch is a guess at one material.
2. **Graph (`G`).** At each linked contact between distinct swatches, compare the signed OKLab step in the estimate with the step at the same positions in the target. Square the residual and sum the three channels. Average over contacts of each swatch pair, then equally over pairs in a patch, then over contributing patches. Repeated contacts don't drown out a short pair. This isn't a global histogram or a comparison of sorted shade means.
3. **Vector (`V`).** Treat each exposed pixel side as a unit segment. Sum three errors: the alpha jump across the silhouette (including the canvas edge), the lightness jump from fill to ink, and the lightness profile inward from a fill boundary. For the profile, compare the first fill pixel to **every** depth along the straight run of links. Stop at a break. Average squared signed-step residuals separately over silhouette and ink contacts; for profiles average over depths, then segments, then contributing patches. Missing groups contribute zero.

`add_shading` returns the caller's loss unchanged when both weights are zero. Otherwise it evaluates `clean = zt − t × velocity` and adds `graph_weight × G + vector_weight × V` before gradient accumulation, without dividing by `t²`. `t` is a scalar or one value per image.

- **Base training:** the velocity target is `noise − x₀`. Compare the clean estimate with `x₀`.
- **Step distillation:** the velocity target is `(zt − teacher endpoint) / Δt`. Pass only final-interval samples to the auxiliary, with `Δt = t` and the detached teacher endpoint as target, not the original sprite. Earlier endpoints still contain noise. The caller must select the interval.

Neither trainer calls the helper. There is no training flag or sampler change.

## How we compared the edits

[`evaluate_shading.py`](evaluate_shading.py) works on existing sprites. It uses binary coverage and sets hidden RGB to zero in `[-1, 1]`. It makes one deterministic pair per image where possible, without consulting the graph. The edits use no randomness.

- **Swap:** list horizontal then vertical pairs of visible neighbours. Sort by the absolute difference in mean RGB, dropping zero steps. Take the middle pair (upper middle for an even number) and exchange its colours. This preserves the palette.
- **Tint:** move all visible colours the same fraction towards white or black, whichever gives the larger weighted squared change at full strength. Scale the fraction to match the swap's baseline loss, requiring a fraction below one. This preserves brightness order, not the palette.

For target `x` and edit `y`, fix `t = 1` and `zt = 0`. The target and predicted velocities are `−x` and `−y`. The baseline `B` is `mean(channel_weights(x) × (y − x)²)` over all `4HW` elements. RGB weights are 1 on the sprite and 0.15 off it, plus 0.5 on the silhouette ring. Alpha gets 1 plus 1 on that ring. No extra outline or palette penalty.

| Score | Loss | What it tests |
|---|---|---|
| `baseline` | `B` | Weighted velocity MSE |
| `graph` | `B + G` | Add local colour steps |
| `vector` | `B + V` | Add outline, ink and inward profiles |
| `joint` | `B + (G + V) / 2` | Split the same coefficient between both terms |
| `graph_only`, `vector_only` | `G`, `V` | Isolate each addition without the baseline |

For each score we recorded the loss and the L2 norm of its gradient with respect to predicted velocity. We required both edits, finite results and a baseline match. For matching and ties we used `math.isclose` (relative `1e-6`, absolute `1e-12`). We kept ties in the denominator and used the same pairs for all scores.

## Results

### 32 px Solstice priors

All 1,000 priors loaded and both edits were possible on every image. We excluded 74 of 1,000 pairs (7.4%) because their baseline losses didn't match within tolerance. The largest absolute baseline gap before exclusion was `2.91e-10`. There were no other exclusions. The table shows **how often the swap cost more** and the **median paired difference** (swap minus tint) for the 926 matched pairs.

| Loss | Swap cost more | Median difference |
|---|---:|---:|
| Baseline | 0/926 (0%) | 0 |
| + graph | 891/926 (**96.2%**) | 0.0000888 |
| + joint | 830/926 (89.6%) | 0.000138 |
| + vector | 666/926 (71.9%) | 0.000128 |

The baseline tied by design. The augmented losses had no ties: in the remaining pairs the tint cost more. Graph put the swap higher most often, even though joint gave the largest median difference.

**Matching the losses didn't match the gradients.** The swap had the larger velocity gradient norm in 184/926 pairs (19.9%) for the baseline and 660/926 (71.3%) for joint. All recorded losses and gradient norms were finite. A gradient norm isn't a judgement of the picture.

[Aggregate measurements](measurements.csv) give median differences and higher/tied/lower counts and percentages for losses and gradient norms. `half_sum` is the isolated `(G + V) / 2` loss. Averaging gradient norms wouldn't give the norm of that combination. Percentages are rounded separately. These results describe the priors, not a random sample or a blind holdout. No uncertainty intervals were recorded.

### What the terms missed

We checked each control on all 1,000 loaded images, without matching it to a tint. The responses below held throughout. The last two columns are the **isolated** terms.

| Control | Baseline | Graph | Vector |
|---|---|---|---|
| No edit | Zero | Zero | Zero |
| Change RGB behind transparency | Positive | Zero | Zero |
| Exchange alpha across one silhouette edge | Positive | Zero | Positive |
| Add a pixel with no side touching the sprite | Positive | Zero | Zero |

The graph only checks colour at target contacts. The vector term sees a moved edge because that changes a target alpha jump. A detached fleck changes none of those jumps. **Keep the pixel loss** if such marks matter.

## Synthetic checks

The [CPU tests](test_graph_vector_shading.py) use fixed arrays. Their numerical assertions are separate from the measurements above. Three sizes of one glint fixture are not independent trials.

| Setting | Checks | What the assertions show |
|---|---:|---|
| Velocity loss and final teacher interval | 2 | Zero weights preserve the baseline. Weighted terms add separately, with finite velocity gradients and no target gradient. The teacher endpoint can differ from the source. |
| Two-shade ramp and flat patch | 2 | Both terms rank reversal above flattening above identity. A new interior mark in a flat patch changes only the vector term. |
| Adjacent materials | 2 | A red/blue seam stays separate. Touching grey surfaces can give a false ramp. |
| Ink, alpha and hidden RGB | 2 | Ink contrast and silhouette changes affect the vector term, not the graph. Neither term responds to RGB behind transparent target pixels. |
| Small glint at 16, 32 and 64 px | 3 | Both terms notice a lost glint. In the graph, the short patch gets the same vote as the long one. |
| Empty target, single pixel and distant fleck | 1 | A canvas edge counts. Both terms miss a new dot away from the target outline; the baseline catches it. |
| Streamed synthetic PNG and matched control | 1 | File and inline scores agree. At matched baseline error, each augmented loss scores the swap above the tint on this fixture. |

## How to run

### Audit the recorded results

The [manifest](manifest.jsonl) and [per-image scores](scores.jsonl) cover only the original 32 px priors. We put both files in prompt order, made PNG paths relative and renumbered `row` to match the one-based manifest line number. The scores are unchanged. The prior PNGs aren't included. To reproduce the [summary](summary.json) from the scores, run from the repository root with Python 3.10+ (standard library only, no PNGs or weights needed):

```sh
d=research/graph-vector-shading
python "$d/summarize_shading.py" "$d/manifest.jsonl" "$d/scores.jsonl" > replay.json
diff -u "$d/summary.json" replay.json
python "$d/test_graph_vector_shading_summary.py"
```

An empty diff means the summary matches. The [summary tests](test_graph_vector_shading_summary.py) also check every row of [measurements.csv](measurements.csv) against the replay. This verifies the aggregation, not the generation of the original PNGs.

### Try the synthetic ramp

Run from the repository root with Python 3.10+. The CPU checks and scoring need no weights or GPU.

```sh
python -m pip install torch numpy pillow pytest
python -m pytest -q research/graph-vector-shading
printf '%s\n' '{"source":"toy","native":16,"path":"research/graph-vector-shading/ramp.png"}' |
  python research/graph-vector-shading/evaluate_shading.py > toy.jsonl
```

The last command writes the scores for six cases on the included ramp. Compare `cases.swap` and `cases.matched_tint`, checking `baseline.loss` first. Each score has `loss` and `grad_norm`. An impossible edit is `null`, not zero. Check `error` on rows and scores.

### Redraw the 32 px priors

We used the [Solstice 1.0 Regular teacher](../../configs/d62-1224.json) (slow EMA at step 332,000), not Turbo. The saved PNGs correspond to **every nonblank, non-comment line** of [`prior_prompts.txt`](../../prior_prompts.txt), in file order. Number the prompts from zero. Prompt `i` uses noise seed `i` and a five-digit filename (`00000.png`, `00001.png`, …). The trainer adds `pixel art, 32px, ` once. No trigger or LoRA.

Use a CUDA GPU with bfloat16 support and Hugging Face access to [T5Gemma-2B](https://huggingface.co/google/t5gemma-2b-2b-ul2). The encoder runs in bfloat16 and the teacher uses bfloat16 autocast. The teacher takes 30 uniform Heun steps from 1 to 0 (last step Euler), with self-conditioning and CFG 4 at `t ≤ 0.75`. The draw batch size is 50.

This command calls the public [`train_lora.py`](../../train_lora.py) prior routine directly. It doesn't train or download a prior set. Use a fresh directory because `draw_prior` skips existing PNGs.

```sh
python -m pip install -r requirements.txt
python - <<'PYTHON'
import json
from argparse import Namespace
from pathlib import Path
import torch
import train_lora as trainer

out = Path('shading-priors')
out.mkdir()
trainer.use_teacher(Namespace(model='d62-1224', checkpoint='', config='',
                              text_encoder='t5gemma', text_encoder_dtype='bf16',
                              text_device='cuda', precision='bf16'))
lines = trainer.PRIOR_PROMPTS.read_text(encoding='utf-8').splitlines()
prompts = [line.strip() for line in lines if line.strip() and not line.startswith('#')]
trainer.draw_prior(prompts, out, torch.device('cuda'), seed=0, batch=50)
with (out / 'manifest.jsonl').open('w', encoding='utf-8') as f:
    for i in range(len(prompts)):
        path = out / f'{i:05d}.png'
        print(json.dumps(dict(source='priors', native=32, path=str(path))), file=f)
PYTHON
```

**Reproduction limit:** The original draw filled a cache in stages and drew the last replacements in a smaller batch. The public file contains the final prompts, not the earlier batch composition. This command uses the same prompts, seeds and sampler settings, but we haven't verified byte-identical PNGs or identical percentages from a fresh draw. To check the original PNG bytes, compare `cat shading-priors/*.png | sha256sum` in filename order with `ad4c97021084b7ab8ba986388fd9c60a0306d68b93c8c5230f2e31981ebc6304`.

### Compare the edits

```sh
python research/graph-vector-shading/evaluate_shading.py < shading-priors/manifest.jsonl > scores.jsonl
python research/graph-vector-shading/summarize_shading.py shading-priors/manifest.jsonl scores.jsonl > summary.json
```

Read `sources.priors.swap_minus_tint.loss` in `summary.json`. `higher`, `tied` and `lower` are fractions. Check `coverage`, `control_losses` and errors alongside them. [`summarize_shading.py`](summarize_shading.py) checks for missing or duplicate rows and verifies the declared and observed sizes.

For your own 32 px SFW sprites, supply one JSON object per line, e.g. `{"source":"example","native":32,"path":"tile.png"}`. Use unique PNG basenames within a source. The evaluator alone also accepts inline `png_b64` instead of `path` and square PNGs up to 64 px. It never resizes. Output `row` starts at 1.

## Limits

Dark paint can look like ink, a hue shift can split a ramp, and a chain of similar colours can join different materials. A swap may cross ink or a material boundary. The tint preserves order, not colour. These edits probe sensitivity, not artistic correctness. The auxiliaries cannot replace the pixel loss.

A bigger penalty or gradient isn't evidence of better drawings. A model comparison would need matched training settings and blind human comparisons on held-out designs with the same prompts and seeds, counting lost marks and added flecks separately. There is no such comparison here.

## Sources

- **Inspiration:** An unreleased sprite-to-vector renderer. The losses and edit comparison are our own.
- **Colour coordinates:** Björn Ottosson, [A perceptual color space for image processing](https://bottosson.github.io/posts/oklab/), via [`palette.oklab`](../../palette.py).
- **Baseline:** Liu, Gong and Liu, [Flow Straight and Fast](https://arxiv.org/abs/2209.03003), for straight paths between data and noise in [`train_model.py`](../../train_model.py). Salimans and Ho, [Progressive Distillation](https://arxiv.org/abs/2202.00512), for teaching a shorter sampler from a longer one, adapted to rectified flow in [`distill.py`](../../distill.py). Both use the channel weights in [`solstice_data.py`](../../solstice_data.py).
