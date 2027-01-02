# Graph-vector shading: pixel replication and shared gradients

*Supplement to [Graph-vector shading](README.md). [CPU code](shading_replication.py) · [Measurements](replication-measurements.csv) · [32 → 64 pairs](replication-pairs.csv) · [Geometry](replication-geometry.csv) · [Tests](test_shading_replication.py)*

Take a small made-up sprite and turn every pixel into a 2 × 2 block of the same colour. The drawing is the same, only twice as large. Do the losses on the [main page](README.md) still ask for the same correction?

**The plain pixel loss does, if the four copies of a pixel move together.** So do the graph's colour contacts on this sprite. The weighted pixel loss, the extra outline weight and the inward shading profiles don't: they treat edges by thickness in pixels, and the edges are now twice as thick. Two opposite errors inside one block can cancel out completely.

**No model was trained or run, and nothing was drawn or judged by eye.** We measured gradients on one made-up 32 × 32 panel and its enlarged copy. This is a check of how the losses add up, not advice for sprites of any size.

**Follow-up:** [Measuring width and depth in source pixels](width.md) gets the shared gradient back on exact copies by widening the edges and reweighting the profiles. It also shows how looking at every second pixel can miss an error.

## Three ways to get a larger sprite

| Way | What happens to the drawing | Tested |
|---|---|---|
| **Repeated pixels** | Each pixel becomes a 2 × 2 block. Same picture, lines twice as thick | **Here** |
| **Transparent padding** | The pixels stay as they are, with empty space around them | In [an earlier supplement](padding-support.md), not here |
| **A sprite drawn at the larger size** | New pixels, with its own one-pixel lines and details | **Not tested** in either |

The first two are not stand-ins for the third, or for each other.

## What we measure

A *gradient* says how the loss changes when one output value changes. Training follows it, so it shows which correction a loss asks for. Its *length* (L2 norm) is the size of that correction. We measure it in two ways on the enlarged panel:

- **Independent outputs:** all four copies can change separately.
- **Shared source:** the four copies must change together, as if they were still one pixel. Their four derivatives are added up. That is the ordinary chain rule, not a new method.

**One pixel by hand.** Make one pixel on the straight outer edge ⅛ too blue. In the weighted pixel loss, the gradient there is 2 × weight × error ÷ number of values.

- **32 × 32:** the weight is 1.5 (an edge pixel), with 4 × 32 × 32 = 4,096 values: 2 × 1.5 × ⅛ ÷ 4,096 = **0.0000916**.
- **64 × 64:** there are 16,384 values. The two outer copies are still edge pixels: 2 × 1.5 × ⅛ ÷ 16,384 = 0.0000229 each. The two inner ones aren't, so their weight is 1: 0.0000153 each.
- **Sum of the four:** 0.0000763, or **5/6** of the original. With equal weights it would have been exactly the same.

## The two gradients in symbols

At `t = 1`, write `r` for predicted velocity minus target velocity. The clean estimate is `target − r`. Differentiating with respect to `r` is the same as differentiating with respect to predicted velocity. Hold the target fixed.

- **Independent:** `g₆₄ = ∇L₆₄(r₆₄)`. Each of the 64 × 64 × 4 entries can change separately. We measure the L2 norm over all of them, including transparent pixels.
- **Shared:** let `R` copy each channel entry into a 2 × 2 block. Changing the source by `u` changes the outputs by `Ru`. Since `⟨g₆₄, Ru⟩ = ⟨Rᵀg₆₄, u⟩`, the source derivative `h = Rᵀg₆₄` is the **sum**, not the average, of each block, separately per channel.

For the plain pixel loss, mean squared error or MSE (`P`), repeating the error gives `g₆₄ = Rg₃₂ / 4` because there are four times as many entries in the mean. Four copies of a quarter give half the L2 norm, but `RᵀR = 4I` gives `h = g₃₂`. We compare the full fields: even equal lengths needn't mean equal corrections.

## One panel, six paired edits

One synthetic 32 × 32 straight RGBA panel in [−1, 1], with transparent background (zero RGB, alpha −1). An opaque rectangle occupies rows 10–19 and columns 9–22, inclusive and zero-based. Its one-pixel ink frame is grey −0.875. The 8 × 12 fill is grey −0.25 left of column 16 and +0.25 from there on. Opaque alpha is +1.

Add ⅛ blue at (row, column) `(14,15)` beside the shade change, `(11,13)` on fill next to ink, `(10,13)` on a straight outer edge or `(10,9)` at a corner. The fifth edit subtracts ⅛ alpha at `(10,13)`. Test each alone and all five together (`mixed`). Copy **both target and edited image** to 64 × 64 and rebuild the masks and comparisons from that target. Two additional controls below aren't copies. No seeds, exclusions or visual scoring. These are numerical checks on one made-up design, not independent samples for confidence intervals.

We use the [original losses](README.md#how-it-works): `G` compares signed OKLab steps at contacts, `V = S + I + H` adds silhouette alpha jumps, fill–ink lightness jumps and inward lightness profiles, and `J = (G + V)/2`. One fill patch throughout (ink lightness below 0.2, maximum linked chroma gap 0.065). `B` is the [weighted pixel loss](README.md#how-we-compared-the-edits). `O` isolates an extra unit of RGB outline weight, with the gate on and the same target for both masks. In distillation the outline can instead come from a different endpoint.

## Results

A ratio of 1 means no change from 32 × 32.

All five edits together. Each ratio compares the same term at 64 and 32. The last column is `‖h − g₃₂‖₂ / ‖g₃₂‖₂`, **not** a difference of norms. Here `c = 32²/(HW)`.

| Term | Loss ratio | Output L2 ratio | Shared L2 ratio | Shared field error |
|---|---:|---:|---:|---:|
| P plain MSE | 1 | 0.5000 | 1 | 0 |
| B weighted MSE | 0.8750 | 0.4381 | 0.8565 | 17.68% |
| O extra outline | 0.6250 | 0.3953 | 0.6374 | 39.53% |
| B+O | 0.8194 | 0.4201 | 0.7996 | 22.70% |
| G contacts | 1 | 0.7071 | 1 | 0 |
| S silhouette | 1 | 0.7071 | 1 | 0 |
| I fill–ink | 1 | 0.7071 | 1 | 0 |
| H profiles | 0.9380 | 0.5703 | 0.9370 | 6.31% |
| V | 0.9989 | 0.7067 | 0.9998 | 0.47% |
| J | 0.9994 | 0.7080 | 1.0001 | 0.31% |
| B+J | 0.9693 | 0.6847 | 0.9889 | 2.34% |
| B+cJ | 0.4013 | 0.1935 | 0.2997 | 71.14% |

### Why the boundary changes

`B` and `O` divide by `4HW`, not the sum of weights. A repeated residual gives the same shared derivative only if its mean child weight equals its original weight. The ink doubles in thickness but the masks don't. `B` uses a 3 × 3 ring on both sides of the silhouette. `O` counts opaque pixels with at least one exposed cardinal side. Opaque area went from 140 to 560 pixels, ring size from 96 to 192 and outline size from 44 to 92.

| Single edit | B shared ratio | O shared ratio | B+O shared ratio |
|---|---:|---:|---:|
| Contact or fill blue | 1 | inactive | 1 |
| Edge blue | 5/6 | 1/2 | 0.70 |
| Corner blue | 11/12 | 3/4 | 0.85 |
| Edge alpha | 3/4 | inactive | 0.75 |

On the straight edge only two children keep the RGB boost: the mean weight falls from 1.5 to `(1.5 + 1.5 + 1 + 1)/4 = 1.25`. At the corner three keep it. No single multiplier can restore the edge and the interior together. With all edits, the cosine between shared and original gradients was 0.99377 for B and 0.98058 for O.

### Why contacts and profiles differ

For all six pairs, `P`, `G`, `S` and `I` recovered the original shared fields, including inactive zeros. Contacts doubled from 8 to 16, silhouette sides from 48 to 96 and fill–ink sides from 40 to 80. Each active side endpoint here got two half-derivatives rather than four quarters. That gives an output norm ratio of `1/√2` on these active cases, not a general rule where several sides meet. Corner blue activated neither G nor V: the corner ink touches no fill along a side.

`H` compares the **first** fill cell with every later cell along an inward ray. A run of length `n` had `n−1` comparisons. The copy has `2n−1`: one new comparison with the origin's twin contributes zero along shared changes, and every old depth occurs twice. The two parallel rays have equal votes in the ray mean. The shared contribution therefore scales by `2(n−1)/(2n−1)`: **22/23 horizontally, 14/15 vertically** (`Hx`, `Hy`). Rays went from 40 to 80 and depth samples from 344 to 1,456. The factors differ, so direction can change too. Mixed H cosine was 0.9999944. The alpha jump dominates mixed V; on fill blue alone V's field error was 3.30%.

### Why the padding correction fails

[Transparent padding](padding-support.md) with a full halo kept the drawing and error fixed. Going from 32 to 64 quartered B's gradient while leaving J's unchanged in object coordinates. Weighting J by ¼ restored their **relative** strength. At the frame even padding can add a new derivative.

Replication quadrupled the number of erroneous entries. Compare `‖∇J‖₂ / ‖∇B‖₂` for the mixed case, taking norms **after** combining the terms:

| Weight on J | 32 | 64 independent outputs | 64 shared source |
|---|---:|---:|---:|
| 1 | 7.127 | 11.515 | 8.321 |
| 32²/(HW) | 7.127 | 2.879 | 2.080 |

The area factor changes the loss, not the rule for summing derivatives. Neither 64 ratio returns to 7.127.

## Detail that a shared change can't reproduce

These controls exist **only at 64**. We differentiate `L₆₄(r₆₄ + Ru)` at `u = 0`. This tests a common change to four children at their current values. There is no matching 32 px example.

| Control | Term | Output L2 | Shared L2 |
|---|---|---:|---:|
| Opposite blue errors | B | 3.237e−5 | 0 |
| | O | 2.158e−5 | 0 |
| | G and V separately | 0 | 0 |
| Erased glint | B | 1.586e−4 | 1.586e−4 |
| | G | 0.11377 | 0.06231 |
| | V | 6.277e−4 | 6.277e−4 |
| | O | 0 | 0 |

**Opposite errors.** Change blue by +⅛ and −⅛ at `(20,26)` and `(20,27)`, the two outer children of one edge pixel. Both have the same weight. Their losses add, but their derivatives cancel exactly in the block sum. A common step can't brighten one and darken the other. G and V were already zero: this outer ink no longer touches fill, and alpha didn't change.

**Glint.** Set just the target child at `(28,30)` to grey +0.5 and leave its estimate at −0.25. This adds four contacts and a second swatch pair. All five predicted colours there are equal. For the two contacts inside the block, equal and opposite graph derivatives cancel in the sum. Two contacts cross into other blocks, leaving a response that can't identify the child. This is a different error size and channel count, not a ranking against the blue edits.

These derivatives describe stipulated output variables, not network parameters. They don't establish a training coefficient, learning behaviour or visual quality, and say nothing about sprites drawn at another size. Neither [trainer](README.md#how-it-works) uses the shading losses.

## CPU replay

From the repository root with Python 3.10+, PyTorch, NumPy and pytest. Choose a new output directory. No downloads, weights or input images are needed.

```sh
d=research/graph-vector-shading
python "$d/shading_replication.py" replication-results
python -m pytest -q "$d/test_shading_replication.py"
```

The script writes the three linked CSVs: 14 inputs, 210 term measurements, 90 paired comparisons. Blanks mean zero denominator. `out_rms` divides the output norm by `√(4HW)`; nonzero counts include channels. `shared_support_xor` counts changed nonzero locations, and `out_vs_uniform_l2` measures the distance to `Rg₃₂/4`. The script checks float64 block sums against differentiation through nearest replication (float32, one CPU thread; maximum L2 discrepancy here `4.20e−9` rounded up). Tests recompute the tables with tolerance for floating-point differences and check the full fields, not just their lengths.

## Sources and related work

We used [Solstice's pixel weights](../../solstice_data.py), [velocity mean](../../train_model.py), [outline rule](../../distill.py), [shading losses](graph_vector_shading.py) and [OKLab conversion](../../palette.py) following Björn Ottosson. See the [main credits](README.md#sources). The panel and replication checks are ours. These related works distinguish operations that can look similar; we didn't run or port their code.

- Nichol and Dhariwal, [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672): the [MSE term](https://github.com/openai/improved-diffusion/blob/1bc7bbbdc414d83d4abf2ad8cc1446dc36c4e4d5/improved_diffusion/gaussian_diffusion.py#L742) [averages all nonbatch dimensions](https://github.com/openai/improved-diffusion/blob/1bc7bbbdc414d83d4abf2ad8cc1446dc36c4e4d5/improved_diffusion/nn.py#L86-L90). By contrast, Kumari et al., [Multi-Concept Customization of Text-to-Image Diffusion](https://arxiv.org/abs/2212.04488), restrict supervision to valid regions after resizing. Their [instance loss](https://github.com/adobe-research/custom-diffusion/blob/7c19c9a7820d07389f5390e09d7b85d702bafd7b/src/diffusers_training.py#L978-L995) divides by mask sum, unlike B.
- Hoogeboom, Heek and Salimans, [Simple diffusion](https://arxiv.org/abs/2301.11093), §3.2: downsample predicted and target noise to evaluate losses at multiple scales. That's a forward operation, not the backward sum here. Esser et al., [Scaling Rectified Flow Transformers](https://arxiv.org/abs/2403.03206), Eq. 23, shift time with resolution using uncertainty for a constant signal. We fix time; copies aren't independent noisy observations.
- Mathieu, Couprie and LeCun, [Deep multi-scale video prediction beyond mean square error](https://arxiv.org/abs/1511.05440), Eq. 6: compare magnitudes of spatial differences. Our contacts compare signed steps. Neither spatial difference is itself the derivative of the loss measured here.
