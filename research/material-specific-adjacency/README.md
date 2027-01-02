# Material-specific adjacency

*Part of [Solstice 62M](../../README.md) · [Research](../README.md) · [Saved measurements](gradients.csv) · [Per-side results](sides.csv) · [Paired comparisons](comparisons.csv)*

If we change a stripe on one panel, can a shading loss push colours on the untouched panel even after we cut every contact between them?

**Yes. The panels can still share a colour average.** In one example, 39.40% of the combined squared gradient landed on the untouched panel after the cut. Keeping separate averages as well brought that to zero. But for a one-pixel edit, the split put **more** gradient on unchanged pixels overall.

**No model was trained and no sprites were drawn or tested.** This is a CPU check of where a loss sends its gradient, on synthetic arrays. We didn't judge pictures.

**See also:** [Nearest-palette reversal](../nearest-palette-reversal) uses this grouped loss as a control when it checks the palette penalty in step distillation.

## How colour crosses the boundary

Both panels below have a middle grey of 120. Each pair gives an sRGB grey value and its width in pixels. Repeat this row eight times.

```text
         left panel             right panel
    76×2  120×4  164×2  |  92×2  120×4  180×2
           ↓                       ↑
       darken to 104         already correct
```

Our starting point is the [global swatch graph](../graph-vector-shading/prior-gradients.md#erasing-one-pixel-peaks). A swatch is an exact target colour. For each swatch in each group, average the predicted minus target OKLab vectors over **all** its pixels. Call that mean `m`. For every retained side contact between different target lightnesses, take the signed step error `m_light − m_dark`. The auxiliary loss **A** averages its squared length over contacts, counting repeated contacts. Only the target and the chosen grouping define the graph. This isn't the [contact-by-contact graph loss G](../graph-vector-shading/README.md#how-it-works).

With one shared 120 node, the left edit changes its mean. Differentiating that mean sends a share of its derivative to **every** 120 pixel, even across a transparent gap. Deleting just the 164-to-92 contacts leaves that path open. Separate nodes **and** no crossing contacts make the two panels independent up to a fixed divisor. When the right prediction is exact, every right step error is zero, so its gradient is zero by construction.

## Where the gradient went

**Spill** is the fraction of the combined squared gradient on unchanged pixels. These are touching panels with the greys above. The pixel loss **B** alone has zero spill. Each other row uses **B + A**, dividing A by the number of contacts it keeps. Rescaling the whole gradient to a fixed length doesn't change these percentages.

| Left edit | Grouping | Unchanged left | Untouched right | Total spill |
|---|---|---:|---:|---:|
| Middle stripe | Global | 19.37% | 37.15% | 56.51% |
| Middle stripe | Cut contacts only | 20.55% | 39.40% | 59.95% |
| Middle stripe | Separate panels | 41.09% | 0% | 41.09% |
| One middle pixel | Global | 15.64% | 15.48% | 31.12% |
| One middle pixel | Separate panels | 54.98% | 0% | 54.98% |

Percentages round independently. The cut leaves 32 contacts instead of 40. **Keep the original divisor of 40** and the stripe's right spill is 37.15% both before and after cutting contacts alone: the deleted contacts already had zero error. With separate panels the total is then 39.17%, all on the left. For the pixel edit even the left middle swatch contains 31 correct pixels. Protecting the right side doesn't protect those pixels.

Across the 32 left-only edits, these are counts with right spill above `1e−10`. Connectivity means grouping by four-connected opaque regions.

| Grouping | Touching (16) | One-column gap (16) |
|---|---:|---:|
| Pixel only | 0 | 0 |
| Global | 13 | 7 |
| Cut contacts only, global means | 7 | 7 |
| Connectivity | 13 | 0 |
| Separate panels | 0 | 0 |

Connectivity is exactly global when touching and exactly the panel split with a gap. **The labels aren't inferred.** We give every input two interpretations: two materials (the split is correct) or one material (the same split is wrong). The numbers can't tell us which interpretation to choose.

## Why pixel-only can already be optimal

We measure the gradient with respect to predicted velocity, not model parameters. At `t = 1, zₜ = 0`, predicted velocity is minus the edited image and target velocity is minus the target image. So the velocity error `e` is target image minus edited image. A descent step subtracts the gradient `g`; positive `g·e` reduces squared velocity error to first order.

B averages weighted squared errors over `4 × 32 × 32` entries. Its gradient is `b = 2 W e / 4096`, with diagonal pixel weights W. The raw projection relative to B is `q = (g·e)/(b·e)`. To compare directions at the same whole-field L2 norm, divide by `n = ‖g‖/‖b‖`:

```text
matched projection = q/n = cos(g,e) / cos(b,e) ≤ 1 / cos(b,e).
```

By Cauchy–Schwarz, the best fixed-length gradient for this score points along **e**. If the weights are constant wherever e is nonzero, **b already points that way**. That holds for all eight single-pixel edits and the four last-column edits beside a gap. On the other 36 inputs the edited RGB entries mix interior weight 1 and silhouette weight 1.5 (a 3×3 neighbourhood containing transparency). Pixel-only isn't necessarily optimal there, but its smallest cosine is about 0.980, leaving only about 2% headroom.

Spill tightens the bound. If a fraction `u` of squared length lies off the edit, only `‖g‖ √(1−u)` remains on it. Since e vanishes elsewhere, the matched score is at most `√(1−u) / cos(b,e)`. For the one-pixel split above the ceiling is `√(1−0.5498) ≈ 0.671`; the measured score was 0.669. **No grouping beat B at matched norm on this grid.** That's a result about this score, not evidence for or against a training loss.

## What the projection hides

For opposing edits on touching panels with the repeated palette, pooled errors nearly cancel. Compare both edited sides, using the same whole-field scale factor for each. Each side's raw score uses its own `b·e` denominator.

| Grouping | Raw left / right | Raw whole | Norm ÷ B | Matched left / right | Matched whole |
|---|---:|---:|---:|---:|---:|
| Connectivity | 1.035 / 0.966 | 1.001 | 1.003 | 1.033 / 0.964 | 0.998 |
| Separate panels | 4.740 / 4.481 | 4.611 | 6.792 | 0.698 / 0.660 | 0.679 |

The pooled auxiliary **opposed** the right correction (0.966 is below 1), but didn't reverse it. The split removed that opposition, yet both sides got less correction at fixed norm. For edits on both sides the saved right energy includes changed pixels. Only total spill is available, not spill by side.

Here are paired whole-projection **higher / tied / lower** counts. “Common” divides A by the original global contact count. “Matched” scales the entire combined gradient to B's norm. “Both” does them in that order.

| Candidate vs reference | Inputs | Raw | Common | Matched | Both |
|---|---:|---:|---:|---:|---:|
| Panels vs B | 48 | 34/14/0 | 34/14/0 | 0/14/34 | 0/14/34 |
| Panels vs connectivity, touching | 24 | 15/1/8 | 7/7/10 | 11/1/12 | 12/7/5 |
| Panels vs connectivity, gap | 24 | 0/24/0 | 0/24/0 | 0/24/0 | 0/24/0 |
| False split vs global, one material | 48 | 22/17/9 | 14/23/11 | 15/16/17 | 16/22/10 |

- **A higher total can hide a weaker side.** With both controls, 11 of the 12 wins over connectivity on touching panels were left-only edits. In six the panel auxiliary was numerically zero. On the remaining bilateral case (flat left, both stripes darkened), the total rose from 0.534 to 0.560 but the left fell from 0.248 to 0.176.
- **A misplaced boundary can score better.** Edit the last left column in the touching example above. With both controls, moving the cut one column left raises projection from 0.693 to 0.724 and lowers spill from 45.89% to 31.68%. Now **all** spill lands on the untouched right panel.
- **A split can remove the only cue.** Shift the whole left panel equally in OKLab with two touching, disjoint ascending ramps. Internal steps don't change. Global raw projection is 1.783; cutting the boundary leaves just B's 1.000.

## Settings and replay

Two opaque 8×8 panels, each with 2/4/2-column stripes on a transparent 32×32 canvas. Four grey pairs: repeated `(76,120,164)` on both sides; shared middle as above; ascending (`continuous`) `(72,96,120)` and `(144,168,192)`; flat left `(120,120,120)` with the ascending right. Touching or one column apart. Subtract 16 levels from one interior left pixel, the left middle stripe, the last left column, or both middle stripes. For opposed edits darken the left middle stripe and add 16 on the right instead. The sixth edit subtracts 0.05 in cube-root linear grey across the left panel. The horizontal control groups top and bottom halves separately. All positions and groups are fixed before scoring.

That's **48 deterministic inputs**, no seeds, no independent sample or confidence interval. The two label assignments reuse identical tensors. [The analysis](material_adjacency.py) verifies all 768 saved rows and collapses aliases to seven groupings per input. Blank right scores mean no right edit. Ties and negligible auxiliary norms use `1e−10`.

To recover the common-divisor scores from the stored scalars, let `a = ∇A`, `g = b+a`, `r = ‖a‖/‖b‖` and `k = retained/global contacts`. Recover `n = q cos(b,e)/cos(g,e)`. Replace g by `b+ka`: the projection becomes `1+k(q−1)` and its squared norm relative to B becomes `nₖ² = 1+k(n²−1)+k(k−1)r²`. Since b is zero off the edit, spill becomes `u k² n² / nₖ²`. The same scaling applies to right spill for left-only edits.

From this folder, Python 3.10+ standard library only, with a fresh output directory:

```sh
python material_adjacency.py replay
python -m unittest -v test_material_specific_adjacency
```

This reads the pinned [gradient measurements](gradients.csv) and writes `sides.csv` and `comparisons.csv`. The [CPU tests](test_material_specific_adjacency.py) check the saved tables, spill and projection bounds. To generate the original measurements separately, [the fixture code](material_adjacency_fixtures.py) takes PyTorch and NumPy: `python material_adjacency_fixtures.py fresh`. It writes per-case JSON and a new CSV, not used by the pinned replay. The original run used CPU float64, Python 3.14.3 and PyTorch 2.15.0. Floating-point output can differ across systems.

## Sources

We extended our [global swatch means](../graph-vector-shading/prior-gradients.md#erasing-one-pixel-peaks) with group labels and separate contact cuts. The fixtures and gradient comparisons are ours. The generator includes the [Solstice pixel weights](../../solstice_data.py) and [colour conversion](../../palette.py) following Björn Ottosson's *A perceptual color space for image processing*. See [Graph-vector shading's sources](../graph-vector-shading/README.md#sources) for the original colour and rectified-flow references. No renderer or model is used.
