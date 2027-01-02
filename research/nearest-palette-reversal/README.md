# Nearest-palette reversal

*Part of [Solstice 62M](../../README.md) · [Research](../README.md) · [Stripe measurements](stripes.csv) · [Single-pixel measurements](pixels.csv)*

Can a loss that keeps colours close to the teacher's palette push a pixel **away** from its teacher?

**Yes.** A stripe should be grey 120. The student gives 104. Another stripe is 92, so the palette loss rewards making 104 **darker**. At the last step of the five-step recipe this outweighed the loss asking for 120. Removing the shading loss didn't fix it. Removing the palette term did.

**No model was trained, and no sprites were drawn or tested.** These are CPU gradient checks on arrays that we built to probe the switch between two colours.

- **Reversed:** a small training step on that pixel would make its error against the teacher larger.
- **Eligible:** the palette term is on, the pixel isn't already right, and one palette colour is strictly the nearest.

In the single-pixel test, 19 of 152 eligible cases reversed. **We constructed those cases, so 19 of 152 isn't how often it happens in practice.**

This is about the optional palette term in [distillation](../../distill.py), which compares plain RGB. [Palette guidance](../palette-guidance) is a different tool: it pulls colours while a sprite is drawn, and matches them in OKLab. The [training guide](../../docs/fine-tuning.md) reports fewer stray colours in a 5-step student trained with this term, an outline weight and a better teacher together. Nothing here measures that model or contradicts its score.

**See also:** [Palette margin](../palette-margin) checks whether a mask or a margin against the other colours avoids this reversal.

## How we judged the direction

In a rectified-flow round, the teacher takes a step of length `Δ` from `z_t` to `z_end`. The target velocity is `v* = (z_t − z_end)/Δ`. Compare two implied clean estimates, without clipping:

```text
teacher T = z_t − t v*       student S = z_t − t v
d = v − v*                   clean error e = S − T = −t d
```

The teacher is detached. T is the step endpoint at `t = Δ`, not generally at earlier steps. For a velocity gradient `g`, a small descent step changes `‖e‖²` at rate `−2t² g·d`. We report `q = (g·d)/(∇B·d)`, relative to the bare weighted velocity loss B. **Negative means descent increases the intended squared error to first order. We call that case reversed.** Zero projection need not mean zero gradient. At zero error we leave q blank. Scaling a nonzero gradient to a common positive length preserves its sign.

The [five-step recipe](../../distill.py) uses `Δ = 1/5` and times `1, .8, .6, .4, .2`. For one 32×32 RGBA array, `N = 4096`:

- **B** averages `w d²` over all N entries. [Channel weights](../../solstice_data.py) use the original target, here equal to T. Opaque RGB has weight 1, plus 0.5 on the 3×3 silhouette ring.
- **O** adds 1 to the RGB weight on the teacher's opaque four-neighbour outline at all five times. Write this increment as `o`.
- **P** adds `λ Σ_p min_k ‖S_p − T_k‖² / (N t²)` in RGB. Both positions range over **teacher-opaque** pixels in the same array. The candidate elsewhere is a constant, not another student output receiving this gradient. The gate is `t ≤ .2 + 1e−6`: **λ = 8 at .2 only**, otherwise zero. This isn't a default for all rounds.
- **A** is a separate [shading control](../material-specific-adjacency/README.md). Average the student minus teacher OKLab vectors per target swatch within each panel. Average the squared differences of these means over retained side contacts between distinct swatches. A has no `1/t²` multiplier and is **not** in the recipe.

## Which term reversed the stripe?

Two touching 8×8 panels each have three grey stripes, 2/4/2 columns wide. Darken the left middle stripe by 16 levels in all three channels. In the **fixed clean** comparison this change stays 16. With **fixed velocity error**, the same nominal change becomes `16t`, only 3.2 at the last step. Eight of the 32 edited pixels are on the outline, so mean `w = 1.125` and `o = .25`.

| Greys, left / right | Fixed error | Student → nearest, t=.2 | P alone | A alone | B+O+A | B+O+P | All four |
|---|---|---|---:|---:|---:|---:|---:|
| 76,120,164 / 92,120,180 | Clean | 104 → 92 | −5.333 | .150 | 1.372 | −4.111 | **−3.961** |
| Same | Velocity | 116.8 → 120 | +7.111 | .145 | 1.367 | 8.333 | 8.478 |
| 72,96,120 / 144,168,192 | Clean | 80 → 72 | −3.556 | .163 | 1.386 | −2.333 | **−2.170** |
| Same | Velocity | 92.8 → 96 | +7.111 | .157 | 1.380 | 8.333 | 8.491 |

Entries are additive projections, not loss values. `q_B = 1` and `q_O = .25/1.125`. For 104, P contributes `8 × (−12/16)/1.125`. At these fixed clean errors, with A included, the palette weights that would just cancel the correction are 2.058 and 3.118, both below 8. In the second example the wrong colour is on the **same panel**: restricting candidates to that panel wouldn't prevent both failures.

## Where the reversal starts and stops

At one edited opaque pixel let `c` be the chosen teacher RGB minus the intended teacher RGB. Within a unique nearest-colour region,

```text
∇ᵥP = −2λ (e − c)/(N t)
β = 1 − (c·e)/‖e‖²
q(B+O+P) = (w + o + λβ)/w
```

A different colour beats the intended one when `2 c·e > ‖c‖²`. That alone doesn't mean P opposes the correction (`β < 0`), still less that it wins. With A included the condition for reversal is `w + o + λβ + w q_A < 0`. For multiple edited RGB pixels, sum the pixel numerators and denominators weighted by each `‖e‖²` before adding the whole-field `q_A`. A positive total can hide a local reversal.

For two colours a distance D apart and a clean error of size s directly toward the other colour, the strict reversal window **without A** is

```text
D/2 < s < λD/(λ+w+o)        (nonempty only if λ > w+o).
```

At `s = D` the colour is wrong but P and its gradient are zero. The `1/t²` in P converts it to velocity units. At fixed clean error it doesn't weaken relative to B inside the gate. By contrast, `∇ᵥA = −t ∇_S A` for clean field S, so `q_A` scales as `t²` at fixed clean tensors and memberships. Holding d fixed instead changes the clean error and can change the nearest colour.

## A single pixel, both directions

One 32×32 array has an opaque rectangle at rows `[12,20)`, columns `[4,28)` (zero-based), transparent elsewhere. In network RGB units of 1/128, its first eight columns have `(0,0,0)` and the rest `(18,0,0)`. Edit `(15,8)` inside or `(12,8)` on the outline. The teacher velocity is zero. Write `e = (x, mx, 0)/128`, with `x = r` for fixed clean error or `x = tr` for fixed velocity error. The competitor wins at `x > 9`. There `β = 1 − 18/(x(1+m²))`. At .2 the upper bound is `144 / ((8+w+o)(1+m²))`.

| Site and direction | Strict window in x | Fixed clean r that reversed | Fixed velocity r that reversed |
|---|---|---|---|
| Interior, red (`m=0`) | (9, 16) | 10, 12, 13, 14, 15 | 50, 60, 70 |
| Interior, oblique (`m=.5`) | (9, 12.8) | 10, 12 | 50, 60 |
| Outline, red | (9, 13.714…) | 10, 12, 13 | 50, 60 |
| Outline, oblique | (9, 10.971…) | 10 | 50 |

**Two cases by hand** (interior red, fixed clean error, so `w = 1`, `o = 0`, `λ = 8`). At `r = 12` the other colour is 6 away and the intended one 12, so it wins. `β = 1 − 18/12 = −.5` and `q = 1 − 4 = −3`: reversed. At `r = 20` the other colour still wins, 2 against 20. But it now lies on the way back: `β = 1 − 18/20 = .1` and `q = 1.8`, so the pixel is still corrected.

**Neither error convention is safe.** For interior red at `r=12`, q is **−3 vs +9** (clean vs velocity); at `r=60` it's **+6.6 vs −3**. The two negative cases have the same `x=12`.

We used `r = −12, 0, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 20, 40, 45, 50, 60, 70, 80, 90, 100`. Both sites × both directions × 21 values × both conventions × five times give 840 settings. Set aside 40 nulls, 640 nonzero gate-off cases and eight active midpoint ties. That leaves **152 eligible cases: the palette term is on, the error isn't zero and one colour is strictly nearest**. Of these, 92 chose the other colour, 36 had P opposing, 24 had B+P opposing, and **19 had B+O+P opposing** (11 clean, 8 velocity). Two cancelled exactly and 131 were corrective. We chose the values of `r` close to the switch on purpose, so 19/152 depends on that choice. A kept the same 19 reversals but moved both cancellations at `x=16` to `q ≈ +.00155`. B+O+A was always corrective at nonzero error.

**Ties are different.** The minimum has no unique derivative at `x=9`. PyTorch `amin` shares the gradient among tied *pixels*: 64 intended and 128 other. The effective red offset is 12, not 9. Interior red then gives `q = 1 + 8(1−12/9) = −5/3`. This backward convention depends on multiplicity and exact floating-point equality. It isn't a smooth reversal.

## What anchoring changes

Replace the nearest candidate by the teacher pixel at the **same position**. With the same mask, gate, coefficient and normalization,

```text
H = λ Σ_fg ‖S_p − T_p‖² / (N t²) = λ Σ_fg ‖d_p,RGB‖² / N.
```

This is exactly **extra masked RGB velocity MSE**, not another palette constraint. P is bounded above by H because the intended pixel is a candidate, yet their gradients can disagree. H cannot oppose d. Active `q(B+O+H)` is 9 inside and 7 on the outline. No nonzero case reversed with H, with or without A. This comparison matches coefficients, not gradient lengths. H gives up tolerance to other valid swatches. It doesn't guarantee the sign with arbitrary other losses, shared parameters or finite updates.

## Reproduce

From this folder, Python 3.10+ (standard library for the replay; PyTorch CPU and pytest for the tests):

```sh
python nearest_palette_reversal.py
python -m pytest -q --confcutdir=. test_nearest_palette_reversal.py
```

The [replay](nearest_palette_reversal.py) checks the two pinned CSVs against scalar calculations, not a trainer. The saved measurements used CPU float64, PyTorch 2.15.0. `pixels.csv` gives component and combined q values; `nearest` and `anchor` include B+O, `_A` adds A. `closest` records geometry even with P off. In `stripes.csv`, `recipe` selects B, B+O (`outline`) or B+O+P (`s5`); `arm` selects no graph (`B`) or separate panels. `gain` is total q, `aux_gain` is A's contribution. Two stripe targets × two modes × five times × three recipes × two arms give 120 rows. All settings are deterministic, with repeated errors, no seeds or independent sample. Counts are not prevalence estimates and have no sampling intervals.

The replay uses rational single-pixel distances and projections, and a central difference for A alone. Scale d by `1 ± 10⁻⁴` and divide the directional derivative by `2B`. Only one swatch mean changes: the squared OKLab residual gets a factor `1/64²` for the single pixel or `16/32` affected contacts for a stripe. The stripe arrays use network RGB `grey/127.5 − 1`. Network RGB maps to sRGB by `(x+1)/2`, then `(sRGB+.0001)/1.0001` before OKLab. The [CPU tests](test_nearest_palette_reversal.py) also differentiate new 6×8 arrays with nonzero teacher velocity, a different colour gap and reversed multiplicities, checking the gate, masks, tie, sign changes and anchor equality in value and gradient.

## Sources

- **Background:** Liu, Gong and Liu, [Flow Straight and Fast](https://arxiv.org/abs/2209.03003) (rectified flow); Salimans and Ho, [Progressive Distillation](https://arxiv.org/abs/2202.00512) (learning a shorter sampler). See [the paper links and Solstice adaptations](../graph-vector-shading/README.md#sources).
- **Related, not tested here:** van den Oord, Vinyals and Kavukcuoglu, [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937) (VQ-VAE), also pull an output towards its nearest entry in a list, held fixed for that pull. Their list is learned. Yu and others, [Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782) (PCGrad), remove the part of one task's gradient that opposes another's.
- **Used:** Solstice [step target, palette loss, outline and five-step settings](../../distill.py), [channel weights](../../solstice_data.py) and [OKLab conversion](../../palette.py) following Björn Ottosson, [A perceptual color space for image processing](https://bottosson.github.io/posts/oklab/). The tests include the three pixel-loss helpers from revision `c11c043` so they don't import a trainer.
- **Ours:** the palette and outline terms, [grouped swatch comparisons](../material-specific-adjacency/README.md), reversal analysis and anchor control.
