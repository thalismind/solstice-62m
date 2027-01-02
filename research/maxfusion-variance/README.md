# MaxFusion: a variance diagnostic for two controls

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

If two controls disagree at one spot, does the one with more spread across its channels have more effect there? **Not necessarily.** MaxFusion's relative spread tracked a moving stripe perfectly in a constructed example. Dividing one control by eight left its score unchanged, even though the other control now had the larger effect everywhere.

**No sprites were drawn or tested.** These examples show what can happen, not what happens in our model. This is a CPU check of the selection rule on synthetic vectors. We know the effect because we chose the function that reads those vectors. We didn't run a model, combine features or judge pictures. It remains unknown how well the rule predicts what the Solstice decoder will do.

**See also:** [Uni-ControlNet](../uni-controlnet-spatial) puts both maps into one shared branch. [AnyControl visibility](../anycontrol-visibility) checks which values of two overlapping maps are still right where one object covers another. [Cocktail](../cocktail-spatial-guidance) checks where an edit to the attention of one spot can spread. [UniControl routing](../unicontrol-routing) checks what one network that is told both tasks can do when two maps conflict.

## What MaxFusion measures

[MaxFusion](https://arxiv.org/abs/2404.09977v1) combines features from separately trained controls, layer by layer. The merged features go to the image model's decoder, and on to both controls' next layers. Where the two disagree, the losing control gets the winner's vector, rescaled to its own spread. At a grid cell, Algorithm 1 averages two similar vectors. Below a cosine similarity of 0.7, it takes the **whole vector** with the larger relative spread, not the largest value in each channel. We check just the ranking on that second path.

The paper discusses variance, but equation 4 uses its **square root**. For each control separately, at one grid size and one call:

```text
σ(p) = standard deviation across the channels at cell p
S    = sum of σ over the whole grid
q(p) = σ(p) / S
```

So `q` tells us what share of **that control's** spread is here. For example, suppose the local spreads are 2 and 1, but the totals are 100 and 10. The scores are **0.02 and 0.10**. The second control wins despite having half the local spread. Changing the first total to 10 by changing only another cell reverses the choice.

The paper divides by the sum on purpose, for fairness between controls whose spreads differ in absolute size. Ignoring an overall change in strength is therefore part of its design.

[Solstice's control branch](../../solstice_control.py) returns three feature maps for addition to the decoder. Its next layer doesn't take the output of a link as input. Measuring these outputs alone would not reproduce the paper's exchange between control layers (equations 6–7). This diagnostic uses only the shapes, before strength scaling, and doesn't change [ControlNet](../controlnet). For a rule that mixes velocities instead of features, see [MixDiffusion](../multicontrol-velocity).

## How we checked the effect

We made two vectors, A and B, at each cell. Imagine a meter that reads directions `u` and `v` equally and ignores direction `w`. The effect `D` is how much the meter's reading changes in absolute value when we remove just that vector `F`:

```text
D(F) = abs(mean over channels of F * (u + v))
```

Here `*` means elementwise multiplication. Repeat `u = (1,−1,1,−1)`, `v = (1,1,−1,−1)` and `w = (1,−1,−1,1)` to fill the channels. They have zero mean, unit root mean square (RMS) and are mutually perpendicular. So `3v + 4w` has spread 5 but moves the meter by only 3. These known responses let us check the ranking without assuming a large activation means a large effect.

**Settings.** Six deterministic cases, each at all three [Turbo](../../transformer/config.json) shapes (channels × height × width): 128×32×32, 384×16×16 and 384×8×8. Each has 20 calls labelled `k = 0…19`, `t = (20−k)/20`, `dt = −0.05`. These are labels, not solver steps we ran. We use float64 and population variance (divide by the channel count). No subjects, seeds or fitting. The calls, grids and cells reuse the same patterns, so the results are exact descriptions of these cases, not estimates with sampling intervals.

**Moving stripe.** On a 32×32 grid a 16-column stripe wraps around, starting at column `2 × (k mod 10)` for the first ten calls. The last ten use the complements of the first ten. Let `M` be the fraction covered in each 1×1, 2×2 or 4×4 block, respectively. Set `A = (1 + 2M)u` and `B = (3 − 2M)v`. The other cases below change the scale, add a direction the meter ignores or replace the pair entirely.

**Scoring.** At the current call, require a defined uncentred cosine below 0.7, both scores defined and unequal effects. Compare the sign of `q(A) − q(B)` with that of `D(A) − D(B)`. A match scores 1, a miss 0 and an exact prediction tie ½. A zero vector makes cosine undefined. Zero total spread makes that branch's `q` undefined everywhere. Neither is treated as zero or as a win.

On the same cells we also compare raw `σ`, RMS and three timing checks: use the first call's `q` difference, its average over all 20 calls, or the difference ten calls ahead, wrapping around. The average uses the entire trace; it isn't an online predictor.

## Results

Mean scored cells per call by grid, then **accuracy** averaged equally over calls at each grid. The three grids gave the same accuracies. A dash means nothing could be scored. [All calls and exclusions](diagnostic.csv).

| Case | Cells/call (32 / 16 / 8) | q | Raw σ | RMS | First q | Mean q | Shifted q |
|---|---:|---:|---:|---:|---:|---:|---:|
| moving | 1024 / 256 / 56 | 1 | 1 | 1 | 0.5 | 0.5 | 0 |
| rescaled | 1024 / 256 / 64 | 0.5 | 1 | 1 | 0.5 | 0.5 | 0.5 |
| nuisance | 1024 / 256 / 56 | 0 | 0 | 0 | 0.5 | 0.5 | 1 |
| flat | 1024 / 256 / 64 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| reversal | 2 / 2 / 2 | 0.5 | 1 | 1 | 0.5 | 0.5 | 0.5 |
| degenerate | 0 / 0 / 0 | — | — | — | — | — | — |

- **Moving:** the current score found the stronger response at every scored cell. At 8×8 on odd calls, 16 cells are half covered, so both effects are 2. We leave those out rather than picking a side.
- **Rescaled:** divide A by eight. The gain cancels from both `q` and cosine, but not from `D`. B now wins everywhere. Even the concentration on the stripe stays the same: `sum(q_A × M) − mean(M)` averages 0.25, 0.25 and 0.21875 on the three grids in both cases. Locating a stripe isn't the same as comparing strengths.
- **Nuisance:** instead add `4(1−M)w` to A and `4Mw` to B. This leaves both effects unchanged. At full coverage A still moves the meter by 3 and B by 1, but B's spread is now `√17`, larger than 3. The roles reverse outside the stripe. **All three current measurements get every scored cell wrong.** The shifted score wins only because the pattern is complementary.
- **Flat:** `A = 5u`, `B = 3v + 4w` everywhere. Both have spread 5; the effects are 5 and 3. The 0.5 comes entirely from ties.
- **Reversal:** put multiples `(2, 98)` of `u` and `(1, 9)` of `v` in the first two cells and zeros elsewhere. This gives the 0.02 versus 0.10 example above. Only the second cell is ranked correctly. Elsewhere cosine is undefined.
- **Degenerate:** A is all ones and `B = (1−M)v`. Even where both vectors have nonzero length, A has zero channel spread everywhere. There is no relative score for A.

These examples separate spatial concentration from response magnitude. Neither is a measurement of the uncertainty of a control or how much information two controls share. The examples don't establish a better fusion rule or tell us whether two real maps conflict.

## How to run

From the repository root, with Python 3.12 and NumPy 1.26.4, for example. No weights or downloads. The first command prints the table; add `--out` followed by a new directory to save both files without replacing the originals.

```sh
cd research/maxfusion-variance
python maxfusion_variance.py
python -m unittest -v test_maxfusion_variance
```

- [Code](maxfusion_variance.py) and [CPU tests](test_maxfusion_variance.py). The tests check the equations, change a distant cell at fixed local spread, replay the table and compare every saved row and array.
- [diagnostic.csv](diagnostic.csv): one row per case, grid and call. Blank means undefined or not applicable. `balanced` averages accuracy for the two true winners only when both occur. `regret` is the mean missed response gap (half the gap on a tie). `a_` and `b_` include spatial totals, entropy in natural units, effective area `exp(entropy)` and, for the stripe cases, mass on the branch's support and excess over uniform mass.
- [fields.npz](fields.npz): `case_side_field` keys. `mu`, `variance`, `sigma`, `rms`, `q`, `effect` and, where used, `support` have shape `[20, 2, H, W]` with A first. `cosine` has shape `[20, H, W]`. Undefined values are NaN. To inspect the reversal:

```python
import numpy as np

with np.load("fields.npz", allow_pickle=False) as fields:
    print(fields["reversal_32_q"][0, :, 0, 0])  # [0.02 0.1 ]
    print(fields["reversal_32_effect"][0, :, 0, 0])  # [2. 1.]
```

## Source

Nithin Gopalakrishnan Nair, Jeya Maria Jose Valanarasu and Vishal M Patel, [MaxFusion: Plug&Play Multi-Modal Generation in Text-to-Image Diffusion Models](https://arxiv.org/abs/2404.09977v1) (2024). Sections 3.3–3.5, equations 2–5, Algorithm 1 and section 4.1 give the motivation, similarity test, ranking and threshold. Supplementary Algorithm 2 also compares raw spread, but changes how features pass between layers. We implemented the measurements from the equations, not either complete algorithm. The synthetic inputs, meter, timing checks, tie and undefined-value handling are ours.
