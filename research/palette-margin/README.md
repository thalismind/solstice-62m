# Palette margin

*Part of [Solstice 62M](../../README.md) · [Research](../README.md) · [Grid](grid.csv) · [Counterexamples](stress.csv)*

Can a palette loss correct a wrong colour without just adding more weight to pixel error?

**A strict target mask can't. A relative margin can push back, but we don't recommend it:** one step can also lose a colour that was already right. The [nearest-palette loss](../nearest-palette-reversal) can pull a pixel towards the wrong teacher colour. Counting the loss only when the intended colour wins stops that pull, but the term then gives **no correction** at the wrong colour. Asking the intended colour to win by a margin pushes across the boundary between the colours instead.

That push need not point straight back to the target. At equal gradient length, ordinary squared error corrects the pixel at least as fast to first order. And with three colours, improving the pixel can make the worst margin violation **larger**. The first checks below look only at the direction of a very small step. In [larger steps](#one-finite-step) from constructed starts, the margin sometimes moved a pixel with the right nearest colour to a wrong one. Plain RGB error moving the pixel equally far never did. So we **rejected the relative margin as a replacement**.

**No model was trained, and no sprites were drawn or tested.** These are CPU gradient and output-step checks on RGB errors that we built to sit near the switch between two colours, so the counts below aren't how often anything happens in real training. The masks and margins are comparisons, not options in the trainer or in [palette guidance during sampling](../palette-guidance).

## What we measured

In [step distillation](../../distill.py), the teacher advances from `z_t` to `z_end` over an interval `Δ`. Its velocity target `v* = (z_t − z_end)/Δ` is held constant. For student velocity `v`, compare implied clean estimates in network RGB, without clipping:

```text
teacher T = z_t − t v*      student S = z_t − t v
d = v − v*                  error e = S − T = −t d
```

T equals the step endpoint at `t = Δ`, not in general. At a teacher-opaque pixel, call its own teacher RGB the target. The rivals are all **distinct** other opaque teacher RGB values in the same image. Exclude every copy of the target. Write `cⱼ` for rival minus target.

```text
D₀ = ‖e‖²                  Dⱼ = ‖e − cⱼ‖²
aⱼ = D₀ − Dⱼ = 2 e·cⱼ − ‖cⱼ‖²       positive if the rival is closer
```

The target **wins** when it is closer than every rival, and **loses** when a rival is closer. A **tie** is an equal distance.

We edit one RGB pixel in a 32×32 RGBA array. The [five-step recipe](../../distill.py) supplies three terms:

- **B**, [weighted velocity MSE](../../solstice_data.py), and **O**, an extra RGB outline weight, give `(w + o) ‖d‖² / N` here. `N = 4096` counts all RGBA entries. `(w,o)` is `(1,0)` inside, `(1.5,1)` on our outline and `(.15,0)` far into the background. B uses the original array's 3×3 silhouette ring; O uses the teacher's opaque four-neighbour outline. Here the original and teacher agree.
- **P**, nearest palette, uses the smallest of the squared distances including D₀. It keeps repeated teacher pixels. P and each alternative use `λ Σ_foreground ℓ / (N t²)`, **not** a mean over selected pixels. With `Δ = .2`, `λ = 8` at `.2` and zero at `.4`: the **gate** is on only for `t ≤ .2 + 10⁻⁶`. B and O stay on.

For velocity gradient `g`, descent along `−g` changes squared clean error at rate `−2t² g·d`. We report the projection **q** and length **n**, relative to B, over the full array:

```text
q = g·d / (∇B·d)       n = ‖g‖ / ‖∇B‖       q(B+O+aux) = 1 + o/w + q(aux)
```

Positive q corrects the pixel to first order; negative q makes its error larger. Zero q need not mean zero gradient. Here B's gradient is parallel to d, so `q/n` is the cosine with d: the correction after matching length to B. Ratios are undefined at zero error; cosine also needs nonzero g.

## Masking the target cell

Always using the same teacher pixel (**H**) gives `ℓ = D₀`, exactly extra foreground RGB velocity MSE after division by `t²`. Instead keep nearest distance only where the target is strictly closer than every rival. Let `I` be that detached mask. With no rivals the target wins.

```text
G = λ Σ I min(D₀, D₁, …) / (N t²)
  = λ Σ I D₀ / (N t²) = λ Σ I ‖d_RGB‖² / N = W
```

The palette chooses **where**, not which way. Inside, the gradient is `2λ d_RGB/N`; outside, zero. Crossing out can drop a positive loss to zero. At a tie the loss jumps, so there's no ordinary derivative. Strict **G** and its masked-MSE control **W** backpropagate zero there.

Keep ties instead and the values still agree: **C** (closed mask, nearest distinct colour) equals **K** (closed mask, own MSE). But `amin` in C shares the backward pass across tied colours, replacing `e` by `e − mean(tied offsets including 0)`. K keeps e. P shares across tied **pixels**, so duplicates can change its direction.

## A margin against rival colours

Ask that the target beat each rival by `mⱼ` in squared distance. Call `aⱼ + mⱼ` the **violation** of rival j. Charge only the largest one, if it is positive. Its rival is the **active winner** of this maximum. The point where the loss reaches zero is the **hinge**.

```text
ℓ = max(0, maxⱼ(aⱼ + mⱼ))       zero if there are no rivals
F: mⱼ = m                        fixed
M: mⱼ = ρ ‖cⱼ‖²                 relative, here ρ = 1/2
```

With one active winner c, subtracting the two squared distances cancels the quadratic term:

```text
∇ₛℓ = 2c                    ∇ᵥL = −2λc / (N t)
q = λ (e·c) / (w ‖e‖²)      n = λ ‖c‖ / (w ‖e‖)  if no other pixel has a gradient
```

For M, activity requires `2 e·c > (1−ρ) ‖c‖²`. For `0 ≤ ρ < 1` and the gate on, **every active winner has positive projection**, as does any convex average of tied winners. We average distinct winners with `amax` and take zero backward at the hinge with ReLU. At the exact target every rival is slack. A fixed m has the same sign guarantee if it never exceeds the relevant squared gaps, but can fail for a close pair.

For two colours write `e = s c + u` with `u` perpendicular to c. The target loses at `s > 1/2`; M starts earlier, at `s > 1/4` for our ρ. Descent moves along `−c`, leaving u alone. At fixed length this improves that one gap as fast as possible, while MSE moves along `−e`, reducing squared error as fast as possible. They coincide on the active axis, not in general.

## Results

The [grid](grid.csv) has 112 settings: two sites × two directions × 14 positions × two times. All 56 gate-off settings had zero palette terms. Two gate-on settings had zero error. Here are the other **54**, including four target ties. Each column counts settings, not independent subjects.

| Auxiliary | q negative | q zero | q positive | Negative with B+O |
|---|---:|---:|---:|---:|
| Nearest P | 14 | 4 | 36 | 13 (two at ties) |
| Strict G | 0 | 24 | 30 | 0 |
| Relative M | 0 | 18 | 36 | 0 |

Of M's 36 nonzero gradients, **18 were not parallel to MSE**. F and M coincide on this grid by construction. Across all 127 settings including the [15 stress cases](stress.csv), G and W matched in value and gradient. C and K matched in value, but their gradients differed at four grid and two stress ties.

RGB numbers below are in units of `1/128`. The rival is `c = (8,16,−8)`, with `‖c‖² = 384`, so F and M both use a margin of 192 squared grid units. At `.2` use `e = k c/8 + u` with `u = 0` (on the axis) or `(4,0,4)`. These are **auxiliary** projections inside the outline with nonzero u:

| k | P | G | C / K | M | M cosine |
|---:|---:|---:|---:|---:|---:|
| 2 (hinge) | 8 | 8 | 8 / 8 | 0 | — |
| 2 + 1/64 | 8 | 8 | 8 / 8 | 13.729 | .658 |
| 4 − 1/64 | 8 | 8 | 8 / 8 | 12.023 | .865 |
| 4 (tie) | 0 | 0 | 2 / 8 | 12 | .866 |
| 4 + 1/64 | −3.977 | 0 | 0 / 0 | 11.977 | .867 |
| 5 | −2.549 | 0 | 0 / 0 | 10.549 | .908 |
| 10 | 1.924 | 0 | 0 / 0 | 6.076 | .974 |

**At k = 5, by hand:** `e = (9,10,−1)`, so `‖e‖² = 182` and `e·c = 240`. The rival is closer: `‖e − c‖² = 86`. P pulls towards it, with `e − c = (1,−6,7)` and `(e − c)·e = −58`, so its own q is `8 × (−58)/182 = −2.549`. M gives `8 × 240/182 = 10.549`. With B+O, P gives `q = −1.549`, G gives 1, H gives 9 and M gives 11.549. But M alone uses **11.620** times B's gradient length, versus 8 for H. Match their lengths and M gives only **.908** of H's correction. On the axis at `k = 8` the student is exactly the rival: P and G are silent, M and H both give auxiliary `q = 8`.

**At k = 4**, P averages nine target and eighteen rival pixels. On the axis its effective offset is `2c/3` against error `c/2`, giving `q = −8/3`, versus 0 for C and 8 for K. With nonzero u as in the table, P's projection vanishes but its gradient doesn't.

## Where the margin fails

- **Close colours.** Set fixed `m = 192` squared grid units, half the grid gap squared. With `c = (1,0,0)` and `e = (−1,1,0)`, F gives `q = −4`, or **−3 with B+O**. Even with no error it pushes every opaque pixel in this pair. M is silent in both cases, active at `e = c`. F reached untouched pixels in all three tiny-gap cases and both conflicts below; M never did.
- **Conflicting rivals.** For `c₁ = (8,0,0)`, `c₂ = (−16,16,0)` and `e = (6,16,1)`, both relative violations are 64. Their mean normal `b = (−4,8,0)` gives `q = 832/293 ≈ 2.840`. Yet `c₁·b = −32`. Moving e along `−b` increases the first violation at rate 64, so **the maximum increases too**. A shared backward pass at a tie need not give a descent direction for the maximum.
- **Even without a tie**, changing e to `(6,17,1)` gives violations 64 and 96. M picks c₂ although c₁ is nearer. It gives `q ≈ 4.319` and worsens c₁'s gap. Reordering or repeating equally violating rivals in the separate `aab-10`, `baa-10`, `ab-10` checks left M unchanged; changing multiplicity changed P's vector.
- **No useful rival.** M stayed silent for error perpendicular to a pair of opposite rivals. With one colour or one opaque pixel, both margins vanished and G reduced to H. Transparent edits got no palette gradient.

The sign result concerns independent output velocities. It doesn't guarantee simultaneous separation, a successful finite step, the direction of a shared parameter update, or better model quality.

## One finite step

**Can the nearest colour change even as the pixel gets closer to its target?** Yes. In the two conflicts above the nearest colour was already wrong. Instead start inside the target's region, with `e = (3.96875, 13.953125, 1)` in grid units. The rivals are still `a = (8,0,0)` and `b = (−16,16,0)` relative to T. Their squared distances minus T's are **0.5 and 192.5**. M picks b alone: its violation is `256 − 192.5`, against `32 − 0.5` for a.

For one velocity update `v − ηg` at `.2`, write `h = 2η/N`, `W = w + o`. With only one edited pixel the total B+O+M step is

```text
e′ = e − h (W e + 8 c)       c = active winner, mean at a positive tie, zero if inactive
```

Inside (`W = 1`), `h = 1/2048` moves red from 3.96875 to **4.02931**, past the midpoint at 4. **a wins**. Squared error falls from 211.441 to 209.995. The move is only 0.092 against an initial error length of 14.54.

**Matched RGB** rescales the whole B+O+H gradient per example to the length of B+O+M, not just the auxiliary. At the same η it moves the same distance L straight towards T: `e′ = (1 − L/‖e‖)e`. Here T stays nearest and squared error falls to 208.772. For `L ≤ ‖e‖` that segment cannot lose a strict T win: every rival's squared distance minus T's is linear along it and positive at both ends.

**What we counted.** A start is **strictly correct** when T is strictly nearest, and **strictly wrong** when one rival is strictly nearest. A strictly correct start is **lost** when a rival is strictly nearest after the step. A strictly wrong start is **fixed** when T is. Ties count as neither. In the grid below, T is strictly nearest when `x < 4` and `y − x < 16`, for `e = (x, y, 1)`. Of 64 errors, 28 meet both tests, seven tie T with a and 29 have one nearer winner. Four layouts give 112 strictly correct starts, 116 strictly wrong and 28 tied.

**The steps.** Each start takes one fresh step at each of nine sizes: `h = 1/4096, 1/2048, 1/512, 1/256, 1/128, 1/64, 1/32, 1/16, 1/8`. So there are `112 × 9 = 1,008` correct starts and `116 × 9 = 1,044` wrong ones. **These steps move one pixel's velocity directly. The trainer doesn't do that:** it updates shared weights with Muon and AdamW over whole batches, so no `h` here stands for one of its learning rates. Many starts sit just beside a colour boundary on purpose. The counts depend on those choices and aren't rates.

| Total step (B+O plus) | Correct starts lost, of 1,008 | Wrong starts fixed, of 1,044 |
|---|---:|---:|
| Relative M | 314 | 136 |
| Matched RGB | 0 | 432 |
| RGB H, unmatched | 0 | 445 |
| Nearest P, unmatched | 0 | 0 |

The smallest step lost none of its 112 correct starts, `h = 1/2048` lost 16 and `h = 1/8` lost 66. Half of the 314 losses started 1/32 of a grid unit from the boundary at `x = 4`. In **245** the error still decreased and `L < ‖e‖`. M can also help: at `(0,17,1)` inside, `h = 1/256` restores T while matched RGB leaves b nearest. Both fixed 96 wrong starts, M alone 40 and matched RGB alone 332 with strict outcomes. Matched RGB also fixed four where M ended tied. These are paired arithmetic checks, not independent samples. They don't establish training quality or the safety of P. In the [saved counts](finite_steps.csv), `evict` means lost and `inverse_h` is `1/h`.

Use three blocks as below: T, T+a and T+b. Interior and outline give `W = 1` and `2.5`. Keeping the teacher interior, remove the input's diagonal neighbour `(12,6)` for `1.5`, or empty the input mask for `.15`. Unlike the first grid, batch one example per time `.2, .4, .6, .8, 1` together (`N = 20,480`). Only `.2` enables the auxiliaries. The [CPU calculation](palette_margin_step.py) reproduces that time directly from `e = (x, 1.5x + 7 + r, 1)` using its `XS` and `RS` lists.

Print the counts and [check them](test_palette_margin_step.py) from this folder (Python 3.10+, pytest for the test):

```sh
python palette_margin_step.py
python -m pytest -q --confcutdir=. test_palette_margin_step.py
```

## Settings and reproduction

The original gradient grid and stress cases used CPU float64, PyTorch 2.15.0, one thread, `v* = 0`. At rows `[12,15)` from column 6, place adjacent 3×3 opaque blocks: target `(16,−8,4)`, then target plus each listed offset. Elsewhere use transparent black, alpha `−1` versus `+1`. Edit `(13,7)` inside or `(12,7)` on the outline, zero-based. Grid blocks repeat c twice. Use `k = −2, 0, 1, 2−1/64, 2, 2+1/64, 3, 4−1/64, 4, 4+1/64, 5, 6, 8, 10`. Hold d fixed at `.4`, doubling e. [The settings generator](palette_margin.py) lists all stress offsets and errors at `.2`. Singleton keeps only the edited opaque pixel; empty removes all; background edits `(2,2)` outside the grid blocks. No subjects or seeds, no visual judgement or sampling intervals: the cases were chosen to hit boundaries, not to estimate frequencies.

From this folder, Python 3.10+ (standard library for the first command; CPU PyTorch and pytest for the second):

```sh
python palette_margin.py
python -m pytest -q --confcutdir=. test_palette_margin.py
```

The first command checks both CSV hashes and independently recomputes losses and gradients from rational distances, including contributions from unchanged blocks. It checks all 1,270 records, not a trainer run. `eR/G/B` are grid units, `gR/G/B` site velocity gradients, `off_norm` the gradient length outside those three entries, `total_*` includes B+O. Undefined ratios are blank. `fd_max` is the saved maximum absolute central-difference discrepancy across three velocity coordinates and ten terms at `.2`, `k = 1,3,5` (step `2⁻¹⁶`); the reader checks its presence and bound, not the original numerical differentiation.

The [CPU tests](test_palette_margin.py) also differentiate new small opaque RGB rows with nonzero teacher velocity at `t = .25`, without the gate or global multiplier. They check the jump, duplicate tie, hinge, a smooth finite difference, conflicting rivals and fixed-margin spill. Exact ties on these inputs don't establish tie behaviour in lower precision.

## Sources

- **Background:** Liu, Gong and Liu, [Flow Straight and Fast](https://arxiv.org/abs/2209.03003) (straight paths), and Salimans and Ho, [Progressive Distillation](https://arxiv.org/abs/2202.00512) (teaching a shorter sampler). [How Solstice adapts them](../graph-vector-shading/README.md#sources).
- **Related form:** the fixed margin on a difference of squared distances, cut off at zero, has the form of the triplet loss in Schroff, Kalenichenko and Philbin, [FaceNet](https://arxiv.org/abs/1503.03832). There the distances are between learned image embeddings, not RGB colours. Earlier margin losses on learned distances: Hadsell, Chopra and LeCun, [Dimensionality Reduction by Learning an Invariant Mapping](https://doi.org/10.1109/CVPR.2006.100), and Weinberger and Saul, [Distance Metric Learning for Large Margin Nearest Neighbor Classification](https://jmlr.org/papers/v10/weinberger09a.html). Charging only the largest violation is also how Crammer and Singer train a classifier with many classes, [On the Algorithmic Implementation of Multiclass Kernel-based Vector Machines](https://jmlr.org/papers/v2/crammer01a.html). Van den Oord, Vinyals and Kavukcuoglu, [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937) (VQ-VAE), also pull an output towards its nearest entry in a list, which they learn.
- **Used:** Solstice (same files in `5c30af1`, `45a510b` and `a3b248c`), [step target, outline, nearest-palette loss and five-step settings](../../distill.py), [channel weights](../../solstice_data.py), and the [nearest-palette reversal and own-pixel comparison](../nearest-palette-reversal).
- **Ours:** the mask and margin comparisons, tie conventions and counterexamples here. The background papers aren't sources for these losses.
