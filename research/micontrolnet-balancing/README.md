# MIControlNet: feature balancing and silent maps

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Does MIControlNet's printed rule give the shortest blend of two controls? Does a blank map act like leaving that control out? **No to the first, and not necessarily to the second.** In one example the printed rule gives the longer vector **4/5** of the weight. The shortest blend gives it **1/5**. In another, supplying a blank map changes both outputs of a tiny branch even though skipping it changes neither.

**Research only. No model was trained and no sprites were drawn or tested.** We checked the equations printed in the paper, not the authors' implementation. We found no public code from them (searched on 1 January 2027), so we can't say which vector their own code gives the larger weight. The ICLR proceedings print the same equations as arXiv v1. These examples show why we keep ordinary feature addition as a reference, not that it draws better pictures. Two other rules for combining controls: [MixDiffusion](../multicontrol-velocity) and [MaxFusion](../maxfusion-variance).

**See also:** [Uni-ControlNet](../uni-controlnet-spatial) puts both maps into one shared branch. [AnyControl visibility](../anycontrol-visibility) checks which values of two overlapping maps are still right where one object covers another. [Cocktail](../cocktail-spatial-guidance) checks where an edit to the attention of one spot can spread. [UniControl routing](../unicontrol-routing) checks what one network that is told both tasks can do when two maps conflict.

## What the paper balances

[Sun and colleagues](https://arxiv.org/pdf/2506.01672v1) describe a problem with two controls: a blank area of an edge map often goes with a smooth patch of the target image. A network can learn to suppress detail there, even when the other map calls for it.

- **Training pairs** (§4.1, Figure 2, Appendix F.1). Keep edge cues in selected segments, silence the rest of the **condition** and keep the **original image**. Now a silent area can go with a detailed target. This doesn't tell the model whether a particular zero was observed or withheld.
- **Layer features** (§4.2, Appendices E and F). Stage 1 trains individual controls with the modified data and a weighted injection into the base network. Stage 2 adds a penalty on derivatives. When sampling with two controls, combine their features first, then compute a **fresh** weight to inject the combination into the base.

The distinction matters in the paper's own results. In §5.3, the controls occupy separate parts of a picture with silent fill. Table 1 reports OpenPose/Canny crop FID (lower is better) of `80.37 / 111.30` for ControlNet and `92.98 / 84.02` for the augmentation baseline: one side got worse. Stage 1 got `76.13 / 77.22`. That's not an isolated comparison of coefficient order or a test of contradictory lines at the same pixel.

## Results and how we checked them

Exact fractions on CPU. No sampled subjects or seeds, no fitting and no sampling intervals. The inputs are deliberately small enough to check by hand. The first three rows compare the printed combination with the point nearest zero on the segment joining the two vectors. Start with `a = (1, 0)` and `b = (0, 2)`.

| Check | First | Comparison |
|---|---:|---:|
| Weight on b: printed vs minimum norm | 4/5 | 1/5 |
| Squared length, same comparison | 13/5 | 4/5 |
| Blend dotted with a, b = (−2, 1) | -11/10 | 1/10 |
| Add another branch: blank vs omitted | (4, 3) | (3, 2) |
| Red error behind mask: full vs visible loss | 9/1024 | 0 |

## Which vector gets the weight?

For one feature pair at one layer, write `q` for the paper's `λ*` and `clip` for clipping to [0, 1]. With `e` the base feature and `c` the control, page 6 prints:

```text
q(a,b) = clip((b−a)·b / ‖b−a‖²)             Eq. 8
C(a,b) = (1−q(a,b))a + q(a,b)b              Eqs. 11–12, combine
I(e,c) = e + g(q(e,c))c,  g(q) = q/(1−q)    Eqs. 9–10, inject
```

The text limits the gain to 20. **Our convention:** saturate at `q ≥ 20/21` before dividing. This extends the cap to `q = 1`, where Eq. 9 alone is undefined. Equal vectors give `0/0` in Eq. 8; the code raises rather than choosing a weight. The blend has a unique limit at a tie, but the injection need not. For nonzero `e`, approaching `c = e` along `(1−h)e` and `(1+h)e` as `h` decreases to zero gives `e` and `21e` respectively under this convention.

**Our comparison:** Differentiate `‖a + u(b−a)‖²` with respect to `u`. The minimum on the segment is at `u = clip((a−b)·a / ‖b−a‖²) = 1−q`. So Eq. 8 gives the weight on **a** in the shortest blend. Eq. 12 puts it on **b**. Swapping both labels doesn't change the printed blend. For the first pair above, the blends are `(1/5, 8/5)` and `(4/5, 2/5)`. Rescaling each to leave the coefficient on the first vector at one gives `(1, 8)` and `(1, 1/2)`. The latter uses `(1−q)/q` as the gain, **not** Eq. 9.

Appendix E draws on the multiple-gradient descent algorithm (MGDA) to motivate making **acute angles** with both vectors. This differs from minimizing length. Both first-row blends have positive dot products with both inputs. But with `b = (−2, 1)` the printed blend points partly against `a` (negative dot product), while the minimum has dot product `1/10` with both. For exact opposites no vector makes an acute angle with both. Even using the complementary weight for injection can't guarantee alignment after capping: for `e = (1, 0)` and `c = (−.01, .01)`, `(e + 20c)·c = −3/500`.

### Three choices that affect the result

- **Scale.** Section 5.1 mentions a total scale of two when matching baselines, but Eq. 12's coefficients sum to one. Appendix F.3 specifies the order, not an extra factor. Combining `(1, 1)` with `(−1, 1)` gives `c = (0, 1)`. With `e = (1, 0)`, `I(e,c) = (1, 1)`. Doubling `c` before recalculating the gain gives `(1, 8)`; doubling only the added term gives `(1, 2)`. Both doublings are hypothetical.
- **Grouping.** Orthogonal pairs of lengths `(1, 2)` and `(2, 1)` give `q = 4/5` and `1/5` separately but `1/2` when concatenated. Pooling across examples or regions couples them. We don't infer tensor reduction axes from the notation.
- **Initialization.** For fixed `e ≠ 0`, near `c = 0` the numerator in Eq. 8 is at most of order `‖c‖` in magnitude and the denominator tends to `‖e‖²`. So `I(e,c)−e` is of order `‖c‖²` or smaller. Its derivative in `c` at zero is **zero**, versus the identity for addition. For `e = (1, 0)` the first-coordinate central slope at offsets `±he` is `h/2` for `0 < h < 1`. If this is the only path out of a zero-initialized link, that path supplies no first-order task gradient to start it. This is a property of the printed function, not a claim that training stalled. With zero base and nonzero control our cap gives `20c` instead.

## Blank, missing or partly hidden?

The [Solstice control hook](../../solstice_control.py) skips a missing map (`None`) or zero strength. Otherwise it runs the branch and adds scaled features. The [branch](../controlnet/controlnet.py) also sees model inputs; its three output links start at zero. The [map loader](../controlnet/maps.py) tracks missing stored rows separately from their zero placeholders. The [single-control trainer](../controlnet/train_controlnet.py) excludes those rows. None of this requires a trained branch to return zero on a blank map.

**Our counterexample.** At two sites let a branch return `rᵢ(m) = 1 + mᵢ + sum(m)`. One map `(1, 0)` gives `(3, 2)`. Omit a second branch or set its strength to zero and the sum stays there. Supply `(0, 0)` at strength one and it adds `(1, 1)`. A branch without this bias might instead return zero. Changing the second site alone can change the first, so masking inputs doesn't confine the effect to the mask.

Solstice's edge channels are `[lines, inside, 0]`. An observed line pattern `(1, 0)` and a pattern `(1, 1)` with the second line hidden are identical to a reader of those values alone. A separate validity flag per site could distinguish them; the two line patterns alone cannot. Keeping the inside channel leaves `(line, inside) = (0, 1)` at that site. Erasing both turns it into `(0, 0)`, indistinguishable locally from background.

### Hiding a cue doesn't hide the target

The paper's Eq. 1 is a noise prediction objective. Excluding silence when scoring reconstructed controls (§5.3.1) isn't a training loss mask. For comparison we used the **Solstice pixel rectified-flow loss**, not Eq. 1. The trainer sets the map for both passes. Changing it may change the prediction; it doesn't change the clean target `x`, noise `z`, time `t`, pixel weights or denominator in this paired calculation.

```text
x_t = (1−t)x + tz      y = z−x      d = max(t, .05)
v = (x_t − H)/d        loss = sum(W (v−y)²) / (batch × 4 × 32 × 32)
```

`H` is the [raw clean head](../../model.py) in `x0` mode. It must equal `x + (t−d)y` for zero error on that pair. For `x = H = 0, z = 1`, velocities at `t = 0, .01, .05, .5, 1` are `0, .2, 1, 1, 1` (endpoints for algebra only). The [weights](../../train_lora.py) depend on positive clean alpha. RGB gets 1 inside and .15 outside; alpha gets 1. A 3×3 window crossing the boundary adds .5 to each RGB weight and 1 to alpha, counting padding as background.

**Settings:** one 32×32 RGBA array with a central 8×8 foreground. Use that square as an indicator cue, not an edge extractor. Withhold the inner 6×6, retaining the outline and fill. At `t = .5` start with `H = x` and add a bias of `.5` to the red head only where the cue is withheld. That makes one unit of squared velocity error per hidden pixel.

| Exact check | Result |
|---|---|
| Red bias, full loss | `36/4096 = 9/1024`; derivative in the bias `144/4096`. With all cues present the loss is zero; with all 64 hidden it is `78/4096` because of the ring. |
| Restrict the mean to visible cue sites | Loss and derivative both zero. The hidden-only mean is `1/4`. These are different reductions. |
| Unit velocity error on every scalar | Weight sum `1808` (36 interior, 28 inner ring, 36 outer ring, 924 far background pixels). Element mean `113/256`; dividing by weight sum gives 1. |
| Add a hypothetical bypassed row with unit alpha error independent of the bias | Mean `(36+1088)/8192`; bias derivative halves. Bypass needn't mean zero loss. |
| One interior pixel at squared error 4 vs three in another row at 1, all channels, zero elsewhere | Averaging regional means gives `5/2`, pooling the regions gives `7/4`, full batch gives `7/2048`. An empty regional mean is undefined. |

### Why stage 2 is a separate question

Appendix F.2 reports a coefficient of .01 on Eq. 18. This uses the **control path** of the score Jacobian `J` (Appendix D.1, Eq. 21). The gradient equivalence in Eq. 17 concerns Eq. 16 under Assumption 4.1, not this simplified penalty. For a fixed matrix, averaging `rᵀ(JJᵀ−JJ)r` over all sign vectors gives `½‖J−Jᵀ‖²` in Frobenius norm. For `J = [[0,1],[0,2]]`, the four values sorted are `−1, −1, 3, 3`. Mean 1; two diagonal copies give 2. This is a trace, not a per-coordinate mean.

**Our conversion check.** With independent standard Gaussian noise and fixed conditioning, the score is the conditional mean of `−z/t` given `x_t` and that conditioning. Since `z = x_t + (1−t)y`, this gives `−[x_t + (1−t)v*]/t` for conditional-mean velocity `v*`, `0 < t < 1`. Applying this formula to a nonsymmetric test field scales the squared asymmetry by `((1−t)/t)²`: `9801, 1, 1/81` at `.01, .5, .9`. That's a test field, not an exact score. The head floor doesn't replace physical time here. This neither isolates the control path under self-conditioning nor validates .01 for rectified flow.

## How to run

From the repository root, Python 3.10 or newer, standard library only. No weights or downloads. The [script with built-in fixtures](micontrolnet_balancing.py) prints the first table. The [CPU tests](test_micontrolnet_balancing.py) also check the remaining examples and compare the table with this page.

```sh
cd research/micontrolnet-balancing
python micontrolnet_balancing.py
python -m unittest -v test_micontrolnet_balancing
```

## Sources

- Shikun Sun and colleagues, [Minimal Impact ControlNet: Advancing Multi-ControlNet Integration](https://arxiv.org/pdf/2506.01672v1), ICLR 2025, arXiv v1. Sections 3–5, Appendices D–F. Our own code from the equations. The shortest-blend comparison, singularity handling, toy branch and synthetic loss checks are ours.
- [Solstice ControlNet](../controlnet), source at `028207f`: `Control.run` and `Control.add`, `Branch`, `maps.edge`, the training loop, `loss_weights` and the `x0` conversion linked above. Read for comparison, not run. No result here measures texture suppression or the response of a trained network.
- **Background:**
  - Zhang, Rao and Agrawala, [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543): zero-initialized links, and adding the outputs of several controls.
  - MGDA: Désidéri, [Multiple-gradient descent algorithm (MGDA) for multiobjective optimization](https://doi.org/10.1016/j.crma.2012.03.014), and Sener and Koltun, [Multi-Task Learning as Multi-Objective Optimization](https://arxiv.org/abs/1810.04650). It takes the shortest blend of task gradients. Here the vectors are features.
  - Xingchao Liu, Gong and Qiang Liu, [Flow Straight and Fast](https://arxiv.org/abs/2209.03003): rectified flow.
  - Hutchinson, [A Stochastic Estimator of the Trace of the Influence Matrix for Laplacian Smoothing Splines](https://doi.org/10.1080/03610918908812806): the trace from random sign vectors. We average over all of them instead.
  - Heusel and others, [GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium](https://arxiv.org/abs/1706.08500): FID.
