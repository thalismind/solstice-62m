# Original-image Reflow: which endpoint comes from the teacher?

*Distillation · [Improved Reflow](README.md) · [Research](../README.md)*

Can we keep the original pixels and still get a teacher-matched pair? **Yes. Start at the image and solve towards noise.** Forward Reflow keeps the starting noise and asks the teacher for an image instead. The two procedures use the same straight-line target formula but generally produce different pairs.

This is an [independent CPU equation check](original_image_reflow.py), not a trainer, a sampler option or a comparison of trained models.

## Dataset decision

The unit here is one pair with a calculable displacement, not a visual subject. A real sprite or a generated draw would not give a known answer for the teacher solve. Use two literal 32×32 RGBA tensors: two touching opaque greys on transparent background, and an empty canvas. Together they exercise a colour step, a silhouette, hidden RGB and missing contacts. The [fixture](original_image_reflow.py) fixes the pixels, field, residuals and time inputs before scoring. Reuse both in all three calculations; no selection, split, random seed, labels, weights or external files. These tensors substitute for inputs **only in arithmetic checks**, never for training or held-out evidence. The forward example reuses an inverted endpoint to check round-trip error, not to simulate a Gaussian sample.

## How it works

Solstice puts the clean image `x` at time 0 and the noise endpoint `z` at 1. A frozen teacher supplies **one** end of each pair. Keep the same full caption and guidance scale `w` throughout the solve and for the student query.

| Pair construction | Given | Teacher solve | Clean target for weights and pixel terms |
|---|---|---|---|
| [Forward Reflow](README.md#how-it-works) | Gaussian `z` | 1 → 0, keep raw output `x` | Teacher image, not the image associated with the caption |
| Original-image Reflow | Original `x` with its own caption | 0 → 1, keep raw output `z` | The original `x`, never a reconstruction |

Here *original* means the input dataset image, not a claim about how it was made. Use [straight RGBA](../../solstice_data.py) in model units: visible RGB in `[-1, 1]`, hidden RGB zero, alpha `+1` or `−1`. A fresh Gaussian paired independently with that image gives ordinary flow matching, not an inverse pair. The forward construction is a contrast, **not** a fourth arm or a source of training or validation images for the three arms below.

For either pair, query the student on the straight line, **not** a recorded intermediate teacher state:

```text
x_t = (1 − t)x + tz        velocity target v* = z − x
x_t − t v* = x             x_t + (1 − t) v* = z
```

Zhu et al. use time `s` from noise to data, so `t = 1 − s` changes their target `x − z` to `z − x`. Euler adds `Δt × velocity` in both directions. Inversion takes **positive** steps. Don't negate the model's velocity again.

**Solstice conventions.** For a Turbo 20-step teacher with Prism 60M, the reference calculation uses 20 equal Euler steps. Inversion evaluates at 0, 0.05, …, 0.95; generation at 1, 0.95, …, 0.05. Guidance is a model input (`w` drawn uniformly from 1 to 7), not a second pass. The [clean-image head](../../model.py) already divides `state − predicted image` by `max(t, 0.05)` to return velocity. Start at 0, not 0.05. Keep raw endpoints without decoding or clipping. Reversing this grid does **not** exactly invert discrete Euler steps or guarantee Gaussian noise. The fixture replaces the whole model with a known velocity field.

## Three matched inverse-pair objectives

| Calculation | Student time | Per-image velocity loss | Extra terms |
|---|---|---|---|
| Uniform control | Uniform | `S / d` | None |
| Improved Reflow adaptation | U-shaped | `(sqrt(S + c²) − c) / d` | None |
| Pixel auxiliaries | Same U-shaped draws | Same pseudo-Huber | `0.001 G + 0.001 V` |

- **Time.** Start with `B` uniform draws `u`. For U-shaped time use `q = log(1 + u (exp(4) − 1)) / 4`; for the control use `q = u`. Pool `q` with `1 − q`, shuffle, take `B`, then map linearly into `[0.00001, 0.99999]`. This follows the authors' reflected sampler, not a literal uncentred exponential sum. The control consumes the same random draws. This changes where the student is queried, not the teacher grid.
- **Velocity.** `S = sum(W(x) × (v − v*)²)` over `d = 4 × 32 × 32` values per image; `c = 0.00054 d`. Use [Solstice channel weights](../../solstice_data.py): RGB 1 on foreground and 0.15 elsewhere, alpha 1 everywhere; add 0.5 to RGB and 1 to alpha wherever a zero-padded 3×3 neighbourhood crosses the silhouette. Apply the square root **before** averaging images. No LPIPS or extra `1 − t` factor.
- **Pixels.** Compare `x_t − t v` with the same detached original `x` at every sampled time. The [graph and vector terms](../graph-vector-shading/README.md#how-it-works) use target-defined contacts. `G` checks signed OKLab colour steps; `V` checks silhouette alpha jumps, ink contrast and inward lightness profiles. Only the predicted velocity receives gradients. There is no division by `t²`: the clean error is `−t (v − v*)`. Contacts alone cannot cover errors far from the target.

**What must match.** Hold the original inputs, design split, full captions, order, teacher, student initialization, guidance draws, optimizer, batch layout and update budget fixed. No flips or caption substitutions. Check record and caption IDs, `w`, `x` and solved `z` in order across all three arms. Check times separately: they must match between the two U arms, not between U and uniform. The first comparison changes **both** time and loss. Only the second isolates adding the two pixel terms together.

**Common evaluation.** Use the same frozen inversion, fixed uniform times, guidance, seed and batching for every arm. Report **unweighted velocity MSE** separately on fixed seen examples and held-out original designs. Don't rank unlike training losses. The [forward-pair audit](paired-evaluation.md) includes time in its pair digest and assumes two arms; it isn't an inverse-pair validator.

## CPU results and limits

The field is `v(y,t;w) = w(1+t)` with `w = 1, 2`. The predictor is deliberately artificial: `v* + t r`, where `r` is 0.5 on all four channels of the brighter pixel in the first tensor and 1 on one hidden red channel in the second, zero elsewhere. The fixture replays `u = (0.25, 0.5)` with zero-based pool indices `(0, 3)` instead of drawing random numbers. Zero visual subjects and seeds. These are arithmetic identities and rounded examples, not estimated rates.

| Check | How judged | Result |
|---|---|---|
| Inversion and generation | Sum the 20 left-endpoint velocities in each direction | `z − x = 1.475 w`; returning subtracts `1.525 w`. The round trip misses by `−0.05 w`. |
| Pair integrity | Recover both endpoints at distinct times | Both agree up to rounding. Substituting the other noise only in the target fails. |
| Time and reductions | Invert the CDF, check reflections and bounds; hand-sum weighted errors before the square root | Agreed. The example prints uniform/MSE `1.69759e−5` and U/pseudo-Huber `1.93688e−5`. |
| Pixel addition | Compare against direct scoring of `x − t² r` and check gradients | U/pixel `3.06053e−5`; both terms respond. Exact prediction gives zero; the empty target has no contacts. |
| Common metric | Each `r` has squared norm 1, so expect `mean(t²) / 4096` at the uniform times | `3.81473e−5` for the shared predictor. |

No teacher weights, data loader, training, checkpoint selection or image judging are exercised. The checks cannot establish generalization, model collapse, sample quality or whether an objective helps.

## How to run

From the repository root with CPU PyTorch and the [test dependencies](../../requirements-dev.txt) installed:

```sh
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python research/improved-reflow/original_image_reflow.py
python -m pytest -q research/improved-reflow/test_original_image_reflow.py
```

The [six tests](test_original_image_reflow.py) use the public [pixel loss helper](../graph-vector-shading/graph_vector_shading.py) and channel weights, not a trainer patch. Checked with Python 3.12 and PyTorch 2.16 on CPU.

## Sources

- Liu, Gong and Liu, [Flow Straight and Fast](https://arxiv.org/pdf/2209.03003v1), Algorithm 1: Reflow couples endpoints through a learned flow.
- Huminhao Zhu, Fangyikang Wang, Tianyu Ding, Qing Qu and Zhihui Zhu, [Analyzing and Mitigating Model Collapse in Rectified Flow Models](https://arxiv.org/pdf/2412.08175v2), §5.1, equations 11–13 and Appendix B, Algorithm 1: the two directions. We take only the reverse pairs (`λ = 0` synthetic fraction), computed on demand for one frozen teacher, not their mixed, iterated or stochastic procedures.
- Sangyun Lee, Zinan Lin and Giulia Fanti, [Improving the Training of Rectified Flows](https://arxiv.org/pdf/2405.20320v2), §4 and Table 1 D: U-shaped time and pseudo-Huber. §4.4 also describes integrating from real data to synthetic noise. See their [time sampler](https://github.com/sangyun884/rfpp/blob/f7b10a5d71c6a0079e0bd46eccce2dbf99836f09/t_dist.py) and [loss normalization](https://github.com/sangyun884/rfpp/blob/f7b10a5d71c6a0079e0bd46eccce2dbf99836f09/train.py#L128-L134) ([Clear BSD](README.md#sources)). The [Improved Reflow](README.md) adaptation supplies the RGBA weighting. The pixel addition is a separate Solstice choice, not a paper replication.
