# FlowSteer with an original-image anchor

*Distillation · [Solstice 62M](../../README.md) · [Research](../README.md)*

Can we start a short step on the teacher's path without losing the original image's contribution to the student gradient? **Yes. Ask the student two questions.** One uses the original image and noise. The other asks for the velocity that would cover four teacher steps in one. Only the second starting point changes.

This is a [CPU equation check](flowsteer_equations.py), not a training or image-quality comparison.

**See also:** [Flow map matching](../flow-map-matching) checks jumps between any two noise levels, and what a round trip can notice.

## Step 0: dataset decision

The unit is one velocity calculation at a known boundary. We need to vary the image while holding the noise and conditioning fixed, distinguish inside from outside a silhouette, and know the teacher's next state independently. A dataset image or a generated sprite wouldn't give a known trajectory or derivative. Use a literal 32×32 RGBA tensor with a 3×3 opaque square on transparent background. Change its red values without changing its mask. Reuse the same inputs for both starts and include both ends of the grid. No selection, split, seed, external labels, model weights, calibration or held-out data. These fixtures check arithmetic only.

## What we took from FlowSteer

In a short distillation step the student tries to land where a slower teacher would land. But where should the teacher **start**? Mixing an image with noise gives a point on a straight line. Running the teacher from the same noise need not pass through that point. Ke et al. call this the teacher trajectory mismatch.

We take the contrast in [FlowSteer](https://arxiv.org/pdf/2511.18834v1), Algorithms 1 and 2, lines 5–7: start from the mixture or follow the teacher to the boundary, then solve the next interval. This is **not** a reproduction of Online Trajectory Alignment. We query the student at the boundary, not at a random point on the chord inside the interval (lines 8–9). We add an original-image objective in **both** cases. No adversarial loss, scheduler change or handoff from a previous student step. Matching teacher starts doesn't test what happens when the student follows its own path.

## How it works

Solstice uses `t = 0` for the image and `t = 1` for noise. The image `x` is the original dataset image in [model-space RGBA](../../solstice_data.py), not a Solstice draw or a teacher output. Keep its full caption, a single Gaussian noise draw `e`, guidance input `w` uniform from 1 to 7 and a uniformly chosen integer `k` from 1 to 10 fixed across the two calls and both alternatives. Use `t = k/10` and interval length `d = 0.1`. The equations below leave the shared caption and guidance implicit.

**1. Image path.** Query the student `S` on the mixture `m`. The teacher has no part in this calculation.

```text
m       = (1 − t)x + t e
L_image = mean(W(x) × (S(m,t) − (e − x))²)
```

[Channel weights](../../solstice_data.py) come from the original alpha. RGB gets 1 on foreground (`alpha > 0`) and 0.15 elsewhere. Alpha gets 1 everywhere. Wherever a zero-padded 3×3 neighbourhood contains both foreground and background, add 0.5 to RGB and 1 to alpha. The mean divides by the number of elements, **not** the sum of weights.

**2. Local teacher path.** Only the start `z` changes:

| Start | State at `t` | Extra teacher steps before the local solve |
|---|---|---:|
| Mixture | `z = m` | 0 |
| Teacher prefix | From `e` at 1, follow the frozen teacher down to `t` | `4(10 − k)` |

Use a 40-step Euler grid, each step subtracting `1/40` times the teacher velocity at the current state and time. Keep each row at its own boundary; the batch runs to the longest prefix (at most 36 calls). From either start, take **four more** teacher steps to `t − d`. This [local solve](../../distill.py) gives the target for the second student call:

```text
u       = (z − z_next) / d          so z − d u = z_next
L_local = mean((S(z,t) − u)²)
L       = L_image + L_local
```

The solve and prefix are detached. Even at `k = 1`, when the solve ends at zero, the target is a **velocity**, not a new clean image. All pixels and channels have equal weight in `L_local`: the original silhouette need not line up with a teacher trajectory. There is no teacher mask or extra outline or palette term.

**Where the gradients go.** The two calls share student parameters even when their inputs coincide. For `D` elements including batch and channels, the derivatives with respect to the two outputs are `2 W(x) (S(m,t) − (e − x)) / D` and `2 (S(z,t) − u) / D`. Backpropagate each through its own call and add their parameter gradients with coefficients **1 and 1**. Don't average the targets or halve the sum. Changing `z` can change `u` as well as the second prediction. It cannot change the first gradient at fixed inputs and parameters.

## CPU results

The [fixture](flowsteer_equations.py) replaces the teacher by `T(y,t) = y + w t + 0.25` and the student by `S(y,t) = b y` at `b = 0.5`. The constant in `T` stands in for conditioning. Instead of random draws, every noise element is 0.25 and `w = 1 + (k mod 7)`. Alpha is +1 inside the square and −1 outside. Only red inside the square is nonzero among the colour channels. Zero visual subjects or random seeds; these are deterministic calculations, not estimated rates.

| Boundary | Local start | Red | Image loss | Local loss | Image derivative in `b` | Local derivative in `b` | Sum of derivatives |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.7 | Mixture | +0.5 | 0.441462 | 0.859606 | 0.080300 | −0.203984 | −0.123684 |
| 0.7 | Mixture | −0.5 | 0.442649 | 0.859021 | 0.079332 | −0.202613 | −0.123281 |
| 0.7 | Teacher | +0.5 | 0.441462 | 0.687998 | 0.080300 | 0.174193 | 0.254493 |
| 0.7 | Teacher | −0.5 | 0.442649 | 0.687998 | 0.079332 | 0.174193 | 0.253525 |
| 1 | Either | +0.5 | 0.324126 | 16.496019 | −0.146908 | −2.030765 | −2.177673 |
| 1 | Either | −0.5 | 0.324920 | 16.496019 | −0.148495 | −2.030765 | −2.179260 |

**What the local term misses.** At `t = 1` both starts are exactly noise. The local gradient alone cannot distinguish the two colours. The image gradient still can, even with the same mask: the change in the total derivative from −0.5 to +0.5 is `2 × 0.25 × (1 + 8 × 1.5) / 4096 ≈ 0.001587`. At `t = 0.7` the prefix still sees no change in colour, but the mixture contains some of the image. The local losses refer to different states; a lower value here doesn't pick a better start.

**How we checked.** The [tests](test_flowsteer.py) use all ten boundaries out of order in one batch. They compare the starts and the endpoints recovered from the local gradients with an independent double-precision Euler calculation, build the weights by hand, and check both output derivatives and their sum through `b`. Both starts passed. The teacher received no gradient. No optimizer, learned model, data loader or image evaluation is involved.

## How to run

From the repository root with CPU PyTorch and the [test dependencies](../../requirements-dev.txt) installed:

```sh
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python research/flowsteer/flowsteer_equations.py
python -m pytest -q research/flowsteer
```

The script prints both colours for each start. Checked with Python 3.12 and PyTorch 2.16 on CPU.

## Sources

- Lei Ke et al., [FlowSteer: Guiding Few-Step Image Synthesis with Authentic Trajectories](https://arxiv.org/pdf/2511.18834v1), §§4.1–4.3, equation 3 and Algorithms 1–2: teacher prefixes and the comparison with straight-line starts.
- Xingchao Liu, Chengyue Gong and Qiang Liu, [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/pdf/2209.03003v1), §2.1, equation 1: straight-line velocity regression, with the image at time zero here.
- Tim Salimans and Jonathan Ho, [Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/pdf/2202.00512v2), Algorithm 2: matching several teacher steps in one student step. Solstice's `step_target` uses rectified-flow velocities, here four Euler steps rather than two DDIM steps. The two-loss sum and its RGBA weighting are Solstice choices.
