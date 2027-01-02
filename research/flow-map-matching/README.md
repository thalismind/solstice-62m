# Flow map matching

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

An image model normally turns noise into a picture in many small steps. At each step it only says which way to move and how fast: that is its velocity. A **flow map** is a network that jumps instead. You give it a picture at one noise level and name another level, and it goes straight there.

**No model was trained or run, and no sprites were drawn or tested.** These are calculations on made-up points with known paths. They show what an equation can and can't notice, not what a trained network does.

The paper trains a flow map from scratch with two checks added together:

- **Derivative part.** As you move the stopping level a little, does the landing point move at the right velocity?
- **Cycle part.** Jump out to another level and back. Are you where you started?

**What can go unnoticed without the cycle part?** In our example, jumps towards the picture are right, but a full jump towards noise lands ¼ too far to one side. First we check only jumps towards the picture, each after a jump out to noise. The derivative part sees nothing there: its loss is zero. The round trip misses by ¼, so the cycle loss is ¼² = **0.0625**. If we also check jumps towards noise, the derivative part does notice, with a loss of **0.25** on those. So the cycle part sees the error directly, but this doesn't show that training without it ends in the wrong place.

**Is it enough to start off correctly?** No. We took a map that stays put for a jump of length zero and sets off at the right velocity, then added an error that grows with the square of the jump length. Both of those checks still passed. Two half jumps and one full jump landed up to **0.13930** apart in one coordinate.

**See also:** [Improved Reflow](../improved-reflow) matches the teacher's whole journey instead of any jump between two levels. [FlowSteer](../flowsteer) asks where a short teacher step should start.

## Whose part is whose

| Part | From |
|---|---|
| The two-time map, the losses and the proofs | The paper: Boffi, Albergo and Vanden-Eijnden |
| A loss called `lagrangian`, with the derivative part and no cycle part | A small JAX example by Boffi, the paper's first author. Its README calls it **unofficial** and says it does not recreate the paper's exact experiments |
| The made-up paths, the deliberate mistakes and all numbers under Results | Ours. We wrote the paper's equations again in PyTorch. We read the JAX example but did not run it |

We found no official code for this paper (checked 2 January 2027). The authors do have an official repository for a [later paper](https://github.com/nmboffi/flow-maps). Leaving out the cycle part is a difference, not a demonstrated mistake: the example [draws jumps in both directions](https://github.com/nmboffi/flow_map_matching_public/blob/d44007a921db19bea73af7d16ddbea1921149431/py/launchers/learn.py#L482-L567) for that loss, and we did not test what it learns.

## How it works

Boffi, Albergo and Vanden-Eijnden's [Flow map matching with stochastic interpolants](https://arxiv.org/abs/2406.07507v2) gives a map two times: where to start and where to stop. It also gives several ways to check that map. The important distinction is **what we already know**: a pair of endpoints, a velocity at every point, or another map.

We use `t` for starting noise and `s` for ending noise. Drawing goes from 1 to 0. The [paper](https://arxiv.org/pdf/2406.07507v2) uses `s,t` for start and end on the opposite clock. Substitute `1−t, 1−s` respectively. Its interval velocity is the negative of ours. With `d = t−s`, its equation 4.1 becomes

```text
F(x,t,s) = x − d u(x,t,s)                 jump with average velocity u
∂s F     = u − d ∂s u                     change with ending noise, holding x,t fixed
```

At equal times, `F(x,t,t) = x` for any finite `u`. For the right map, `u(x,t,t)` is the instantaneous velocity `v(x,t)`. The two time derivatives there are `−v` at the start and `+v` at the end. Only their sum vanishes. Returning `x` early at equal times can lose both derivatives. Away from equal times, the average need not equal either instantaneous velocity.

For an exact map, splitting the journey at `m` should make no difference: `F(F(x,t,m),m,s) = F(x,t,s)` (equation 3.8). In particular, going out and back should recover the input.

### Given endpoint pairs: direct flow map matching (FMM)

Take a clean point `c` and noise endpoint `e`. At noise level `r`, the straight path is `I(r) = c + r(e−c)`. Its slope is `e−c`. Different pairs can cross, so the velocity of the flow is the **mean** of these slopes given the current point and time (equation 3.3).

For equation 3.17 and Algorithm 3:

1. Start with the **arrival** `y = I(s)`. Use the same map backwards to estimate a starting point `z = F(y,s,t)`.
2. Compare `∂s F(z,t,s)` with `e−c`. Differentiate just the **outer destination**, holding `z` fixed. Differentiating the whole round trip at fixed `y` gives zero for an exact inverse, not the velocity. When differentiating the loss with respect to a map parameter, keep the path through `z`.
3. Also compare `F(z,t,s)` with `y`. Add the squared lengths of both errors. The paper calls for symmetric time weights because both directions matter.

**By hand.** Translate by `(s−t) k` with `k = (0.3,−0.5)`, but add `(¼,0) × max(s−t,0)²`. Use `e = c+k`. On the 1→0 check, the inverse goes 0→1 and adds an unwanted ¼. The outer jump has the right slope `k` everywhere on this leg. It removes the translation but leaves the ¼. The two loss terms are therefore `0` and `¼²`. That is **one direction**.

On the reverse check, 0→1, the inverse goes 1→0 and adds nothing, so it returns `c` exactly. The outer jump now adds `¼ d²`, whose slope at `d = 1` is `2 × ¼ = ½`. The derivative loss is `½² = 0.25` and the cycle loss is again `¼² = 0.0625`. With both directions in the average, the derivative part alone is no longer zero. We haven't shown that the two losses have different best maps when both directions are used.

Two more distinctions matter:

- Feeding `y` straight into the outer map skips the inverse. Feeding the same pair's `I(t)` instead is a different shortcut: Appendix C.1 shows that regressing the derivative there without the cycle generally gives a conditional denoiser, not the flow map.
- Two equally likely paths from `−1` to `1` and back meet at zero halfway. Their slopes are `+2` and `−2`. Predicting zero has zero mean error but mean **squared** error 4. This illustrates the conditional variance in equation B.21, not a smooth invertible flow through a collision.

### Given a velocity or another map: distillation

Here `x` is a **start** state, `y = F(x,t,s)`. Square the length of the indicated difference and average over examples.

| Objective | Difference to measure | What changes? |
|---|---|---|
| Lagrangian map distillation (LMD), 3.11 | `∂s F(x,t,s) − v(y,s)` | Move the destination. Compare with the known velocity **at the arrival**. |
| Eulerian map distillation (EMD), 3.13 | `∂t F(x,t,s) + DₓF(x,t,s) v(x,t)` | Move the start along the flow. The destination should stay fixed. `DₓF` is the matrix of derivatives with respect to the starting coordinates. |
| Progressive flow map matching, 3.23 | `F(x,t,s) − G(G(x,t,m),m,s)` | Compare a single jump with a fixed teacher map `G` applied twice, `m = (t+s)/2`. Only the student gets a gradient. |

Both terms in each differential equation change sign together when reversing the clock. For EMD, substituting one pair's slope for the known field inside the matrix product generally changes the objective: the extra variance now depends on the map (§3.6).

We follow the loss equations where the printed recipes differ. Algorithms 1–2 prepare an interpolant at the end but use the start in the loss. We use the start. For the progressive target we use Lemma 3.13's normalized spacing (three knots, two calls). The knot formula printed in Algorithm 4 omits the division by the number of intervals.

## Results

Four 2D points × 15 ordered time pairs per family, **no random seeds**. We used straight paths for direct FMM and curved paths to make the choice of teacher state and time matter. We reused the points for the controls. These are deterministic arithmetic checks, not independent trials, so there are no confidence intervals or visual ratings.

Unless marked as a loss, each number is the largest absolute coordinate error. A loss is the mean over rows of the sum of squared coordinate errors. [Full precision results](results.json).

| Check | Correct calculation | What failed |
|---|---|---|
| Both families, equations 3.6–3.10 | Identity exact; diagonal derivatives, endpoint, inverse and split at ⅜ within `2.23e−16` | Wrong jump sign: 1.725 |
| Straight paths, direct FMM | Derivative and cycle each within `2.23e−16` | Total derivative at fixed arrival: 0.8625; skipped inverse: 0.27083 |
| Translation, four points at 1→0 | Derivative loss `1.54e−33`; full loss **0.0625** | Derivative alone missed the inverse error |
| Same translation, the reverse check 0→1 | Derivative loss **0.25**; cycle loss 0.0625 | Nothing missed: both parts see it |
| Curved paths, LMD and EMD | Both within `2.23e−16` | For LMD: wrong state 0.54167, wrong time 1.16667, average instead of derivative 0.5625, wrong field sign 2.85 |
| Curved map plus `⅛ d²(x+k)` | Identity and both diagonal derivatives still pass | LMD 0.49375, EMD 0.625, two halves versus one jump 0.13930 |
| Euler steps from 1 to 0, four points, 1 / 4 / 16 / 64 steps | Straight paths within `2.89e−15`; exact maps compose on all four grids | Curved paths: 0.5625 / 0.12823 / 0.03205 / 0.00802 |

### Which gradients matter?

We varied the coefficient of `d²(x+k)` at ⅛ and checked the derivative of the loss. The first two rows agree with central differences (step `1e−5`) within `3.9e−10`. Blocking part of the calculation **didn't change the loss value** but changed the gradient.

| Objective | Full gradient | With the indicated path blocked |
|---|---:|---|
| Direct FMM, straight | 0.86283596 | 0.61595744 if we detach the inverse result |
| LMD, curved | 0.37930249 | 0.37070556 if we detach the velocity at the arrival |
| Progressive, curved, exact teacher | 0.07365156 for the student | No teacher gradient, as intended |

Freezing the velocity field in LMD doesn't mean ignoring how its answer changes when the student lands somewhere else. That's different from the fixed two-jump target in the last row.

### Inputs and checks

For noise level `r` we chose `φᵣ(c) = c + rᵖ Bc + r k`, with `B = [[0.5,0.25],[0,−0.25]]`, `k = (0.3,−0.5)`. Solve for `c` from the start `x = φₜ(c)`. The exact end is `φₛ(c)`. For `p=1`, `e = φ₁(c)` and `u = k + Bc`; for `p=2`, `u = k + (t+s) Bc`. No division by a tiny duration. These endpoints aren't Gaussian samples.

- Points: `(0,0)`, `(1,−0.5)`, `(−0.75,0.25)`, `(0.5,1.25)`.
- Time pairs: `(1,0)`, `(0.875,0.25)`, `(0.4,0.05)`, `(0.05,0.025)`, `(0.5,0.5−2⁻³⁰)`, their reverses, and equal times at 0, 0.025, 0.05, 0.5 and 1.
- Our [CPU calculation](flow_map_matching.py) uses double precision and reverse-mode differentiation of individual map arguments. The [tests](test_flow_map_matching.py) check against path derivatives, analytical changes to both differential equations, finite differences, teacher calls and the saved values. Absolute and relative tolerances are `1e−12` for the path identities; the gradient check uses `1e−8` absolute.

## What this means for Solstice

**The released Turbo models are not flow maps, and [distill.py](../../distill.py) has none of these losses.** A Turbo model is told the noise level it starts from, not the level to stop at. Its step length is fixed by the step count it was trained for.

- **Nearest relative.** The trainer solves a short stretch with the teacher in [several small steps](../../distill.py#L509-L525) and asks the student to cover it in one. That is progressive distillation. It resembles the last row of the table above, but the teacher there is itself a flow map. Ours gives velocities.
- **What the loss measures.** For a step of length `d`, the target velocity is `(start − teacher's end) / d`. The squared velocity error is therefore the squared landing error divided by `d²`, before pixel weights and the optional extra terms.
- **No round trip.** The students only step from noise towards the picture. The cycle part needs jumps both ways, so it can't simply be switched on.

Our Euler comparison uses the same signed step as [the sampler in distill.py](../../distill.py#L345-L355), not the model. We didn't test the [time floor of 0.05](../../model.py#L361-L362) in the model's conversion from picture to velocity, or the [feedback](../../distill.py#L318-L342) some models get from their previous estimate.

## Sources and implementation differences

- **Equations used:** Nicholas M. Boffi, Michael S. Albergo and Eric Vanden-Eijnden, [Flow map matching with stochastic interpolants: A mathematical framework for consistency models](https://arxiv.org/abs/2406.07507v2), §§3–4, Appendices B and C. Their Table 1 reports lower CIFAR-10 FID for LMD than EMD at two and four steps. Those methods shared a velocity teacher. The progressive teacher was a short-interval FMM map (§4.2). Those are their image experiments, not results of this check.
- **Code read, not copied or run:** Nicholas Boffi's [minimal JAX implementation](https://github.com/nmboffi/flow_map_matching_public/blob/d44007a921db19bea73af7d16ddbea1921149431/README.md#L1-L7) is explicitly **unofficial** and does not recreate the paper's exact experiments ([MIT license](https://github.com/nmboffi/flow_map_matching_public/blob/d44007a921db19bea73af7d16ddbea1921149431/LICENSE)). Its [map](https://github.com/nmboffi/flow_map_matching_public/blob/d44007a921db19bea73af7d16ddbea1921149431/py/common/flow_map.py#L15-L57) mixes the input with a network output. In paper time, the velocity in equation 4.1 is `network−x`, not `network`. The two partials differentiate the two time slots, not space.
- **The names can mislead.** In [losses.py](https://github.com/nmboffi/flow_map_matching_public/blob/d44007a921db19bea73af7d16ddbea1921149431/py/common/losses.py#L41-L189), `lagrangian` uses the inverse and outer partial but **has no explicit cycle penalty**. `lagrangian_distill` uses a velocity teacher at the arrival. `distill` sorts the times and uses two midpoint teacher jumps. Neither `eulerian` nor `eulerian_ct` is known-field EMD. The latter adds a stopped spatial product with the pair slope; equation 3.22 prints a minus, unlike the plus in 3.13. We test 3.13, not 3.22.
- The [launcher](https://github.com/nmboffi/flow_map_matching_public/blob/d44007a921db19bea73af7d16ddbea1921149431/py/launchers/learn.py#L690-L762) selects direct `lagrangian`, not `lagrangian_distill`, and [switches losses](https://github.com/nmboffi/flow_map_matching_public/blob/d44007a921db19bea73af7d16ddbea1921149431/py/launchers/learn.py#L118-L125) in `distill` mode. Its [linear coefficients](https://github.com/nmboffi/flow_map_matching_public/blob/d44007a921db19bea73af7d16ddbea1921149431/py/launchers/learn.py#L994-L1000) give the [interpolant](https://github.com/nmboffi/flow_map_matching_public/blob/d44007a921db19bea73af7d16ddbea1921149431/py/common/interpolant.py#L17-L21) slope `x₁−x₀` in paper time. The authors' [other repository](https://github.com/nmboffi/flow-maps/blob/2f115a07fa9073553193e4b265dfc303827af2b0/README.md#L10-L12) is for a [later self-distillation paper](https://arxiv.org/abs/2505.18825).

### Earlier work

| Related paper | What was already there |
|---|---|
| Albergo, Boffi and Vanden-Eijnden, [Stochastic Interpolants](https://arxiv.org/abs/2303.08797v4), 2.10 and 2.13 | Conditional velocity and its quadratic regression, not a two-time inverse constraint. |
| Song and others, [Consistency Models](https://arxiv.org/abs/2303.01469v2), §3 and Figure 2 | Points on one trajectory map to the same low-noise boundary. The destination is fixed. |
| Kim and others, [Consistency Trajectory Models](https://arxiv.org/abs/2310.02279v3), neural jump and equation 3 | A variable destination and identity at equal times. Soft consistency uses a teacher solver followed by a stopped student, not the direct inverse loss. |
| Salimans and Ho, [Progressive Distillation](https://arxiv.org/abs/2202.00512v2), §3 and Algorithm 2 | One student DDIM step matches two teacher steps. Related to map composition, not LMD. |

## How to run

From the repository root with Python 3.10+, PyTorch 2.x and pytest. The first command prints the results as JSON. Neither command needs downloads.

```sh
python research/flow-map-matching/flow_map_matching.py
python -m pytest -q --confcutdir=research/flow-map-matching research/flow-map-matching
```
