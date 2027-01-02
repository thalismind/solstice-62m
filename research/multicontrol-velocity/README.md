# MixDiffusion: multi-control velocity mixing

*Inference · [Solstice 62M](../../README.md) · [Research](../README.md)*

Can we add the changes from two control maps? **Sometimes.** In our Gaussian examples, independent measurements on separate independent axes add. A copy counts once. Two measurements of the same coordinate with independent errors can give a different answer from either summing or averaging. Even knowing both single-map predictions and their variances doesn't tell us which case we have.

[The prototype](multicontrol_velocity.py) combines predictions for **one** rectified-flow evaluation. Two maps cost three backbone predictions per text input. **No sprites were drawn or tested.** This is a CPU check of the maths and call order, not a sampler option, a speed measurement or evidence that sprites follow the maps better.

**See also:** [Uni-ControlNet](../uni-controlnet-spatial) puts both maps into one shared branch. [AnyControl visibility](../anycontrol-visibility) checks which values of two overlapping maps are still right where one object covers another. [Cocktail](../cocktail-spatial-guidance) checks where an edit to the attention of one spot can spread. [UniControl routing](../unicontrol-routing) checks what one network that is told both tasks can do when two maps conflict.

## How it works

[MixDiffusion](https://arxiv.org/pdf/2607.17634v1) (Wan, Han, Xu, Xiao and Nie) already gives the velocity rule in “Generalization to Flow Matching”, equations 10–20. Run the model without maps, then with each map alone. Add the **changes from the same base**, not the predictions themselves. We keep the text fixed within each calculation and count only maps as extra conditions. Nan Liu and others, [Composable Diffusion](https://arxiv.org/abs/2206.01714), earlier added such changes from a shared unconditional prediction, for several prompts.

```text
b   = no-map velocity on this text input
v_i = complete velocity with only map i active
a_i = intensity × weights[i]
M   = b + Σ a_i (v_i − b) = (1 − Σ a_i)b + Σ a_i v_i
```

- **Full** intensity is 1. Two unit gains give `v1 + v2 − b` (Eq. 20). Two half gains give the average. The code doesn't normalise the gains.
- **Quadratic** intensity is `t²`. We transfer the paper's noise schedule (Eqs. 8–9) to velocities using actual evaluation time, including substeps. With two unit weights the base coefficient is `1 − 2t²`. This fades even a single map towards the base. It is not an estimate of overlap. Squared remaining step fraction agrees on a uniform full reverse grid, not in general.
- **Feature addition** is different. [Zhang, Rao and Agrawala](https://arxiv.org/pdf/2302.05543v3), ControlNet §3.4, add branch outputs inside one backbone. [Solstice's control hooks](../../solstice_control.py) scale features before nonlinear decoding. Summing features need not sum velocity changes. We use that distinction for the cost comparison only. The weights here act on outputs, not on those hooks. [MaxFusion](../maxfusion-variance) is another rule for features: it picks by relative spread across channels.

### Example: one evaluation

From this folder, with CPU PyTorch:

```python
import torch
from multicontrol_velocity import mixed_velocity

values = {"positive": {None: 2, 0: 5, 1: 10}, "empty": {None: -1, 0: 1, 1: 3}}


def predict(x, t, arm, guidance, sc, index):
    return torch.full_like(x, values[arm][index])


x = torch.zeros(1, device="cpu")
assert mixed_velocity(predict, x, 0.5, [1, 1]).item() == 13
assert mixed_velocity(predict, x, 0.5, [1, 1], schedule="quadratic").item() == 4.75
assert mixed_velocity(predict, x, 0.5, [1, 1], guidance=4).item() == 37
```

The caller supplies a read-only `predict` returning a floating velocity with the shape and device of `x`. `None` bypasses every map; a zero-valued map isn't the same thing. An integer enables only that map. Hold the model, state, time, guidance and incoming self-condition fixed. The mixer requests one base per text input even when its coefficient is zero, skips zero-gain maps and never caches across evaluations.

Following [the sampler's `_integrate`](../../generate.py), guidance-distilled inputs get the positive text alone, with guidance `g` passed through on every call. Regular also uses just positive text if `g = 1` or `t > 0.75 + 1e-5`. Otherwise mix separately for positive and empty text, **each with its own base**, then apply classifier-free guidance (CFG): `M_empty + g (M_positive − M_empty)`. With the same weights and no intervening nonlinear edits this equals guiding each prediction first, including the base. Applying maps only to positive text is different.

Keep one trajectory. Apply shared edits after guidance, update self-conditioning once per evaluation if enabled, and use the final velocity `v` in the solver (Euler: `x + (t_next − t)v`, a negative step). A Heun corrector needs fresh predictions at its predictor state.

## Clean estimates and velocities have different units

For clean `X` and noise `E`, the state is `x = (1 − t)X + tE` and the target is `V = E − X`. For any returned velocity `v`, `implied_endpoints` gives

```text
clean = x − tv           noise = x + (1 − t)v           Δclean = −t Δv
```

Both endpoints commute with the affine mix above because its coefficients sum to one. At `t = 1` all noise estimates equal `x` even when velocities differ. At `t = 0` all clean estimates equal `x`. Mix velocities directly rather than dividing by zero at either end. Uniform reverse Euler with `S` steps last evaluates at `1/S`, not zero.

**Worked example** (`note` in [cases.csv](cases.csv)): `t = 0.5`, `x = 0.3`, unit Gaussian prior, independent readings `0.7, −0.2` with precisions `25, 4`. The base velocity is zero; the singles are `−20/27` and `2/3`. They pull in opposite directions.

| Method | Change in clean estimate | Change in velocity |
|---|---:|---:|
| Add both changes at unit gain | 1/27 ≈ 0.037 | −2/27 |
| Average the two predictions | 1/54 | −1/27 |
| Condition on both readings, or use gains 27/31 and 6/31 | 8/31 ≈ 0.258 | −16/31 |

Here the sum **undershoots**. The positive 0.037 and 0.258 are clean changes, not velocities.

**The clean head has a floor.** [The model](../../model.py) returns `(x − raw)/d` for a clean head, with `d = max(t, 0.05)`. Its implied clean estimate is `(1 − t/d)x + (t/d)raw`, not necessarily `raw`. If the head gives the exact clean posterior mean, the returned velocity is `t/d` times the ideal one. At `t = 0.01` in the same example that gives `−748/9831` instead of `−3740/9831`. At zero it gives zero, whereas the ideal conditional velocity for clean-only measurements and independent noise is `−x`. This is a hypothetical head, not a claim about learned outputs: a head could learn `x − d v`. Use returned velocities and keep physical `t` in the gains.

## When does the probability argument work?

Fix the noisy state, time and shared context. Suppose the experts describe one population, with a common base and compatible observations. If the reports are independent **given the velocity target as well as the state and context**, the joint posterior is proportional to the product of the two single posteriors divided by the base (Eqs. 5, 15). For Gaussian velocity distributions with scalar precisions `J` (inverse variances), the mode is the mean:

```text
J12 = J1 + J2 − J0
v12 = (J1 v1 + J2 v2 − J0 b) / J12                     (Eq. 19)
```

The corrected precision must be positive. A zero or negative value doesn't define a Gaussian. Equal variances **including the base** give unit gains, not merely equal sensor accuracy. A guided or distilled velocity need not be an exact conditional mean.

The proportionality matters. Appendix Eq. 24 also factors the evidence given the state alone, which need not hold. For a fair bit and two conditionally independent 75%-accurate reports both saying 1, the evidence is `5/16`, not `1/4`. The quotient sums to `5/4`. Normalising leaves the mode unchanged but gives a posterior mean of `9/10`, not the unit-gain result `1`. [Exact checks](test_multicontrol_mixdiffusion.py) cover this and invalid precisions.

### Two measurements of one coordinate

Let `X` be centred Gaussian with variance `s²`, `E` independent standard Gaussian, and `C_i = X + η_i`. For this calculation the centred Gaussian errors are independent of each other and of `X,E`. Fixing `V,x` fixes `X`, so the errors alone determine whether the reports factor given the target. Measurement precision `P_i = 1/Var(η_i)` is **not** velocity precision `J_i`. For `t > 0`, clean precision given `x` is `D = 1/s² + (1 − t)²/t²`. Each reading adds `P_i`. Since `X = x − tV`, the corresponding velocity precisions and Eq. 19 gains are

```text
J0 = t²D = (1 − t)² + t²/s²       Ji = J0 + t²P_i
a_i = Ji / (J0 + t²(P1 + P2))
v12 = b + a1(v1 − b) + a2(v2 − b)
```

Supply these gains as `weights` with `schedule="full"`. For finite positive precisions each gain is below one at positive time but their sum exceeds one. Weak readings relative to `D` approach unit gains. Strong readings approach their precision shares: nearly halves for equal strengths, nearly `0.9, 0.1` for `900000, 100000` at half time with unit prior. At zero the finite-form gains tend to one but the changes vanish. Assuming a unit prior in the variance-4 example fails at every positive test time.

### Identical predictions, different answers

At `t = 0.5`, `x = 0`, unit prior, both readings 1, each error variance `1/2`, **all three cases** give `b = 0`, `v1 = v2 = −1`, and single-report velocity variance 1. The sum is always `−2`, the average `−1`, and the independent-error formula `−4/3`.

| Errors | Report covariance given V and x | Given x alone | True joint velocity | Joint velocity variance |
|---|---:|---:|---:|---:|
| Independent (`repeat`) | 0 | 1/2 | −4/3 | 2/3 |
| Correlation 1/2 (`shared`) | 1/4 | 3/4 | −8/7 | 6/7 |
| Copied reading (`copy`) | 1/2 | 1 | −1 | 1 |

Count a copy once. The average works for the copy but loses information for independent readings. Consistent exact duplicates also add nothing; conflicting exact readings or inconsistent copies are outside the joint support. These are singular constraints, not two finite-precision experts to average.

### Different coordinates and two kinds of independence

For linear reports `C_i = H_i X + η_i`, the cross-covariance given `x` is `H1 Cov(X given x) H2ᵀ + Cov(η1, η2)`. For Gaussian reports, zero means conditional independence. With independent errors it's orthogonality under that **conditional covariance** that matters, not whether two maps have different names.

| At half time, state (1/3, −1/5), readings (1, −2), unit error variances | Cross-covariance given x | Unit-gain sum | True joint velocity |
|---|---:|---|---|
| Independent axes | 0 | (−4/9, 6/5) | same |
| Directions (1, 1) and (1, −1), unit prior | 0 | (5/6, −17/10) | same |
| Axis readings, prior correlation 0.6 | 15/91 | (2897/18018, 4597/6006) | (8/189, 148/189) |
| Directions (1, 0) and (1, 1), unit prior | 1/2 | (28/45, 16/15) | (68/165, 212/165) |
| Independent axes, error correlation 0.5 | 1/2 | (−4/9, 6/5) | (−19/20, 91/60) |

Using full precision matrices in `J12⁻¹(J1 v1 + J2 v2 − J0 b)` recovers the means and covariances for independent errors, including the oblique directions and correlated prior. This matrix extension is an arithmetic check, not part of the scalar mixer. **One gain per map can be impossible.** Pair `silent` with the second coordinate of `axes`: map one changes no mean but reduces uncertainty. Map two changes the mean by `(−1, 6/5)`; the joint change is `(−2/3, 6/5)`. Its gain would have to be both `2/3` and `1`.

Why can the sum work when the error model fails? For ideal conditional means and `0 < t < 1`, the noisy-state score satisfies `−t ∇x log p(x given C) = x + (1 − t)v_C`. At fixed context, where the densities exist, let `R = p(C1,C2 given x) / [p(C1 given x)p(C2 given x)]`. Subtracting scores gives

```text
v12 − (v1 + v2 − b) = −t/(1 − t) ∇x log R
```

Independence given `x` suffices; only the gradient needs to vanish. This is **not** the target-conditioned independence used for Eq. 19. In `cancel` at half time, shared clean variance `1/2` cancels error covariance `−1/2`. The sum is exact (`−4/3`); treating the errors as independent gives `−1`. Neither the scalar rule nor the score argument supplies automatic weights for real maps.

## How we checked

No subjects, random seeds, model weights, training or images. We chose fixed CPU inputs because the correct answers are known. These are deterministic identities and counterexamples, not sampled success rates.

- [Exact conditioning](multicontrol_overlap.py) transforms the joint covariance of clean signal, noise and errors, then conditions on the state and both readings in either order. It does **not** use the fusion rule to construct the answer. We checked 15 examples at `0, 0.01, 0.049, 0.05, 0.051, 0.5, 0.9, 1`, plus eight compatible hard duplicates and 16 incompatible pairs.
- [Saved results](cases.csv) use fractions, semicolons for vectors and row-major matrices, blanks for inapplicable fields. `joint` and `joint_cov` are the direct answer. `sum_deltas` includes the base. `precision_mix` and `pooled_cov` deliberately assume independent errors even where that fails. The final three columns distinguish an ideal raw clean head, its returned velocity and the implied clean estimate.
- [Overlap tests](test_multicontrol_overlap.py) replay the table and feed the `note` gains through both schedules at all eight times, with reflected inputs and a fixed empty-text offset at guidance 3. Velocities and `noise − clean` agree with the expected guided interpolation within `1e-12` in float64.
- [Mixer tests](test_multicontrol_velocity.py) use two signed `4×2×2` fields and the multipliers in the code example. They check tensors, callback inputs and these results:

| Setting | Output multiplier |
|---|---:|
| No maps; second map only | 2; 10 |
| Full weights (1, 1); (0.5, 1) | 13; 11.5 |
| Quadratic (1, 1) at `t = 1, 0.5, 0` | 13; 4.75; 2 |
| Full (1, 1), guidance 4 at half time, Regular; distilled | 37; 13 |
| Quadratic (1, 1), Regular guidance 4 at half time; at zero | 17.5; 11 |

### Cost per item

Count logical forward rows, not launches. For `L` text inputs across all evaluations (one per evaluation plus one whenever CFG runs) and `N` active maps per input, feature addition needs `L` backbone rows, the mixer `(N + 1)L`. Both need `NL` branch rows. No shared prefix assumed. We counted requests on synthetic evaluation grids; no solver, branch or model was run.

| Uniform reverse grid, two full maps, guidance 4 | Evaluations | Feature-add backbones (derived) | Mix backbones | Branches either way |
|---|---:|---:|---:|---:|
| Distilled Euler 20 | 20 | 20 | 60 | 40 |
| Regular Euler 20 | 20 | 35 | 105 | 70 |
| Regular Heun 30, no final corrector | 59 | 103 | 309 | 206 |

## Reproduce

From the repository root with Python 3.10+, NumPy, CPU PyTorch and pytest. The second command reproduces the CSV on standard output and compares it without overwriting it.

```sh
d=research/multicontrol-velocity
CUDA_VISIBLE_DEVICES='' python -m pytest -q --confcutdir="$d" "$d"
python "$d/multicontrol_overlap.py" | diff -u "$d/cases.csv" -
```
