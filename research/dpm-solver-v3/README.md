# DPM-Solver-v3 for rectified flow

*Part of [Solstice 62M](../../README.md) · [Research](../README.md) · Inference, Regular*

Can DPM-Solver-v3 use the same 19 model calls per draw as an eleven-step Euler sampler? **Yes, after calibration.** Its corrector reuses a prediction, but estimating the coefficients requires two different derivatives. Ordinary sampler outputs don't contain them.

The [CPU checks](test_dpm_solver_v3.py) verify the equations and count calls. They don't establish a speed or image-quality advantage. An exact end-to-end comparison would require the same calibration inputs and fitted coefficients, which aren't available here. We report no image comparison.

## Background

A sampler can integrate a prediction of noise, clean data or velocity. DPM-Solver-v3 instead estimates how the trained model's predictions change along the sampling path. It uses those **empirical model statistics** (EMS) to choose a change of variables for the integral. This changes how the sampler combines predictions, not which times it visits.

Regular complicates this calculation: each prediction also depends on the previous estimate of the clean sprite. We hold that input fixed while taking derivatives. During calibration we mix each clean example with the same Gaussian noise at every time, and update the clipped clean estimate only at sampler times. Intermediate integration points don't advance it. This approximates the history seen in reverse sampling; it isn't a memoryless flow. Changing the grid changes that history.

## How it works

For noise time `t` decreasing from 1 to 0, set `α = 1 − t`, `σ = t` and `λ = log(α/σ)`. Use the velocity `v` returned by [Regular](../../model.py), including its denominator floor of 0.05. The implied noise is `ε = x + αv`. The implied clean state `x − tv` differs from the raw clean prediction below the floor.

The [estimator](dpm_v3_rf_ems.py) works per channel and pixel:

1. **Spatial derivative.** At fixed time, take a Jacobian-vector product (JVP) along a vector of random signs `r`. Average `t r ⊙ (J_x ε)r` over examples to estimate the diagonal coefficient `ℓ`. The same evaluation supplies the velocity for the next step.
2. **Total derivative.** Take a second JVP along `(dx/dλ, dt/dλ) = −tα(v, 1)`. Keep the guidance branch and previous self-condition fixed. At a floor tie take the lower-time side explicitly.
3. **Regression.** Form `f = (tε − ℓx)/α`. Estimate `ℓ′` by finite differences within each smooth block, then regress `f′` on `f` for slope `s` and intercept `b`. Primes denote derivatives with respect to λ. We accumulate joint moments from the same examples for both estimates. There's no smoothing or variance floor. Nonpositive variance stops the fit; small positive variance can still give unstable coefficients.

The [solver](dpm_v3_rf_solver.py) integrates the transformed prediction with a second-order multistep predictor and pseudo-third-order corrector. The correction preserves `f` without calling the model again or updating self-conditioning twice. Each smooth block starts at first order and skips the terminal correction. Euler steps bridge the singular endpoints, the guidance switch and any change of floor regime. Predictor history resets across bridges; self-conditioning continues.

Fixed controls use the same quadrature and solver with `(ℓ, s, b)` set to `(1, 0, 0)` for data, `(0, −1, 0)` for noise or `(t, t − 1, 0)` for velocity. They need no empirical fit.

## CPU results and settings

Uniform time steps, guidance 4 at `t ≤ 0.75001`, three equal λ subdivisions per smooth interval. A call here means one conditional or unconditional branch for one example. The [budget test](test_dpm_solver_v3.py) records calls on a synthetic velocity field and compares them with `work(plan)` for the empirical and fixed solvers.

| Steps | Sampling calls (conditional + unconditional) | Calibration sites | Spatial JVP calls | Total JVP calls | Ordinary initialization calls |
|---:|---:|---:|---:|---:|---:|
| 9 | 9 + 6 = 15 | 20 | 20 + 16 | 20 + 16 | 1 |
| 11 | 11 + 8 = 19 | 26 | 26 + 22 | 26 + 22 | 1 |

Calibration columns apply **only to EMS, per calibration example**. At eleven steps that's 96 forward-mode calls plus one ordinary call to initialize self-conditioning at pure noise. Each forward-mode call computes a value **and** a tangent, so this isn't a latency estimate or a cost paid on each draw.

| Other checks | Result |
|---|---|
| Analytic fields and a small randomly initialized [SolsticeGenerator](../../model.py), seed 123 | Spatial and total derivatives agreed with analytic or finite-difference checks, including one-sided tests on the analytic field. |
| Moment regression and coefficient archive | Matched direct regression. Singular inputs, mismatched plans and nonfinite tables were rejected. |
| Integration | First-order fixed controls approached Euler with fine quadrature. A variable-coefficient example matched a separate integral computed from the start of the block. |

These are deterministic checks, not a sample of prompts or a visual assessment. No released weights, sprites or image seeds are needed.

## How to run

From the repository root with Python 3.11+ and the [test dependencies](../../requirements-dev.txt):

```sh
python -m pytest -q research/dpm-solver-v3
```

For a separate fit, construct `Plan` with the SHA-256 of a local Regular 1.0 checkpoint, a digest of the ordered calibration manifest (including batching), the encoder revision and precision, the grid (e.g. `tuple(torch.linspace(1, 0, 12).tolist())`), guidance, subdivisions and RNG seed. `load_teacher(plan, path, device)` loads through [generate.py](../../generate.py). The estimator passes tensor time directly to the frozen model so the time derivative survives.

Call `calibrate(plan, branch, batches)` outside `torch.inference_mode()`, which disables forward AD. Each batch contains clean fp32 RGBA in model space (zero hidden RGB, alpha ±1), positive and empty text conditions, each condition a `(tokens, mask, pool)` tuple. The code uses math attention without autocast. Pass the returned tables to `solve(plan, branch, noise, condition, empty, 'ems', ems=stats)`. For fixed controls use `'epsilon'`, `'x0'` or `'velocity'` without tables. Don't transfer a fit between checkpoints, grids or conditioning policies.

## Sources

- Zheng, Lu, Chen and Zhu, [DPM-Solver-v3: Improved Diffusion ODE Solver with Empirical Model Statistics](https://arxiv.org/pdf/2310.13268), NeurIPS 2023. We adapted the prediction and correction equations (§3, Algorithms 1–2) and derivative estimators (Appendix C.1, equations 56–63) to rectified flow.
- We checked the authors’ [instructions](https://github.com/thu-ml/DPM-Solver-v3), [ScoreSDE estimator](https://github.com/thu-ml/DPM-Solver-v3/blob/main/compute_EMS_scoresde.py) and [sampler](https://github.com/thu-ml/DPM-Solver-v3/blob/main/dpm_solver_v3.py) for the two derivatives and handling of corrected predictions. Our implementation is written from the equations, with a rectified-flow tangent, block-local integration and explicit self-conditioning.
- Related, not compared: Lu and others, [DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models](https://arxiv.org/abs/2211.01095), an earlier solver for guided sampling that works on the prediction of clean data.
