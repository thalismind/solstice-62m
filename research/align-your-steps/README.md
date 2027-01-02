# Align Your Steps for Regular Euler

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can we choose eight Euler steps by measuring how much the model changes its mind **within each step**, rather than by matching the **finished sprite** from a longer solve?

**Not as well on these prompts.** Our adaptation of Align Your Steps (AYS) reduced the summed interval cost from **0.55041 to 0.13845** compared with the endpoint fit. But on 16 replay prompts, mean squared error to Regular Heun 30 **rose from 0.048022 to 0.074822**. Both fits took 14 model calls per draw after calibration. We saw no clear visual advantage.

**See also:** [Solver error cross](../solver-error-cross) looks at rounding instead of step placement: in made-up numbers, equal counts of changed pixels can hide different changes.

## Results

Solstice 62M 1.0 Regular, 32×32, Prism 60M, classifier-free guidance (CFG) 4. Each row uses **16 designs and one shared seed for fitting, then 16 different designs and another shared seed for replay**. Lower means closer to the matching Heun 30 result, not necessarily a better sprite.

| Eight-step Euler grid | Fit MSE | Replay MSE | Replay mask XOR (pixels) | Replay visible RGB MAE (0–255) |
|---|---:|---:|---:|---:|
| [Uniform](uniform.json) | .076844 | .052214 | 23.625 | 14.45 |
| [Shift 0.95](shifted.json) | .077862 | .050636 | 22.688 | 14.25 |
| [Endpoint fit](fitted.json) | .072178 | .048022 | 21.625 | 14.61 |
| [Interval fit (AYS)](ays.json) | .101898 | .074822 | 36.750 | 17.24 |

[Every paired score](metrics.csv). For each sprite we measured mean squared error (MSE) over raw RGBA **before** clipping, counted pixels where the two alpha masks (`alpha > 0`) disagreed, and measured mean absolute RGB error on pixels visible in both after clipping and rounding to bytes. The table averages those scores across designs.

AYS had lower replay MSE on **3 of 16** designs against each alternative, counted separately. For scale, the 95% Wilson interval for 3/16 is 6.6–43.0% if designs are independent trials. These are selected development prompts sharing noise, not a random sample or an estimate across seeds.

### What changed by eye

One AI reader inspected the 64 replay sprites with rows shuffled on each sheet before seeing the key. There was no preference vote. Here the rows are labelled: **fitted** (endpoint), **ays** (interval), **uniform**, **shifted**.

![First eight replay prompts, conductor through laundry basket, with the four Euler grids](replay-0.png)

*The prompt asks for four peas in a row. The AYS pod looks crowded. All four rows point the drill right and give the sailboat a red sail and blue hull.*

![Remaining replay prompts, mail carrier through candlestick, with the four Euler grids](replay-1.png)

*The AYS pitchfork has an extra projection on the right. The endpoint fit gives the penguin blue instead of grey feet, even though its MSE is lower (.00847 vs .02737).*

## How it works

An Euler step keeps the velocity at the start of the step. AYS asks how far the corresponding clean estimate is from the estimates at intermediate noise levels. A schedule can spend shorter steps where those differences are costly.

**Source:** Amirmojtaba Sabour, Sanja Fidler and Karsten Kreis, [Align Your Steps: Optimizing Sampling Schedules in Diffusion Models](https://arxiv.org/abs/2404.14507), [paper](https://arxiv.org/pdf/2404.14507), equations 9–12 and Appendix B.1, Algorithms 1–2. We wrote [our implementation](ays.py) from the paper, not from imported schedules or code. We adapt its additive interval objective and one-time-at-a-time search. The paper derives a bound for stochastic sampling. Here it is a **proxy**, not a KL bound for deterministic, guided, self-conditioned Euler.

**Related, not used:** Watson and others, [Learning to Efficiently Sample from Diffusion Probabilistic Models](https://arxiv.org/abs/2106.03802), also add up a cost for each step, and find the best schedule exactly with dynamic programming. We move one time at a time.

### Converting to rectified-flow time

For `x_t = (1−t)x_clean + t ε`, set `s=1−t` and `σ=t/(1−t)`. The clean estimate implied by velocity `v` is `D=x_t−t v`: stepping from t to a gives `(a/t)x_t + (1−a/t)D`. In equation 10, `s² σ′/σ³ = ((1−t)/t)³`. For an interval from b down to a, hold the estimate at b fixed and compute the per-entry cost:

```
∫[a,b] ((1−t)/t)³ E[(D(x_t,t) − D(x_b,b))²] dt
```

- **Forward pairs:** to move from a to a noisier b, use `r=(1−b)/(1−a)` and `x_b=r x_a+sqrt(b²−r²a²) ε_new`. Each increment uses fresh noise. At b=1 the result is independent pure noise.
- **Last step:** the integral down to zero diverges for a nonzero limiting discrepancy. We borrowed the endpoint fit's last positive time, **3/64**, optimized only the seven intervals above it and appended the same Euler step to zero. The [model](../../model.py) retains its 0.05 velocity denominator floor even at 3/64. No evaluation at zero.

### Fitting and replaying the grids

1. **Match the inputs.** Use the [prompts in order](development.json) (`prompt`, not `foil`), with `pixel art, 32px, ` as prefix. Keep batches of 32 to preserve numerical layout. Score the first half at seed 18276341 for fitting and the second at 90427163 for replay. All methods share the starting noise within each batch. Prism ran in float32; the generator used eager PyTorch 2.15 with bfloat16 autocast on an RTX 3090.
2. **Reuse the references and controls.** Regular Heun 30 ends with Euler (59 conditional and 44 unconditional calls). The [endpoint search](../optimized-timestep-placement/fit_timesteps.py) compared uniform and shifted times, then moved each interior time towards either neighbour in two sweeps, minimizing raw error to Heun. The best feasible shift used `0.95t/(1−t+0.95t)`. All four Euler grids use eight conditional calls and six unconditional calls, with CFG active at `t ≤ 0.75001`.
3. **Measure interval costs.** Use the first 16 raw Heun outputs as clean proxies. Take two independent forward paths per design (CPU seed 3101), shared across candidate intervals. With no reverse history, use zero self-conditioning for these probes only. Probe multiples of 1/64 from 3/64 to 1, the saved endpoint times above zero, and all intervening cell midpoints. Multiply each midpoint discrepancy by the exact integral of the weight over that cell, keeping the same upper anchor b throughout an interval. This replaces the paper's importance sampling. Cost: 127 conditional and 95 unconditional batch calls.
4. **Move six times.** Start uniform except for the fixed 3/64. Sweep high to low twice. Try 11 evenly spaced indices strictly between neighbouring times, rounded and deduplicated, plus the incumbent. Keep only strict reductions at 14 calls. No endpoint scores enter these updates. Freeze the grid before sampling with the [sampler's usual self-conditioning](../../generate.py).

The selected grid was `1 → .765625 → .640625 → .5625 → .453125 → .296875 → .125 → .046875 → 0`. It crosses the CFG switch on a different interval than the endpoint fit. The fits used different search budgets and AYS borrowed endpoint information. Both splits had been used in earlier work; prompts and seed change together. This comparison can't isolate the effect of the objective alone or establish visual quality, speed or transfer to another model. No default change.

## Run the public replay

From the repository root with NumPy, PyTorch and pytest:

```sh
python research/align-your-steps/replay.py
python -m pytest -q research/align-your-steps
```

[Replay](replay.py) repeats the search from the [interval table](search.json), checks the trace and [AYS sampling calls](audit.json), then pairs the recorded scores by design and reports means and differences. The [CPU tests](test_ays.py) also check forward coupling, cell weights, the terminal constraint and the call budget. No weights or downloads are needed.

This replays the search and reductions, **not** image generation or extraction of scores from pixels. The raw tensors aren't bundled. Rebuilding the interval table requires clean calibration proxies, matching conditioning and a denoiser callback returning `x_t−t v` for `probe` in [ays.py](ays.py). The grid files record exact times for the research comparison, not built-in sampler profiles.
