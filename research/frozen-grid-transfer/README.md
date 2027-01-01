# Frozen Euler grid transfer

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Do eight Euler intervals chosen for Regular also help the unchanged Turbo 8 get closer to the same reference sprite?

**No on this development replay.** With the fitted times, Regular came closer to its 30-step Heun result than with either control. Turbo moved farther away. The difference was small, and agreement with Regular doesn't tell us which sprite looks better.

![Replay prompts with the Regular Heun reference and three Euler grids for each model](replay.png)

*One column per prompt, all starting from the same noise. In column ten the reference penguin faces forward. All three Turbo penguins face left. The [prompt](development.json) doesn't specify a direction.*

## Results

Solstice 62M 1.0, 32×32, Prism 60M in float32, guidance 4. Each row shows mean squared error (MSE) to the **same Regular Heun 30 reference** for that split. Lower is closer. The last two columns are paired differences, calculated before rounding.

| Model / 16 prompts, one shared seed per split | Uniform | Shift 0.95 | Fitted | Fitted − uniform | Fitted − shift |
|---|---:|---:|---:|---:|---:|
| Regular fit | .076844 | .077862 | .072178 | −.004666 | −.005684 |
| Regular replay | .052214 | .050636 | .048022 | −.004191 | −.002614 |
| Turbo on fit prompts | .119958 | .119617 | .122248 | +.002290 | +.002631 |
| Turbo replay | .090675 | .090380 | .092541 | +.001866 | +.002161 |

The mask and colour measurements don't always agree with MSE. On replay, switching from uniform to fitted:

- **Turbo:** mean opacity disagreements fell from 35.875 to 35.25 pixels, but mean RGB error rose from 22.35 to 23.96 byte levels.
- **Regular:** disagreements fell from 23.625 to 21.625, but RGB error rose from 14.45 to 14.61.

[Fit sheet](fit.png) · [Every paired result](cases.json) · [Means and contrasts](summary.json)

## How it works

[Optimized timestep placement](../optimized-timestep-placement/) fits a grid directly to Turbo. Here **only Regular selects the times**. We freeze them and change the model, not the number of Euler intervals. No training or weight refinement.

1. **Reference.** Run Regular with 30 uniform Heun steps, ending with Euler. It feeds the last clean estimate back to the model and uses classifier-free guidance (CFG) at noise levels up to 0.75. That costs 59 conditional and 44 unconditional calls.
2. **Controls.** Start with eight equal Euler intervals from 1 to 0. Also move each time `t` to `s × t / (1 − t + s × t)` for shifts 0.8, 0.95, 1.05 and 1.25. Require eight conditional and six unconditional calls on Regular. The last two shifts push the 0.75 evaluation above the CFG cutoff, losing one call. Of the feasible shifts, 0.95 did best, but uniform still beat it on the fit prompts.
3. **Fit.** Starting at uniform, visit the seven interior times in descending order. Try moving halfway to each neighbour, then repeat the sweep at a quarter of the distance. Keep only strict improvements at equal cost. Of [33 proposals](search.json), four were infeasible and 29 distinct grids were scored. Euler never evaluates at zero. The model's 0.05 floor in the velocity calculation still applies.
4. **Transfer.** Require lower replay MSE than **both** controls on Regular before testing Turbo. Keep separate [checkpoint-bound grids](grids/) with the Regular parent's SHA-256 in each Turbo record. Turbo uses embedded guidance and takes eight calls, without self-conditioning. This matches cost **within** each model, not between them.

Selected times (float32): `1 → .875 → .75 → .703125 → .62109375 → .5185546875 → .15625 → .046875 → 0`.

## How we judged it

- **Pairs:** run all [32 prompts in order](development.json) at each seed. Score only rows 0–15 at seed 18276341 for fitting and rows 16–31 at 90427163 for replay. Each half includes one ordinary and one difficult prompt from each of eight families. Only `prompt` goes into the encoder, not `foil`. Every method gets the same starting noise within a pack.
- **Primary score:** mean squared difference in raw RGBA across all pixels, before clipping or thresholding, reduced in float64. **Secondary scores:** count pixels where alpha above zero differs; measure mean absolute RGB difference on shared foreground after clipping and rounding to bytes, then average over images. All intersections were nonempty.
- **Limits:** different prompts and seeds within this comparison, but earlier work already used this development pool. One noise draw per half can't establish variation over seeds, and both subject and seed change together. The labelled sheets were inspected by eye, not used for a preference test or prompt score.

## How to run

From the repository root after [installing](../../README.md#install) and adding [pytest](../../requirements-dev.txt):

```sh
python -m pytest -q research/frozen-grid-transfer
```

The [CPU tests](test_frozen_grid_transfer.py) replay the search using the recorded candidate losses, check the [call log](audit.json) and grid bindings, exercise the sampler with a stand-in and recompute the paired means. The recorded run reused both Heun packs and the uniform and shifted Turbo results. It made `32 × 14 + 2 × 8 = 464` additional batched calls (14,848 row evaluations including unscored rows).

To repeat from public weights instead of cached tensors, use CUDA PyTorch and two new directories. The [driver](transfer.py) loads Regular, Turbo 8 and pinned Prism 60M (downloaded on first use), builds the references and controls itself and reuses each distinct solve within the run. The [report](transfer_report.py) needs DejaVu Sans Bold.

```sh
p=research/frozen-grid-transfer
python "$p/transfer.py" runs/grid-raw
python "$p/transfer_report.py" runs/grid-raw runs/grid-report
```

The original run used eager PyTorch 2.15.0+cu132 with CUDA bfloat16 autocast on an RTX 3090. The public adapter passes explicit times to the same integration loop rather than a custom sampler argument. This is **not** the built-in Regular fitted profile. Numerical differences may change the search: the driver saves `fit.json` and stops if the times differ, or omits Turbo if Regular fails the replay check. Raw tensors are not included in this folder. The filenames in the recorded call log identify the original solves, not required inputs.

## Sources

- **Background:** Bao Nguyen, Binh Nguyen and Viet Anh Nguyen, [Bellman Optimal Stepsize Straightening of Flow-Matching Models](https://arxiv.org/abs/2312.16414), sections 3–4. BOSS separates choosing a schedule from refining the network. We use neither its dynamic programming nor its refinement.
- **Related shift:** Esser and others, [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206), equation 23. Same curve, but the factor here is selected by fit error, not resolution.
- **Our code:** the [coordinate search and grid adapter](../optimized-timestep-placement/fit_timesteps.py), [sampler](../../generate.py) and [weight loader](../../solstice_hub.py). The paired Regular-to-Turbo replay is the comparison on this page.
