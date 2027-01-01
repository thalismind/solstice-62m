# Solver search for rectified flow

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can a short Regular draw get closer to 30-step Heun by changing **when to ask the model** or **how to combine its answers**? Does it look better?

**Both changes helped match Heun. Neither showed a clear visual advantage.** On development validation, fitting the times alone cut the error more than adding learned coefficients to those times. Combining the two (BNS on fitted times) gave the lowest mean error at both 19 and 15 model calls. One AI reviewer, blind to the methods, budgets and scores, saw no consistent visual winner.

**Inference · development only.** These are development measurements, not an independent evaluation or a human preference test. They do not change the default. The released [generator](../../generate.py) already supports [BNS and fitted schedules](../../docs/usage.md#bns-and-fitted-schedules) as experimental options for Regular. This isn't a comparison with Turbo.

![Four paired examples: bowling ball, desk fan, scissors and kangaroo. Each is shown at 19 then 15 calls across seven short solvers.](validation.png)

*Selected validation examples, not votes. Each pair of rows uses the same [prompt](data/validation.txt) (p, line number) and seed (s). Original 32×32 sprites enlarged 4× by nearest neighbour on a checkerboard. Look at the white highlight on the ball, the mark to the right of the 15-call UniPC fan, and the broken tail outline in both fitted columns at 19 calls. The red scissor loops are clear across methods. The ball doesn't show three clear holes, and the yellow blades are easier to see than to count.*

## Results

We compared each draw with **the same model starting from the same noise** and taking 30 Heun steps. The score is mean squared error (MSE) over the raw red, green, blue and alpha channels, before clipping, rounding or masking. Lower means closer to that particular endpoint. Heun isn't ground truth, and the score doesn't measure whether the picture answers the prompt.

- [Calibration](data/calibration.txt): 32 prompts × seeds 1–4. This is where we searched and fitted.
- [Development validation](data/validation.txt): 32 different prompts × seeds 21–24. We kept the last fit, checked it against its saved diagnostics and compared all methods without tuning on validation.
- Each split has four subjects per [group](data/groups.txt), in order. The 128 pairs per method and budget share **four** noise draws, not 128 independent seeds. We ran eight prompts at a time, all with the same seed.

| Short solver and times | Calibration 19 | Validation 19 | Calibration 15 | Validation 15 |
|---|---:|---:|---:|---:|
| Euler, uniform | .086351 | .094580 | .100611 | .109223 |
| Heun, short | .098018 | .102579 | .115818 | .117360 |
| FireFlow | .080324 | .084960 | .090921 | .099533 |
| UniP | .086297 | .094250 | .102602 | .109774 |
| UniPC | .084966 | .092443 | .102983 | .110183 |
| Euler, shifted (1.05 / 1.25) | .083967 | .092225 | .089350 | .098407 |
| Euler, fitted | .074345 | .083936 | .079307 | .087962 |
| BNS, uniform | .081993 | .089714 | .095201 | .104442 |
| **BNS, fitted** | .069991 | **.078340** | .076047 | **.085203** |
| DSS, times only | .085948 | .094919 | .100537 | .109131 |
| Euler on DSS times-only grid | .085948 | .094919 | .100537 | .109131 |
| DSS, coefficients only | .085780 | .094259 | .100063 | .108334 |
| Euler on DSS coefficients-only grid | .086351 | .094580 | .100611 | .109223 |
| DSS, joint | .085712 | .094219 | .099060 | .108488 |
| Euler on DSS joint grid | .086110 | .094843 | .099989 | .109169 |

### What made the difference?

Subtract the second method's error from the first on each matched pair. Negative means closer. For the counts, first average the four differences for each prompt. Counts are **lower / equal / higher** error out of 32, not visual judgments.

| Validation comparison | Δ at 19 | Prompts | Δ at 15 | Prompts |
|---|---:|---:|---:|---:|
| Fitted Euler − uniform Euler | −.010644 | 25/0/7 | −.021261 | 29/0/3 |
| BNS − Euler, uniform times | −.004866 | 31/0/1 | −.004781 | 30/0/2 |
| **BNS − Euler, same fitted times** | **−.005596** | **30/0/2** | **−.002759** | **28/0/4** |
| Fitted BNS − short Heun | −.024239 | 27/0/5 | −.032157 | 30/0/2 |
| Fitted BNS − UniPC | −.014103 | 28/0/4 | −.024980 | 29/0/3 |
| Fitted BNS − DSS times only | −.016579 | 29/0/3 | −.023929 | 30/0/2 |
| FireFlow − fitted Euler | +.001025 | 13/0/19 | +.011571 | 7/0/25 |
| UniPC − UniP | −.001807 | 20/0/12 | +.000410 | 14/0/18 |
| Joint DSS − Euler on its grid | −.000624 | 25/0/7 | −.000681 | 23/0/9 |
| Joint DSS − coefficients only | −.000040 | 15/0/17 | +.000154 | 15/0/17 |

- **Times versus coefficients.** At 15 calls the fitted grid alone brought Euler from .109223 to .087962. BNS took it to .085203 without moving a single evaluation. The extra reduction held on average for each seed and each group at both budgets, but not for every prompt. The 95% Wilson intervals for the share of prompts with lower error on that same-grid comparison are 79.9–98.3% at 19 and 71.9–95.0% at 15. These describe the counts treating prompts as independent with seeds fixed. The prompts were selected in groups; the intervals don't cover new seeds, search uncertainty or multiple comparisons.
- **Other solvers.** FireFlow came close to fitted Euler at 19, but the direction varied by seed. UniPC's correction helped on average at 19 and hurt at 15. Learning both times and coefficients in DSS beat Euler on its own grid but didn't consistently beat learning coefficients alone.
- **Checks, not extra wins.** DSS times only and Euler on those times agreed exactly. The coefficients-only Euler control is uniform Euler. We kept all 15 labels, including both duplicates.

### What the blind review saw

One AI reviewer saw the prompts, but not the scores or which method or budget was which. Columns were shuffled independently for the two panels, then kept fixed within each. The reviewer looked at one seed for all 32 prompts, then all four for eight selected prompts (1, 7, 9, 11, 18, 24, 25, 31): **56 of 128 matched rows per panel**. The [two sets of AI notes](data/blind-notes.md) were recorded before decoding. The [inventory](data/inventory.csv) maps the letters to methods: X is 19 calls, Y is 15. The figure above was assembled later with names visible.

- **Binding and silhouette:** often the same pose, outline and even the same extra prop. The raised gavel and red scissor loops read well. The genie's folded arms were hard to see; tennis sometimes showed a second racket-like shape. Neither budget reliably fixed counting problems.
- **Colour and edges:** some columns looked softer inside the outlines. After decoding, these included both BNS columns at 19. At 15, the initial grouping was less reliable: fitted Euler retained a distinct bowling-ball highlight. The [saved pixel inventory](data/inventory.csv) found binary alpha throughout. That rules out partial transparency in the PNGs, not stray opaque pixels or an incorrect outline.
- **Diversity:** changing seeds moved the kangaroo and changed the waterfall layout more than the bowling ball. Similarity across methods at one seed isn't a diversity test.

These are impressions, not a ranking, a tie rate or evidence of equivalence. Fixed column positions, repeated controls, a single background and selective follow-up limit the review. We did not reshuffle columns per prompt or collect paired visual win counts.

## Background

A solver asks for the direction to move (the velocity) at a sequence of noise levels. Euler follows each answer until the next stop. Heun asks again at its predicted destination and averages the two directions. FireFlow asks halfway instead. Comparing the same number of steps would give them different amounts of work.

[UniPC](https://arxiv.org/abs/2302.04867) reuses past predictions to correct a step. [Bespoke Non-Stationary Solvers (BNS)](https://proceedings.mlr.press/v235/shaul24a.html) and [Differentiable Solver Search (DSS)](https://arxiv.org/abs/2505.21114) instead let examples teach a short solver how to use earlier answers. A better choice of times alone might explain an apparent gain. That's why we also run Euler at the **same times**.

## Settings and matched counts

Every short draw and its Heun 30 target used the same frozen public 1.0 Regular `pytorch/d62-1224/teacher.safetensors`, with self-conditioning and full depth (three core passes per forward). We used eager PyTorch 2.15.0+cu132 with bf16 autocast on one fixed CUDA device, Prism 60M at default precision (revision `6a290b0490f7b3dfd824d860019b177c57fa646a`), empty negative prompt, guidance 4. No adapters, image inputs, hooks, depth changes, compilation or graphs.

Each velocity costs one conditional forward, plus one unconditional forward for classifier-free guidance (CFG) when `t <= 0.75 + 1e-5`. Count repeated visits. Uniform times are float32 `torch.linspace(1, 0, n+1).tolist()`. Never evaluate at zero. Fit and compare **within each column**, first 19, then 15.

| Short solve | Where the model runs | Intervals for 19 forwards | Intervals for 15 forwards |
|---|---|---:|---:|
| Euler, UniP, UniPC, BNS, DSS | Every positive knot once | 11 | 9 |
| Heun | At 1 once and each interior knot twice; finish with Euler | 6 | 5 |
| FireFlow | At 1 once and every midpoint, including the last; reuse the previous midpoint to predict the next | 10 | 8 |
| **Forwards per sprite, each row** | **Conditional + unconditional** | **11 + 8** | **9 + 6** |

For example, the 10-interval FireFlow grid includes the guided midpoint 0.75. **Heun 30 costs 59 + 44 = 103**: 29 interior times twice, of which 22 need CFG, plus the initial call. It's a target, not a matched competitor. Neither Turbo nor a two-leg inversion is a control. Equal counts need not mean equal latency.

Both branches share the previous self-conditioning estimate. Update it once per velocity to `clamp(x − t·v, −1, 1)` after guidance, **not** after a solver correction. Keep the [model's](../../model.py) velocity denominator `max(t, 0.05)`. Reset history for each draw.

## How it works

1. **Uniform controls.** Alongside Euler, Heun and FireFlow, compare the order-two `bh2` data predictor (UniP) with the same predictor plus correction (UniPC). Start with Euler at 1, use finite `log((1−t)/t)` spacings inside, and return the last predictor's cached, *unclamped* `x − t·v` at zero. Neither correction nor finishing adds a call.
2. **Times only.** [Fit Euler's grid](fit_timesteps.py) on calibration. Try `s·t/(1−t+s·t)` for `s` in 0.8, 0.95, 1.05, 1.25. Reject 1.25 at 11 intervals and 0.8 at 9: they change the CFG count. Keep the best feasible shift as a separate control. Start from the better of it and uniform (uniform wins ties); sweep the interior times twice, trying moves halfway, then a quarter of the way towards either neighbour. Accept only strict improvements at equal cost.
3. **BNS.** [Fit coefficients](fit_solver.py) separately on uniform and frozen fitted times. Each nonterminal row sets the **absolute** next state to `aᵢ·initial_noise + Σⱼ≤ᵢ bᵢⱼ·vⱼ`. Start from Euler. Compare each fit with Euler on its own grid. Check the fitted grid's digest; uniform has no grid file.
4. **DSS.** Start three independent fits from uniform Euler: times only, coefficients only, joint. The **increment** is `Δt·(vᵢ + Σⱼ<ᵢ cᵢⱼ·(vⱼ−vᵢ))`. Normalize the learned gaps separately on either side of the CFG cutoff, without evaluating the split. Reject any change in call count or loss of strict float32 descent. Compare joint to both ablations, BNS and Euler on the joint grid.

Both learned families leave the final Euler update fixed. We optimized endpoint MSE to Heun 30 with identical starting noise. All ten fits used deterministic activation checkpointing, Adam with cosine decay from 0.0001, 20 epochs of 16 updates each and the **last** iterate.

That gives 15 replay labels per budget: five uniform controls, two other Euler grids, two BNS fits, three DSS fits and three Euler draws on the exact DSS grids. These aren't 15 independent methods. DSS times must equal its row-free Euler control; row-free Euler for DSS coefficients must equal uniform Euler.

**Cost of finding the tables.** The 19- and 15-call searches scored 42 and 34 feasible grids respectively. Counting calibration search, fits, diagnostics, both development replays and the Heun targets gives 85,264 and 69,904 forward passes of eight sprites. Each budget also took 1,600 backward updates, with 29,120 and 22,720 checkpoint recomputation entries respectively (not necessarily complete forwards). These are separate from the cost of using an already fitted solver. These counts say nothing about wall-clock speed.

## Reproduce the comparison

From the repository root, **no model or network required**:

```sh
p=research/solver-search
python "$p/compare.py"
```

[compare.py](compare.py) computes the tables from [per-sprite errors](data/mse.csv), not from rounded means or PNGs. It checks every field of the [paired comparison](data/paired.csv): 66 directed comparisons per split and budget, including pair and prompt counts, seed means in split order, and group means. This is a specified subset, not all possible pairs. The original float32 pack reductions differ from the means of individual errors by less than 0.000000016. The raw model tensors aren't included.

### Reproduce the same-grid comparison with the released generator

The [released CLI](../../docs/usage.md#bns-and-fitted-schedules) uses the same BNS times and coefficients in [regular_sampling.json](../../regular_sampling.json) as the saved [19-call](data/19) and [15-call](data/15) fits. For visual comparison, this example reproduces the prompt order, pack size and seed of the bowling-ball and kangaroo rows at 19 calls. Use 9 steps for 15 calls, and seeds 22, 23 and 24 separately for the other draws. Rounding can depend on the device and software.

```sh
for sampler in euler bns; do
  python generate.py pytorch/d62-1224/teacher.safetensors --text-encoder prism-60m \
    --sampler "$sampler" --scheduler fitted --steps 11 --guidance 4 --seed 21 \
    --prompts-file "$p/data/validation.txt" --batch 1 --pack 8 --output "runs/$sampler-11-21"
done
```

### Replay all 15 labels from the saved fits

Use Git, Python 3.11+ and the [development dependencies](../../requirements-dev.txt). From the repository root, prepare a fresh copy. The checks and preparation need neither weights nor a GPU:

```sh
p=research/solver-search
sha256sum -c "$p/sources.sha256" "$p/development.sha256"
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q -s "$p/test_solver_search.py"
scratch=$(mktemp -d)
python "$p/prepare.py" "$scratch/solver"
python "$scratch/solver/replay.py" --help
```

[prepare.py](prepare.py) verifies two lists:

- [Development artifacts](development.sha256): the prompts, group and seed files, original grids and fits for [19](data/19) and [15](data/15) calls, and saved error tables. The JSON records retain the checkpoint and prompt digests, fit settings and diagnostics. The fitted BNS records also identify the exact grid bytes.
- [Replay sources](sources.sha256): files from GitHub base `ebcec17` and the public research code here. The [patch](solver.patch) applies only to the copy of `generate.py`, adding explicit grids, rows and the extra controls in place of the shipped profile interface. These hashes describe the public implementation, **not** the original fitting environment. Unrelated optional guidance and depth controls are omitted. Run the research scripts only in the prepared copy.

For model replay, use a CUDA device with bf16 support and CUDA-enabled PyTorch. The fitted DSS schedules specify CUDA noise. As in the released generator, [the checkpoint helper](../../solstice_hub.py) resolves `pytorch/d62-1224/teacher.safetensors` locally or from the pinned public revision. Prism 60M loads its own model code at the revision above. First use downloads missing files; with both cached, set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` for offline use.

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 python "$scratch/solver/replay.py" --output "$scratch/results"
python "$p/compare.py" "$scratch/results"
```

[replay.py](replay.py) reads only the bundled calibration and validation inputs and fits, without searching or refitting. It checks the ordered CFG calls and exact Euler identities, then writes raw endpoint errors to `mse.csv`, 66 contrasts per budget and prompt set to `paired.csv`, and validation images to `validation/BUDGET/LABEL/SEED/PROMPT.png` (one-based prompt number). The output directory must be new. Compare the printed tables with `python "$p/compare.py"` for the saved measurements. Neither CSV is an input to sampling.

The [CPU tests](test_solver_search.py) check the saved data, released profiles and [replay on a toy model](checks/replay.py). They do not verify CUDA parity. Even with deterministic algorithms, software and hardware differences can change endpoints and rounded pixels. Continuous custody of the original inputs could not be verified. We report no independent test result, generalization claim or solver recommendation.

## Sources

- **Used by Regular:** Liu, Gong and Liu, [Rectified Flow](https://arxiv.org/abs/2209.03003); Ho and Salimans, [classifier-free guidance](https://arxiv.org/abs/2207.12598); Kynkäänniemi and others, [limited guidance](https://arxiv.org/abs/2404.07724) (off at high noise here); Chen, Zhang and Hinton, [self-conditioning](https://arxiv.org/abs/2208.04202).
- **Adapted:** Deng and others, [FireFlow](https://arxiv.org/abs/2412.07517), Appendix A; [authors' sampler](https://github.com/HolmesShuan/FireFlow/blob/main/src/flux/sampling.py#L185-L248) ([Apache-2.0](https://github.com/HolmesShuan/FireFlow/blob/main/LICENSE)). Reuse the midpoint in the existing Solstice generator, in the drawing direction only.
- **Adapted:** Zhao and others, [UniPC](https://arxiv.org/abs/2302.04867), Algorithms 7–8 and Appendix F; [authors' implementation](https://github.com/wl-zhao/UniPC/blob/cf9de85bf2ed68137e6fba5f165f451677b174c4/uni_pc.py#L471-L675) ([MIT](https://github.com/wl-zhao/UniPC/blob/cf9de85bf2ed68137e6fba5f165f451677b174c4/LICENSE)). Data prediction, `bh2` weights and predictor cache; our endpoint handling for rectified flow.
- **Adapted from equations:** Shaul and others, [Bespoke Non-Stationary Solvers for Fast Sampling of Diffusion and Flow Models](https://proceedings.mlr.press/v235/shaul24a.html), equation 11 and Algorithms 1–2. Fixed times, reversed time direction and plain endpoint MSE here. NeuralSolver is not BNS code.
- **Adapted:** Wang and others, [Differentiable Solver Search for Fast Diffusion Sampling](https://arxiv.org/abs/2505.21114), §5, Algorithms 1–2. Compared with the [NeuralSolver sampler](https://github.com/MCG-NJU/NeuralSolver/blob/ce22af301f40973723759e0a2002828490c15250/src/diffusion/flow_matching/neuralsolver.py), [trainer](https://github.com/MCG-NJU/NeuralSolver/blob/ce22af301f40973723759e0a2002828490c15250/src/diffusion/solver_training.py) and [SiT settings](https://github.com/MCG-NJU/NeuralSolver/blob/ce22af301f40973723759e0a2002828490c15250/configs/trajscutrw_fm_sit_lion_t100.yml) ([MIT](https://github.com/MCG-NJU/NeuralSolver/blob/ce22af301f40973723759e0a2002828490c15250/LICENSE)). We normalize gaps in both fit and replay, enforce the CFG split and use the same endpoint loss and optimizer as BNS, not trajectory supervision or published tables.
- **Related:** Esser and others, [Scaling Rectified Flow Transformers](https://arxiv.org/abs/2403.03206), equation 23. Same shift curve; here calibration error chooses the factor, not resolution. **Ours:** coordinate search, matched controls, Solstice adaptations and paired evaluation code. No external sampler source is bundled.
