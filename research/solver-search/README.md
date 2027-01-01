# Solver search for rectified flow

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can a short Regular draw get closer to 30-step Heun by changing **when to ask the model** or **how to combine its answers**? Does it look better?

**Fitting the times made the larger difference.** On 64 fresh prompts, switching from uniform to fitted times cut Euler's mean error more than adding Bespoke Non-Stationary Solver (BNS) coefficients to those times. The coefficients still reduced error by **6.8% at 19 calls and 2.7% at 15**. But one blind AI reviewer tied BNS and Euler on the same fitted times on **49 and 54 of 64 prompts** overall, and ranked Euler higher more often than BNS on the rest. Closer to Heun didn't establish better pictures.

**Inference · Regular only.** No change to defaults, comparison with Turbo or claim about human preference. The experimental profiles are in [generate.py](../../docs/usage.md#bns-and-fitted-schedules) and the [ComfyUI sampler](https://github.com/thalismind/comfyui-pixel-art-nodes/blob/main/docs/nodes.md#bns-and-fitted-timesteps). [Fresh results](#fresh-comparison) · [Locked visual review](#locked-visual-review) · [Development results](#development-comparison) · [Paper and adaptation](#what-we-took-from-the-bns-paper) · [Reproduction](#reproduce-the-comparison)

## Results by prompt set

We compared each draw with **the same model starting from the same noise** and taking 30 Heun steps. The score is mean squared error (MSE) over the raw red, green, blue and alpha channels, before clipping, rounding or masking. Lower means closer to that particular endpoint. Heun isn't ground truth, and the score doesn't measure whether the picture answers the prompt.

- [Calibration](data/calibration.txt): 32 prompts × seeds 1–4. This is where we searched and fitted.
- [Development validation](data/validation.txt): 32 different prompts × seeds 21–24. We kept the last fit, checked it against its saved diagnostics and compared all methods without tuning on validation.
- [Fresh comparison](data/fresh/prompts.txt): 64 new prompts × [four new seeds](data/fresh/seeds.txt). After development we locked the saved fits, budgets, contrasts and scoring **before** writing these prompts, then fixed the inputs before inference. No refitting or selection on these results.

Each set follows the same eight [subject groups](data/groups.txt), four prompts apiece in development and eight apiece in the fresh test. We ran packs of eight, reusing each seed's noise across prompts and methods. That's **four distinct noise draws per set**, not 128 or 256. We chose fresh subjects to avoid development and known pilot subjects. This is a separate prospective replay, **not the original holdout**. We couldn't verify continuous custody of the original inputs and make no claim of independence from unseen sets or training data.

| Short solver and times | Calibration 19 | Validation 19 | Calibration 15 | Validation 15 | Fresh 19 | Fresh 15 |
|---|---:|---:|---:|---:|---:|---:|
| Euler, uniform | .086351 | .094580 | .100611 | .109223 | .092875 | .108505 |
| Heun, short | .098018 | .102579 | .115818 | .117360 | .099896 | .119397 |
| FireFlow | .080324 | .084960 | .090921 | .099533 | .086478 | .099478 |
| UniP | .086297 | .094250 | .102602 | .109774 | .092709 | .110535 |
| UniPC | .084966 | .092443 | .102983 | .110183 | .091380 | .110739 |
| Euler, shifted (1.05 / 1.25) | .083967 | .092225 | .089350 | .098407 | .090379 | .096542 |
| Euler, fitted | .074345 | .083936 | .079307 | .087962 | .083162 | .087484 |
| BNS, uniform | .081993 | .089714 | .095201 | .104442 | .088441 | .103656 |
| **BNS, fitted** | .069991 | **.078340** | .076047 | **.085203** | **.077532** | **.085112** |
| DSS, times only | .085948 | .094919 | .100537 | .109131 | .092792 | .108493 |
| Euler on DSS times-only grid | .085948 | .094919 | .100537 | .109131 | .092792 | .108493 |
| DSS, coefficients only | .085780 | .094259 | .100063 | .108334 | .092207 | .107688 |
| Euler on DSS coefficients-only grid | .086351 | .094580 | .100611 | .109223 | .092875 | .108505 |
| DSS, joint | .085712 | .094219 | .099060 | .108488 | .092307 | .107749 |
| Euler on DSS joint grid | .086110 | .094843 | .099989 | .109169 | .092776 | .108548 |

## Fresh comparison

**What changes if we keep the times fixed?** Each row subtracts B's raw RGBA MSE from A's at the same prompt and seed. Negative means closer to Heun 30. Counts are **lower / equal / higher** after averaging each prompt's four differences. Short Heun is a matched competitor, not the target.

| A − B | Calls | Mean Δ [95% interval] | Prompts |
|---|---:|---:|---:|
| **Fitted BNS − fitted Euler** | 19 | −.005630 [−.006423, −.004884] | 63/0/1 |
| **Fitted BNS − fitted Euler** | 15 | −.002372 [−.003189, −.001478] | 55/0/9 |
| Fitted Euler − uniform Euler | 19 | −.009713 [−.012469, −.007067] | 48/0/16 |
| Fitted Euler − uniform Euler | 15 | −.021021 [−.024692, −.017502] | 55/0/9 |
| Uniform BNS − uniform Euler | 19 | −.004434 [−.005006, −.003861] | 61/0/3 |
| Uniform BNS − uniform Euler | 15 | −.004849 [−.005714, −.003985] | 58/0/6 |
| Fitted BNS − short Heun | 19 | −.022363 [−.027298, −.017704] | 55/0/9 |
| Fitted BNS − short Heun | 15 | −.034284 [−.039546, −.029301] | 60/0/4 |

- **Grid first, then weights.** At 15 calls, Euler went from .108505 to .087484 by moving the evaluation times alone. BNS reached .085112 on those same times. The 2.7% reduction is relative to **.087484**, not .108505. Fitted BNS had the lowest mean of all 15 labels at both budgets. Neither comparison with short Heun isolates the coefficients.
- **Exceptions.** On fitted times the BNS advantage held on average for each seed, but only 221/256 and 190/256 individual pairs improved. Every group improved at 19; equipment reversed at 15 (+.000378). The largest prompt regression there was the watering can (26, +.016191).
- **Uncertainty.** The [66 directed contrasts per budget](data/fresh/paired.csv) use the same 10,000 paired bootstrap samples (`random.Random(101)`): resample eight prompts with replacement within each group, keeping four seeds together. Brackets are the 2.5th and 97.5th percentiles. Descriptive 95% Wilson intervals for the same-grid prompt lower shares are 91.7–99.7% and 75.4–92.4%. These summaries condition on the selected group mix and fixed seeds. They don't account for fitting uncertainty, new seeds or multiple comparisons.

## Locked visual review

One AI reviewer saw all **128 anonymous sheets**: one per prompt per budget. Methods, budgets and scores were hidden. Each sheet shuffled the rows separately and kept the four seeds aligned. Exact four-draw duplicates shared a row (15 labels, 13 rows). The reviewer ranked rows in tiers with explicit ties and unjudged axes. Rankings and notes were locked and checksummed before revealing the mapping. In this review Y was 19 calls and X was 15; letters meant nothing across sheets.

**Wins / ties / losses / unjudged** for A against B, one decision per prompt per axis. A higher tier wins; the same tier ties. An unjudged axis stays unjudged even for duplicate rows. Overall was a separate judgment, not a sum. We didn't count seeds as votes, compare against the best tier or pool budgets.

| Calls | A vs B | Prompt binding | Silhouette | Alpha edges | Palette | Diversity | Overall |
|---:|---|---|---|---|---|---|---|
| 19 | Fitted BNS vs fitted Euler | 5/49/8/2 | 4/51/9/0 | 2/56/2/4 | 0/62/2/0 | 2/62/0/0 | **6/49/9/0** |
| 15 | Fitted BNS vs fitted Euler | 3/53/6/2 | 2/56/6/0 | 0/57/2/5 | 0/63/1/0 | 1/62/1/0 | **2/54/8/0** |
| 19 | Fitted Euler vs uniform Euler | 26/28/8/2 | 28/30/6/0 | 13/42/5/4 | 5/57/2/0 | 1/60/3/0 | 31/23/10/0 |
| 15 | Fitted Euler vs uniform Euler | 44/12/6/2 | 48/9/7/0 | 19/38/2/5 | 7/56/1/0 | 6/52/6/0 | 47/9/8/0 |
| 19 | Uniform BNS vs uniform Euler | 1/58/3/2 | 1/60/3/0 | 1/58/1/4 | 1/61/2/0 | 1/63/0/0 | 2/57/5/0 |
| 15 | Uniform BNS vs uniform Euler | 4/57/1/2 | 5/57/2/0 | 4/54/1/5 | 0/63/1/0 | 1/63/0/0 | 7/54/3/0 |
| 19 | Fitted BNS vs short Heun | 30/25/7/2 | 31/25/8/0 | 17/40/3/4 | 4/59/1/0 | 2/55/7/0 | 36/19/9/0 |
| 15 | Fitted BNS vs short Heun | 40/18/4/2 | 42/16/6/0 | 29/30/0/5 | 8/56/0/0 | 6/52/6/0 | 44/15/5/0 |

**Supplemental comparison.** Fitted BNS vs uniform Euler was **not** among the 66 predeclared directions. These are direct comparisons of the same locked tiers, not sums of other wins.

| Calls | A vs B | Prompt binding | Silhouette | Alpha edges | Palette | Diversity | Overall |
|---:|---|---|---|---|---|---|---|
| 19 | Fitted BNS vs uniform Euler | 25/27/10/2 | 26/29/9/0 | 12/44/4/4 | 4/57/3/0 | 2/60/2/0 | **30/23/11/0** |
| 15 | Fitted BNS vs uniform Euler | 41/13/8/2 | 43/12/9/0 | 18/39/2/5 | 6/57/1/0 | 5/54/5/0 | **43/11/10/0** |

**Why the baseline matters.** Fitted BNS won more often than it lost against uniform Euler. But moving Euler alone to the fitted grid also produced more wins than losses. On those fitted times BNS lost more often than it won on binding, silhouette and overall at both budgets. The review didn't show the required visual gains without regressions.

![Three 15-call examples comparing Euler and BNS on fitted times with uniform Euler, each with four aligned draws.](fresh.png)

*Selected after decoding, not a second ballot. At 15 calls, fitted BNS ranked above fitted Euler on the handstand, below it on the watering can and tent. Look at the spout in column four. For the can the overall order was fitted Euler, fitted BNS, then uniform Euler. Rows show the four [seeds](data/fresh/seeds.txt) in file order at 4× nearest neighbour.*

**Limits.** The reviewer mostly saw 2× nearest-neighbour views, so small changes could be hard to see. Ties don't mean pixel identity or equivalence. Edges meant visible holes or strays on a checkerboard, not an alpha-channel measurement. Four draws say little about diversity. Binding was unjudged on prompts 27 and 38, edges on 03, 10, 51 and 63, plus 04 at 15 calls. These are descriptive counts from one AI reviewer, not a human preference study.

## Development comparison

![Four paired examples: bowling ball, desk fan, scissors and kangaroo. Each is shown at 19 then 15 calls across seven short solvers.](validation.png)

*Selected validation examples, not votes. Each pair of rows uses the same [prompt](data/validation.txt) (p, line number) and seed (s). Original 32×32 sprites enlarged 4× by nearest neighbour on a checkerboard. Look at the white highlight on the ball, the mark to the right of the 15-call UniPC fan, and the broken tail outline in both fitted columns at 19 calls. The red scissor loops are clear across methods. The ball doesn't show three clear holes, and the yellow blades are easier to see than to count.*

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

### Earlier development review

One AI reviewer saw the prompts, but not the scores or which method or budget was which. Columns were shuffled independently for the two panels, then kept fixed within each. The reviewer looked at one seed for all 32 prompts, then all four for eight selected prompts (1, 7, 9, 11, 18, 24, 25, 31): **56 of 128 matched rows per panel**. The [two sets of AI notes](data/blind-notes.md) were recorded before decoding. The [inventory](data/inventory.csv) maps the letters to methods: X is 19 calls, Y is 15. The figure above was assembled later with names visible.

- **Binding and silhouette:** often the same pose, outline and even the same extra prop. The raised gavel and red scissor loops read well. The genie's folded arms were hard to see; tennis sometimes showed a second racket-like shape. Neither budget reliably fixed counting problems.
- **Colour and edges:** some columns looked softer inside the outlines. After decoding, these included both BNS columns at 19. At 15, the initial grouping was less reliable: fitted Euler retained a distinct bowling-ball highlight. The [saved pixel inventory](data/inventory.csv) found binary alpha throughout. That rules out partial transparency in the PNGs, not stray opaque pixels or an incorrect outline.
- **Diversity:** changing seeds moved the kangaroo and changed the waterfall layout more than the bowling ball. Similarity across methods at one seed isn't a diversity test.

These are impressions, not a ranking, a tie rate or evidence of equivalence. Fixed column positions, repeated controls, a single background and selective follow-up limit the review. We did not reshuffle columns per prompt or collect paired visual win counts.

## Background

A solver asks for the direction to move (the velocity) at a sequence of noise levels. Euler follows each answer until the next stop. Heun asks again at its predicted destination and averages the two directions. FireFlow asks halfway instead. Comparing the same number of steps would give them different amounts of work.

[UniPC](https://arxiv.org/abs/2302.04867) reuses past predictions to correct a step. [Bespoke Non-Stationary Solvers (BNS)](https://proceedings.mlr.press/v235/shaul24a.html) and [Differentiable Solver Search (DSS)](https://arxiv.org/abs/2505.21114) instead let examples teach a short solver how to use earlier answers. A better choice of times alone might explain an apparent gain. That's why we also run Euler at the **same times**.

### What we took from the BNS paper

[Shaul et al. (ICML 2024)](https://proceedings.mlr.press/v235/shaul24a.html) fit the **solver**, not the generator. Equation 11 and Algorithm 1 give each step its own weighted sum of the initial noise and all velocities so far. Algorithm 2 pairs starting noise with a high-accuracy endpoint. The parameterization includes times as well as weights (Eq. 12).

Their text-to-image experiment illustrates two traps. At guidance 2 and 16 evaluations, standard Euler scored 14.86 dB PSNR, their **preconditioned starting solver** already scored 20.55, and BNS reached 29.13 (Tables 2 and 5). Yet BNS had **higher** FID than standard Euler (14.48 vs 13.68, lower is better). These are the paper's numbers, not sprite results. A stronger starting point matters, and closer endpoints needn't mean better images.

| | Paper, text-to-image (§5, Appendices D.1 and D.3) | Our adaptation |
|---|---|---|
| Target | Latent flow, 512 px output, adaptive RK45 | Self-conditioned Regular, 32×32 RGBA, fixed Heun 30 |
| Start and cost | Preconditioned Euler, guidance 2 or 6.5, 12/16/20 function evaluations | Euler on fixed uniform or separately fitted times, descending 1→0, no such preconditioning, guidance 4. We count CFG branches separately, not paper-equivalent evaluations. |
| Fit | PSNR-style log error (Eq. 13), 20,000 updates, best validation iterate | Plain endpoint MSE, 320 updates, last iterate, final Euler step fixed |
| Judgment | PSNR, PickScore, CLIP score, FID | Raw paired error and separate blind AI review |

Our fitted Euler is a control on exactly the BNS times, not a reproduction of the paper's preconditioner.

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

Both branches share the previous self-conditioning estimate. Update it once per velocity to `clamp(x − t·v, −1, 1)` after guidance, **not** after a solver correction. Keep the [model's](ebcec17/model.py.src) velocity denominator `max(t, 0.05)`. Reset history for each draw.

## How it works

1. **Uniform controls.** Alongside Euler, Heun and FireFlow, compare the order-two `bh2` data predictor (UniP) with the same predictor plus correction (UniPC). Start with Euler at 1, use finite `log((1−t)/t)` spacings inside, and return the last predictor's cached, *unclamped* `x − t·v` at zero. Neither correction nor finishing adds a call.
2. **Times only.** [Fit Euler's grid](fit_timesteps.py) on calibration. Try `s·t/(1−t+s·t)` for `s` in 0.8, 0.95, 1.05, 1.25. Reject 1.25 at 11 intervals and 0.8 at 9: they change the CFG count. Keep the best feasible shift as a separate control. Start from the better of it and uniform (uniform wins ties); sweep the interior times twice, trying moves halfway, then a quarter of the way towards either neighbour. Accept only strict improvements at equal cost.
3. **BNS.** [Fit coefficients](fit_solver.py) separately on uniform and frozen fitted times. Each nonterminal row sets the **absolute** next state to `aᵢ·initial_noise + Σⱼ≤ᵢ bᵢⱼ·vⱼ`. Start from Euler. Compare each fit with Euler on its own grid. Check the fitted grid's digest; uniform has no grid file.
4. **DSS.** Start three independent fits from uniform Euler: times only, coefficients only, joint. The **increment** is `Δt·(vᵢ + Σⱼ<ᵢ cᵢⱼ·(vⱼ−vᵢ))`. Normalize the learned gaps separately on either side of the CFG cutoff, without evaluating the split. Reject any change in call count or loss of strict float32 descent. Compare joint to both ablations, BNS and Euler on the joint grid.

Both learned families leave the final Euler update fixed. We optimized endpoint MSE to Heun 30 with identical starting noise. All ten fits used deterministic activation checkpointing, Adam with cosine decay from 0.0001, 20 epochs of 16 updates each and the **last** iterate.

That gives 15 replay labels per budget: five uniform controls, two other Euler grids, two BNS fits, three DSS fits and three Euler draws on the exact DSS grids. These aren't 15 independent methods. DSS times must equal its row-free Euler control; row-free Euler for DSS coefficients must equal uniform Euler.

**Cost of finding the tables.** The 19- and 15-call searches scored 42 and 34 feasible grids respectively. Counting calibration search, fits, diagnostics, both development replays and the Heun targets gives 85,264 and 69,904 forward passes of eight sprites. Each budget also took 1,600 backward updates, with 29,120 and 22,720 checkpoint recomputation entries respectively (not necessarily complete forwards). These are separate from the cost of using an already fitted solver. These counts say nothing about wall-clock speed.

## Reproduce the comparison

From the repository root, **no model or network required** (Python 3.11+ and NumPy for the fresh results):

```sh
p=research/solver-search
python "$p/fresh.py"    # fresh endpoints and decoded visual decisions
python "$p/compare.py"  # development endpoints
```

[fresh.py](fresh.py) checks the following against the [saved fresh data](fresh.sha256):

- From [raw per-sprite errors](data/fresh/mse.csv), rebuild all [30 means](data/fresh/means.csv) and [132 paired summaries](data/fresh/paired.csv), including the bootstrap, prompt and pair counts, seed and group means. `fitted` means Euler on the fitted knots; `bns_fitted` uses those knots with BNS weights. `euler` denotes uniform Euler.
- From [decoded per-prompt outcomes](data/fresh/by_prompt.csv), recount [792 visual rows](data/fresh/visual.csv) and [12 supplemental rows](data/fresh/supplemental.csv). `W/T/L/U` is from A's perspective; only the supplemental pair has `predeclared_pair=0`. The audit starts **after** decoding. It reproduces the counts, not the anonymous mapping or the reviewer's judgments. No ballot is inferred from endpoint scores.

The fresh run used the controls, contrast order and traced solve from [the development release](https://github.com/thalismind/solstice-62m/tree/b4fa0d74f108116148a028e1dffd5b95b6342323/research/solver-search) with a new input loop. All 32 eight-sprite Heun target pack hashes matched across budgets. The run took 22,912 pack forwards including the target, excluding text encoding, with no backward updates. The replay below includes the fresh loop in the public implementation.

[compare.py](compare.py) computes the development tables from [per-sprite errors](data/mse.csv), not from rounded means or PNGs. It checks every field of the [paired comparison](data/paired.csv): 66 directed comparisons per split and budget, including pair and prompt counts, seed means in split order, and group means. This is a specified subset, not all possible pairs. The original float32 pack reductions differ from the means of individual errors by less than 0.000000016. The raw model tensors aren't included.

### Reproduce the same-grid comparison with the released generator

The [released CLI](../../docs/usage.md#bns-and-fitted-schedules) uses the same BNS times and coefficients in [regular_sampling.json](ebcec17/regular_sampling.json.src) as the saved [19-call](data/19) and [15-call](data/15) fits. For visual comparison, this example reproduces the prompt order, pack size and seed of the bowling-ball and kangaroo rows at 19 calls. Use 9 steps for 15 calls, and seeds 22, 23 and 24 separately for the other draws. Rounding can depend on the device and software.

From the repository root, use `--released` to keep the pinned generator's original CLI instead of applying the replay patch. Drawing requires the model and encoder described below.

```sh
p=research/solver-search
scratch=$(mktemp -d)
python "$p/prepare.py" --released "$scratch/released"
for sampler in euler bns; do
  python "$scratch/released/generate.py" pytorch/d62-1224/teacher.safetensors --text-encoder prism-60m \
    --sampler "$sampler" --scheduler fitted --steps 11 --guidance 4 --seed 21 \
    --prompts-file "$scratch/released/data/validation.txt" --batch 1 --pack 8 --output "runs/$sampler-11-21"
done
```

### Replay all 15 labels from the saved fits

Use Git, Python 3.11+ and the [development dependencies](../../requirements-dev.txt). From the repository root, prepare a fresh copy. The checks and preparation run offline without weights, a GPU or Git history, including in a shallow checkout:

```sh
p=research/solver-search
sha256sum -c "$p/sources.sha256" "$p/development.sha256" "$p/fresh.sha256"
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q -s --confcutdir="$p" "$p/test_solver_search.py"
scratch=$(mktemp -d)
python "$p/prepare.py" "$scratch/solver"
python "$scratch/solver/replay.py" --help
```

[prepare.py](prepare.py) verifies three lists:

- [Fresh artifacts](fresh.sha256): prompts, seeds, per-sprite errors, decoded judgments and summary tables.
- [Development artifacts](development.sha256): the prompts, group and seed files, original grids and fits for [19](data/19) and [15](data/15) calls, and saved error tables. The JSON records retain the checkpoint and prompt digests, fit settings and diagnostics. The fitted BNS records also identify the exact grid bytes.
- [Replay sources](sources.sha256): the public research code here and a [snapshot](ebcec17) from GitHub base [ebcec17](https://github.com/thalismind/solstice-62m/tree/ebcec17c99a2f646c899fdc45df5f13c4f17c0da). Each snapshot file keeps its original path and bytes with a `.src` suffix so Python and pytest won't import it. Preparation verifies the bytes, strips that suffix in the new directory and never reads the checkout's current generator, model, configs, profiles, checkpoint helper or test helper.

By default the [patch](solver.patch) applies only to the verified copy of [generate.py](ebcec17/generate.py.src), adding explicit grids, rows and the extra controls in place of the shipped profile interface. These hashes describe the public implementation, **not** the original fitting environment. Unrelated optional guidance and depth controls are omitted. Run the research scripts only in the prepared copy.

For model replay, use a CUDA device with bf16 support and CUDA-enabled PyTorch. The fitted DSS schedules specify CUDA noise. As in the released generator, [the checkpoint helper](ebcec17/solstice_hub.py.src) resolves `pytorch/d62-1224/teacher.safetensors` locally or from the pinned public revision. Prism 60M loads its own model code at the revision above. First use downloads missing files; with both cached, set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` for offline use.

Choose the fresh or development replay. Each needs a new output directory. Neither uses measured errors or visual decisions to sample.

```sh
# Fresh inputs only; this does not run or reproduce the AI review.
CUBLAS_WORKSPACE_CONFIG=:4096:8 python "$scratch/solver/replay.py" --fresh --output "$scratch/new"
python "$p/fresh.py" "$scratch/new"
# Optional figure from these PNGs (Pillow and DejaVu Sans)
python "$p/examples.py" "$scratch/new/fresh" "$scratch/examples.png"

# Development only
CUBLAS_WORKSPACE_CONFIG=:4096:8 python "$scratch/solver/replay.py" --output "$scratch/results"
python "$p/compare.py" "$scratch/results"
```

[replay.py](replay.py) checks the ordered CFG calls and exact Euler identities, then writes `mse.csv` and images to `fresh/BUDGET/LABEL/SEED/PROMPT.png` or `validation/BUDGET/LABEL/SEED/PROMPT.png` (one-based prompt number). Development also writes `paired.csv`. With a directory argument, `fresh.py` computes the new endpoint summaries only. Compare with its no-argument output for the saved measurements. [examples.py](examples.py) lays out existing PNGs, not raw endpoints.

The [CPU tests](test_solver_search.py) check the saved data, released profiles and [both replays on a toy model](checks/replay.py). They do not verify CUDA parity. Even with deterministic algorithms, software and hardware differences can change endpoints and rounded pixels.

## Sources

- **Used by Regular:** Liu, Gong and Liu, [Rectified Flow](https://arxiv.org/abs/2209.03003); Ho and Salimans, [classifier-free guidance](https://arxiv.org/abs/2207.12598); Kynkäänniemi and others, [limited guidance](https://arxiv.org/abs/2404.07724) (off at high noise here); Chen, Zhang and Hinton, [self-conditioning](https://arxiv.org/abs/2208.04202).
- **Adapted:** Deng and others, [FireFlow](https://arxiv.org/abs/2412.07517), Appendix A; [authors' sampler](https://github.com/HolmesShuan/FireFlow/blob/main/src/flux/sampling.py#L185-L248) ([Apache-2.0](https://github.com/HolmesShuan/FireFlow/blob/main/LICENSE)). Reuse the midpoint in the existing Solstice generator, in the drawing direction only.
- **Adapted:** Zhao and others, [UniPC](https://arxiv.org/abs/2302.04867), Algorithms 7–8 and Appendix F; [authors' implementation](https://github.com/wl-zhao/UniPC/blob/cf9de85bf2ed68137e6fba5f165f451677b174c4/uni_pc.py#L471-L675) ([MIT](https://github.com/wl-zhao/UniPC/blob/cf9de85bf2ed68137e6fba5f165f451677b174c4/LICENSE)). Data prediction, `bh2` weights and predictor cache; our endpoint handling for rectified flow.
- **Adapted from equations:** Shaul and others, [Bespoke Non-Stationary Solvers for Fast Sampling of Diffusion and Flow Models](https://proceedings.mlr.press/v235/shaul24a.html), equation 11 and Algorithms 1–2. Fixed times, reversed time direction and plain endpoint MSE here. NeuralSolver is not BNS code.
- **Adapted:** Wang and others, [Differentiable Solver Search for Fast Diffusion Sampling](https://arxiv.org/abs/2505.21114), §5, Algorithms 1–2. Compared with the [NeuralSolver sampler](https://github.com/MCG-NJU/NeuralSolver/blob/ce22af301f40973723759e0a2002828490c15250/src/diffusion/flow_matching/neuralsolver.py), [trainer](https://github.com/MCG-NJU/NeuralSolver/blob/ce22af301f40973723759e0a2002828490c15250/src/diffusion/solver_training.py) and [SiT settings](https://github.com/MCG-NJU/NeuralSolver/blob/ce22af301f40973723759e0a2002828490c15250/configs/trajscutrw_fm_sit_lion_t100.yml) ([MIT](https://github.com/MCG-NJU/NeuralSolver/blob/ce22af301f40973723759e0a2002828490c15250/LICENSE)). We normalize gaps in both fit and replay, enforce the CFG split and use the same endpoint loss and optimizer as BNS, not trajectory supervision or published tables.
- **Related:** Esser and others, [Scaling Rectified Flow Transformers](https://arxiv.org/abs/2403.03206), equation 23. Same shift curve; here calibration error chooses the factor, not resolution. **Ours:** coordinate search, matched controls, Solstice adaptations and paired evaluation code. No external sampler source is bundled.
