# Bayesian timestep search

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Does a Gaussian process find a better eight-step Turbo schedule than moving one time at a time, given the same number of trials?

**Only for teacher agreement, and by a small margin.** On the fitting cases, Bayesian search reduced raw mean squared error (MSE) to Regular by 0.29% relative to coordinate search. When both searched for low pixel loss instead, coordinate search did better.

## Results

Turbo 8 Euler, guidance 4, Prism 60M. Each row averages the same 32 prompts × two seeds. Compare searches **within each target**: each had 33 proposals, numbered from one. Lower is better for both losses and the structure penalty; higher is better for text cosine. We judged the fits numerically, not by eye.

| Target | Search | Selected slot | Raw MSE | Pixel loss | Structure penalty | Text cosine |
|---|---|---:|---:|---:|---:|---:|
| — | Uniform | 1 | 0.114055 | −0.073539 | −1.894500 | 0.240128 |
| MSE | Coordinate | 33 | 0.107305 | +0.095155 | −1.852788 | 0.239842 |
| MSE | Bayesian | 28 | **0.106991** | +0.526546 | −1.767148 | 0.237550 |
| Pixel | Coordinate | 31 | 0.111033 | **−0.150616** | −1.900113 | 0.241256 |
| Pixel | Bayesian | 21 | 0.111015 | −0.086748 | −1.884929 | 0.241102 |

The Bayesian MSE fit nearly matched the full coordinate fit **before** its first acquisition: the best of the five controls and 14 Sobol starts scored 0.107323. The next 14 trials brought it to 0.106991. Compared with the coordinate MSE fit, that grid had a higher structure penalty and lower text cosine. For the pixel objective, none of the 14 starts beat uniform; the second acquisition did, but it still fell short of the coordinate fit.

**Shared measurements, separate budgets.** For example, proposal 23 of the Bayesian pixel search happened to score 0.105621 MSE. The MSE search never proposed that schedule, so it couldn't select it. Each search tried 33 distinct schedules. Beyond the earlier 61 schedules, we measured 42 new ones: 14 shared starts and 14 acquisitions per objective. That required 21,504 new student row evaluations and 2,688 SigLIP image encodings. Another 16,128 conditional Regular evaluations were diagnostics only, not new targets.

This was one exploratory development run, not a registered study. The same examples determined and scored the schedules. The two image seeds repeat across prompts, and there was only one optimizer seed. The comparison includes initialization and the candidate distribution, not just acquisition. It doesn't establish a general optimizer ranking, performance on new draws, visual quality or speed. No default changed.

## How it works

We kept the [pixel-verified solver search](../pixel-verified-solver-search/) setup: Solstice 62M 1.0, 32×32, Turbo 8 Euler, guidance 4, Prism 60M. All schedules use the same [32 prompts](../pixel-verified-solver-search/development.json), seeds 18276341 and 90427163, and eight student calls per sprite. We changed only the seven strictly descending float32 times between 1 and 0. We reused the raw Regular 30-step Heun targets, starting noise recipe, five controls and coordinate measurements. The coordinate search moves each knot towards both neighbours by half the gap, then a quarter in the second sweep. Only strict improvements stick.

Each optimizer ran separately for each loss. **MSE** averages the squared error to Regular over all raw channels, pixels and cases. **Pixel loss** is the standardized mean structure penalty minus standardized mean [SigLIP](https://arxiv.org/abs/2303.15343) prompt cosine (Zhai et al., [SO400M](https://huggingface.co/google/siglip-so400m-patch14-384)) on the decoded sprites. Structure penalizes fragmentation and sparse pixels and rewards dark continuous outlines. We froze each population mean and standard deviation across the same 320 control cases; see the [exact definitions](../pixel-verified-solver-search/#how-it-works). Neither score measures preference.

## Bayesian search

[Zhang et al., *Optimize Your Sampling*](https://arxiv.org/pdf/2608.18040v1), §3, pp. 5–6, motivated using a Gaussian process (GP) to optimize the target score directly. We kept the cumulative product of ratios and twice as many Sobol starts as free times. **We used single-point analytic expected improvement (EI), not the paper's qLogNEI** (log noisy expected improvement). We treat the measured means on fixed cases as deterministic: the best observed loss is a fixed threshold, not an uncertain baseline. We also change the sampling distribution and search a finite pool:

1. Start from uniform and shifts 0.8, 0.95, 1.05 and 1.25. Draw 14 scrambled Sobol points with seed 41. Raise the seven coordinates to powers 1/7 through 1/1 and take the cumulative product. This gives the distribution of seven sorted uniform draws rather than the stronger bias toward zero of direct uniform ratios.
2. Fit an exact GP on the seven realized times and this arm's standardized losses. Use zero mean, unit variance, a Matérn 5/2 kernel and 10⁻⁶ diagonal jitter. Choose the shared length scale by marginal likelihood over powers of two from 1/16 to 2.
3. Take the next 2,048 transformed Sobol points. Among valid new schedules, maximize the expected decrease below the best measured loss. Only that one proposal is evaluated. Update the GP and repeat for 14 acquisitions. Only the current search's own proposals and target losses enter its GP. Both objectives use the same starts and candidate stream.
4. Return the first minimum over 33 slots, counting controls, repeats and rejected proposals. Reuse exact grids across arms only to avoid duplicate draws. The budgets match measured proposals, not optimizer compute or wall time.

**Related, not compared:** Li and others, [AutoDiffusion](https://arxiv.org/abs/2309.10438), search for time steps with an evolutionary algorithm. Sabour and others, [Align Your Steps](https://arxiv.org/abs/2404.14507), optimize the steps for a given model and solver. qLogNEI comes from Ament and others, [Unexpected Improvements to Expected Improvement for Bayesian Optimization](https://arxiv.org/abs/2310.20708).

## Reproduce the comparison

From the repository root with [the standard dependencies](../../requirements.txt), SciPy and pytest:

```sh
p=research/bayesian-timestep-search
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$p/bayesian_timestep_replay.py"
python -m pytest -q "$p"
```

[Replay](bayesian_timestep_replay.py) uses the public [research fitter](../optimized-timestep-placement/fit_timesteps.py) to check schedules, not a custom `generate.py` API. It reconstructs the coordinate fits from the [earlier rows](../pixel-verified-solver-search/scores.jsonl), freezes the control scales and reruns [Bayesian selection](bayesian_timestep_search.py) on [new rows](scores.jsonl) in first-use order. Each line contains full-precision times and `[MSE, structure, cosine]` for every case, seed first then prompt. It prints exact selected grids and running minima. This is CPU replay, not new model inference.

Sampling used eager bfloat16 autocast, float32 noise and Prism, float16 SigLIP, packs of 32, PyTorch 2.15, Transformers 5.24.1, NumPy 2.5.5 and SciPy 1.18.1. Other versions can change rounding or Sobol points and hence the search path.
