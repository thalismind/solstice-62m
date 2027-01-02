# Optimized timestep placement

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can Turbo get closer to Regular by moving its eight sampling steps, without making any more model calls?

**Yes on average, by a small amount.** On 64 held-out subjects and four seeds, the fitted times cut mean squared error to Regular by **2.69%** against the best simple control and **3.17%** against uniform spacing. The pictures didn't show a consistent improvement. We'd keep uniform spacing as the default.

To judge for yourself without labels, start with the [shuffled sheets](images/blind) before reading on.

![Two held-out examples, each with Regular, fitted, shifted and uniform rows. The fit removes a dish around a cupcake but adds a stray shape beside a woman.](images/examples.png)

*Seeds 11–14, left to right. In the first column on each side, look at the base of the cupcake and the space behind the woman's back. These are examples of opposite outcomes, not a random sample.*

**See also:** [Solver error cross](../solver-error-cross) looks at rounding instead of step placement: in made-up numbers, equal counts of changed pixels can hide different changes.

## Results

Solstice 62M 1.0, Turbo 8-step Euler, distilled guidance 4, Prism 60M, 32×32. Each number is the **mean squared error (MSE)** to Regular on the same prompts and starting noise. Lower means closer, not necessarily better looking.

| Split and use | Subjects | Seeds | Matched pairs | Uniform | Shifted (0.8) | Fitted |
|---|---:|---|---:|---:|---:|---:|
| Calibration: choose times by MSE | 32 | 1–4 | 128 | 0.124055 | 0.123355 | **0.118071** |
| Held out: measure MSE, review pictures separately | 64 | 11–14 | 256 | 0.142988 | 0.142282 | **0.138457** |

All **384 of 384** prompt–seed pairs have scores for all three grids. The primary comparison was fitted minus whichever of uniform and shifted scored lower on calibration, with uniform winning ties. **Shifted won that choice.** All three grids were distinct. No held-out scores went into the fit or control selection.

| Held-out comparison | Mean MSE difference | 95% paired prompt interval | Lower MSE on prompts (of 64) | Lower MSE on pairs (of 256) |
|---|---:|---:|---:|---:|
| **Fitted − shifted** | **−0.003825** | **−0.007665 to −0.000032** | 36 | 139 |
| Fitted − uniform | −0.004531 | −0.009251 to −0.000010 | 36 | 136 |
| Shifted − uniform | −0.000706 | −0.002523 to +0.001082 | 36 | 135 |

Negative favours the first grid. The counts compare errors per prompt (averaged over four seeds) or per prompt–seed pair, not visual votes. There were no ties. The last two comparisons are descriptive. The primary interval only just misses zero.

- **Seeds:** fitted minus shifted averaged −0.001624, −0.003579, −0.001631 and −0.008465 for seeds 11–14 respectively. The largest drop was at seed 14.
- **Subjects:** the fit helped on equipment (0.13910 vs 0.15443 shifted), but hurt on machines (0.14848 vs 0.13980) and miscellaneous subjects (0.15960 vs 0.15757). Each group has just eight held-out prompts.
- **Uncertainty:** average the four paired differences for each prompt, resample 64 prompts with replacement 10,000 times, then take the 2.5th and 97.5th percentiles of the means. This keeps the four shared seeds together. The intervals describe variation over these prompts, conditional on the seeds and selected grids. They don't cover new seeds, a new calibration set or other models.

[All scores](data/scores.csv) · [Means by group and seed, paired results and intervals](data/summary.json) · [All labelled sheets](images/sheets)

## What changed by eye

One AI reviewer examined all eight shuffled held-out sheets and wrote [first-pass notes](data/visual-notes.md) **before** opening the [key](data/blind-key.json), labelled sheets or main scores. Each prompt had its own A/B/C permutation, kept across its four seeds. The first pass saw the prompts, seeds and Turbo sprites, not Regular. The reviewer knew the methods, pilot result and shuffling code; the key was accessible, not independently withheld. This was a qualitative check, not an independent human preference test. No visual wins were counted.

Here are examples selected **after unblinding**, with the scores and Regular row now visible:

- [Cupcake, 44/11](images/sheets/holdout-41-48.png): row B was fitted. Like Regular it shows the cake on its own; both controls put it in a pale dish. Fitted MSE was 0.05789 vs 0.17568 shifted.
- [Picnic basket, 24/11](images/sheets/holdout-17-24.png): B was again fitted. The odd shape behind the woman isn't in the other rows. Fitted MSE rose to 0.23999 vs 0.18613 shifted.
- [Rabbit, 05/12](images/sheets/holdout-01-08.png): all three Turbo rows show the rabbit from the side instead of the requested rear view. Fitted (A) still scored better than shifted (B), 0.25420 vs 0.27146. **A smaller error needn't fix the prompt.**
- [Emerald ring, 27](images/sheets/holdout-25-32.png): within a seed the three Turbo versions are hard to tell apart. On the [turtle, 06/12](images/sheets/holdout-01-08.png), changing the times flips which way it faces. Both directions fit the prompt.

## Background and method

An Euler step uses the model's estimate at the start of an interval to move across that whole interval. Where the estimate changes quickly, shorter steps might help. With eight calls, that means taking longer steps elsewhere.

[BOSS](https://arxiv.org/abs/2312.16414) uses dynamic programming to choose steps and then refines the model. [Optimize Your Sampling](https://arxiv.org/abs/2608.18040) uses Bayesian optimization against a quality metric. Here the weights stay fixed. We move one time at a time and measure agreement with a more expensive draw.

### How it works

1. **Uniform:** start at 1 (noise) and subtract 1/8 at each step until 0 (finished). This is the released grid. Nine times give eight calls: Euler never evaluates the model at 0.
2. **Shifted:** replace each uniform time `t` with `s*t / (1 - t + s*t)`. Of 0.8, 0.95, 1.05 and 1.25, the lowest calibration error came from [0.8](data/shifted.json).
3. **Fitted:** start at the better control. Visit the seven interior times from noise to clean. At each time try moving halfway towards either neighbour, keeping only strict improvements and strictly decreasing times. Repeat at a quarter of the distance. The search scored **33 distinct grids**, including the controls. Eight calls is the cost **after** fitting, not the cost of the search.

The [fitted grid](data/fit.json), rounded, was `1 → 0.77718 → 0.75045 → 0.67997 → 0.35514 → 0.26031 → 0.23898 → 0.13667 → 0`. The long jump across the middle more than doubles the uniform step size.

### How we measured it

The [calibration](data/calibration.txt) and [held-out](data/holdout.txt) prompts are handwritten, with four and eight subjects respectively in each of [eight groups](data/groups.txt). The same four noise draws repeat across all prompts within a split. Held out means unused for choosing times, not necessarily unseen during model training.

For each prompt and seed, Regular and all Turbo grids share the conditioning and initial noise. Regular uses 30 Heun steps with the last step taken by Euler, and classifier-free guidance 4 at noise levels up to 0.75. That's 59 conditional and 44 unconditional evaluations, **103 calls** in all. Regular is a fixed reference, not an equal-cost competitor or ground truth.

We average squared differences over all pixels and all four RGBA channels of the final tensors, **before** clipping, rounding or turning alpha into a mask. This includes values that disappear in a PNG. The tables use the replay scores; the means agree with the fit record to within 0.00000001. These measurements don't tell us how fast the sampler runs.

### Earlier one-prompt pilot

CPU, one sweep, pack size 16. Each row is **one subject and one seed**, with no visual rating. The numbers are raw endpoint MSE from the [original fit record](pilot.json), rounded to four decimals.

| Prompt and use | Seed | Uniform | Shifted (0.8) | Fitted |
|---|---:|---:|---:|---:|
| `a gold key` — choose the times | 3 | 0.2003 | 0.1774 | **0.1545** |
| `a blue flask` — check those times | 4 | **0.0517** | 0.0695 | 0.0683 |

The fit beat the shift on both draws. **Against uniform, the gain reversed on the flask.** Both prompt and seed changed, so we can't separate their effects or estimate an interval from this check. The record preserves the grids, scores, settings and hashes, not the original software environment. These are historical scores, not a fresh run of the code below.

## How to run

From the repository root after [installing](../../README.md#install). To check the recorded results **without weights**, install the [development dependencies](../../requirements-dev.txt) and run:

```sh
python -m pytest -q research/optimized-timestep-placement
```

The [CPU tests](test_optimized_timestep_placement.py) recompute the summary from the CSV, check the 384 matched rows, hashes, call budgets, shuffled images and example crops, and exercise fitting and replay with stand-ins.

### Replay the chosen grids without searching

The following model commands use the public Safetensors and pinned Prism 60M encoder. Missing weights download on first use. The recorded run used packs of 32 on an RTX 3090 with CUDA BF16 autocast ([versions and encoder revision](data/environment.json)). The sheets use DejaVu Sans Bold. Use a **new** output directory for each replay.

```sh
p=research/optimized-timestep-placement
python "$p/sheets.py" --fit "$p/data/fit.json" --inputs "$p/data" --out runs/timestep-replay --device cuda
```

The original run used a sampler build with custom times passed directly into the sampling function. This package supplies those times to the existing integration loop in [generate.py](../../generate.py) instead. It uses the same Euler updates, self-conditioning, per-row noise and full model depth. This is a port, not a byte-for-byte copy of the run environment. Hardware, precision, package versions and batch size can change the results. The replay checks both splits against the supplied fit (`rtol=1e-5`, `atol=1e-7`); if numerical differences exceed that tolerance, repeat the fit on the same setup as the replay.

### Repeat the two-sweep comparison

```sh
p=research/optimized-timestep-placement
out=runs/timestep-comparison
mkdir -p "$out"
python "$p/fit_timesteps.py" pytorch/d62-1224/student-8-step.safetensors \
  --reference pytorch/d62-1224/teacher.safetensors --reference-steps 30 \
  --steps 8 --sampler euler --guidance 4 --text-encoder prism-60m --device cuda \
  --prompts-file "$p/data/calibration.txt" --seeds 1 2 3 4 --pack 32 \
  --held-out-prompts "$p/data/holdout.txt" --held-out-seeds 11 12 13 14 \
  --sweeps 2 --shifts 0.8 0.95 1.05 1.25 --output "$out/fit.json"
python "$p/sheets.py" --fit "$out/fit.json" --inputs "$p/data" --out "$out/replay" --device cuda
```

[fit_timesteps.py](fit_timesteps.py) records the chosen grids and their scores. [sheets.py](sheets.py) checks the protocol and model and prompt hashes, then replays the grids. [reporting.py](reporting.py) computes the paired statistics and makes the sheets. The recorded JSON files and CSV are in [data](data) (CSV line endings normalized). The [images](images) retain the original comparisons with a public title. Labelled rows are Regular, fitted, shifted and uniform. For the opening figure, take the right-hand blocks for prompts 44 and 24, keeping all four columns.

### Repeat the preliminary fit

```sh
p=research/optimized-timestep-placement
out=runs/timestep-pilot
mkdir -p "$out"
printf '%s\n' 'a gold key' > "$out/dev.txt"
printf '%s\n' 'a blue flask' > "$out/held.txt"
python "$p/fit_timesteps.py" pytorch/d62-1224/student-8-step.safetensors \
  --reference pytorch/d62-1224/teacher.safetensors --reference-steps 30 \
  --steps 8 --sampler euler --guidance 4 --text-encoder prism-60m --device cpu \
  --prompts-file "$out/dev.txt" --seeds 3 --held-out-prompts "$out/held.txt" --held-out-seeds 4 \
  --pack 16 --sweeps 1 --shifts 0.8 0.95 1.05 1.25 --output "$out/fit.json"
```

Compare the hashes, `timesteps`, `dev_mse` and `held_out_mse` in the output with [pilot.json](pilot.json).

## Sources

- **Related, not implemented:** Bao Nguyen, Binh Nguyen and Viet Anh Nguyen, [Bellman Optimal Stepsize Straightening of Flow-Matching Models](https://arxiv.org/abs/2312.16414); Travis Zhang and others, [Optimize Your Sampling: Tuned Diffusion Sampling with Bayesian Optimization](https://arxiv.org/abs/2608.18040). Both address where to spend sampling steps; we use neither search algorithm nor their code.
- **Related shift:** Esser and others, [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206), [equation 23](https://arxiv.org/html/2403.03206v1#S5.E23). Same curve, but here the factor is chosen by calibration error, not image resolution.
- **Ours:** the coordinate search against matched Regular endpoints, the controls and the comparison code, using this repository's [sampler](../../generate.py) and [weight loader](../../solstice_hub.py).
