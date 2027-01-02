# BOSS: choosing Euler steps with a shortest path

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can ten Euler steps get closer to a 40-step draw just by moving the steps? **Yes on these inputs.** On Guidance 40, the BOSS grid cut mean squared error to the 40-step result by **13.1%** compared with ten evenly spaced steps. Both took ten model calls per sprite. **We saw no consistent improvement in prompt following.**

![Seed 104: pineapple through train engine, drawn with uniform 40, BOSS 10 and uniform 10](104-8.png)

*Top to bottom on every sheet: the 40-step reference, BOSS 10, uniform 10. At seed 104, BOSS loses the green trail beside the carrot but keeps the pale patch. Its mask disagrees with the reference at 49 pixels instead of 64. Both short runs draw a blue engine instead of a turquoise one.*

**See also:** [Solver error cross](../solver-error-cross) looks at rounding instead of step placement: in made-up numbers, equal counts of changed pixels can hide different changes.

## Results

[16 object prompts](inputs.json) × four seeds, with the same starting noise for all prompts at each seed. Each entry is a mean over the 64 paired cases. Lower means closer to the matching 40-step draw, not closer to ground truth.

| Measure | Uniform 10 | BOSS 10 | BOSS − uniform (95% interval) |
|---|---:|---:|---:|
| Endpoint mean squared error (MSE) | .03533 | .03069 | −.00463 (−.00760 to −.00202) |
| Mask disagreements (pixels) | 19.06 | 16.33 | −2.73 (−4.81 to −.97) |
| Visible RGB mean absolute error | 10.88 | 9.75 | −1.13 (−1.65 to −.68) |

[Scores for every pair](metrics.csv). For each sprite we measured MSE over all four raw RGBA channels before clipping, counted pixels where the opacity masks (`alpha > 0`) differed, and measured absolute RGB error per channel on a 0–255 scale after clipping and rounding, only where both sprites were opaque. No masks were blank or disjoint.

BOSS had lower MSE on **50 of 64** cases (78.1%, interval 60.9–92.2%) and higher MSE on 14. The mean fell for each seed.

| Seed | Uniform MSE | BOSS MSE | First eight prompts | Last eight prompts |
|---|---:|---:|---|---|
| 101 | .01402 | .01074 | [Gem to feather](101-0.png) | [Pineapple to train](101-8.png) |
| 102 | .02843 | .02489 | [Gem to feather](102-0.png) | [Pineapple to train](102-8.png) |
| 103 | .04806 | .04236 | [Gem to feather](103-0.png) | [Pineapple to train](103-8.png) |
| 104 | .05080 | .04478 | [Gem to feather](104-0.png) | [Pineapple to train](104-8.png) |

**Intervals.** We resampled prompts and seeds separately with replacement, keeping the same combinations for both methods (10,000 paired bootstrap samples, NumPy seed 231216414, 2.5th and 97.5th percentiles). With only four noise draws, these intervals describe sensitivity to the mix of these examples. They don't cover refitting the grid or testing a new model.

### What changed by eye

At seed 102 both short runs added a spur to the pineapple and strokes below the sailboat. At 103 both lost the flowers beside the pineapple and reduced the pear's purple petals to small marks. The train looked like a rail car in all three rows. Often the colours or contours changed without making the subject easier to recognise.

One AI reader inspected all eight sheets enlarged 5× with nearest-neighbour scaling. The rows were shuffled and the reader recorded observations before seeing the key or the aggregate scores. The reader had seen the controls in earlier studies. This was not an independent preference test, and we didn't count visual wins.

## How it works

**Source:** Bao Nguyen, Binh Nguyen and Viet Anh Nguyen, [Bellman Optimal Stepsize Straightening of Flow-Matching Models](https://arxiv.org/pdf/2312.16414v3), §§3.1–3.3, equations 5–8. We wrote [our implementation](bellman.py) from the equations. The paper first chooses step sizes and then refines the velocity network. We tested **only the grid selection**, keeping the released weights fixed.

**Related, not compared:** Watson and others, [Learning to Efficiently Sample from Diffusion Probabilistic Models](https://arxiv.org/abs/2106.03802), used dynamic programming earlier to choose a fixed number of time steps for a trained diffusion model. Sabour and others, [Align Your Steps](https://arxiv.org/abs/2404.14507), optimize the steps for a given model and solver.

1. **Price each possible jump.** On a saved 40-step Euler path, predict the state at a later point `k` with one step from `j`, using only the velocity at `j`. Measure the squared Euclidean distance to the saved path at `k` and average across sprites:

   ```text
   cost(j,k) = mean ||x[k] − x[j] − (t[k] − t[j]) v[j]||²
   ```

   Solstice noise time runs from 1 down to 0. The traces stored the initial noise and implied clean estimates `d[j] = x[j] − t[j] v[j]`. We recovered `v[j] = (x[j] − d[j]) / t[j]` at positive times and advanced in float64. The saved estimates were rounded, so intermediate states are approximate. We checked the final states against the saved endpoints. The measured velocity already includes the [model's](../../model.py) 0.05 denominator floor; we don't apply it a second time.

2. **Choose exactly ten jumps.** For each point and remaining step budget, dynamic programming compares the cost of every possible next jump plus the least cost from there to the end. Exact ties go to the earliest next index. We used 41 time points rather than the paper's 101.

3. **Freeze the grid and replay it.** Calibration used [32 prompts](../tacache/calibration.txt) × seeds 42 and 43 in four saved batches of 16. We averaged [the four cost matrices](costs.npz) without new model calls. The [selected times](grid.json), rounded here, were `1, .9, .8, .725, .675, .6, .5, .375, .225, .1, 0`.

The summed **local cost** fell from 2.4830 to 1.4622 (41.1%). Each candidate jump starts on the long path. In the actual ten-step replay, each jump starts where the preceding short step landed. That's why the local cost reduction isn't the endpoint MSE reduction, and neither measures visual quality.

## Replay settings and limits

- Solstice 62M 1.0 [Guidance 40-step](../../README.md#models), 32×32, guidance 4, Prism 60M in float32, eager PyTorch 2.15 with bfloat16 generator autocast on an RTX 3090. The guidance-distilled model runs once per positive time, with no empty-prompt branch or evaluation at zero.
- The replay prompts and seeds differed from calibration but had appeared in earlier studies. We reused the uniform 10 and uniform 40 draws. Both short methods ran even and odd prompt indices separately in batches of eight. The reference used batches of 16, which can change rounding.
- Starting tensors matched across all three methods. Text feature hashes matched between the short runs. For the reference we verified prompt order and encoder files, not feature hashes. [Recorded BOSS calls](calls.json): eight batches × ten forwards × eight sprites, or 80 batch calls and 640 row evaluations. We didn't compare latency with the saved controls.

## How to run

From the repository root, [replay the analysis](analyze.py) with NumPy alone. It recomputes the shortest path and uniform cost, checks the exact float32 grid digest and batch records, then recomputes the paired statistics from the CSV. The [Bellman tests](test_bellman.py) check signed steps, exhaustive search and ties. The [BOSS tests](test_boss.py) check the saved results and exercise the frozen grid through the [public Euler sampler](../../generate.py) on CPU. Neither command needs weights.

```sh
python research/boss/analyze.py
python -m pytest -q research/boss
```

This replays the search and summaries, **not** the extraction of costs and scores from raw tensors. The [original collector](boss_pilot.py) uses archived calibration traces and controls that aren't bundled. We checked both ten-step runs by replaying their saved velocities and verified all three sets of decoded sprites against the raw endpoints.

To draw **only the BOSS row** for all four seeds after [installing](../../README.md#install), give [draw.py](draw.py) a local Guidance 40-step checkpoint (SHA-256 `bd31bb89eacd85b76a842ebdaf0add7eca70e2c68907a2e81d63fbfe44f60296`). It uses CUDA and Prism 60M revision `6a290b0490f7b3dfd824d860019b177c57fa646a` (downloaded on first use). It creates `boss-draws/` with one PNG per seed and prompt index. Hardware and library versions can change rounding.

```sh
PYTHONPATH=. python research/boss/draw.py pytorch/d62-1224/guidance-40-step.safetensors
```
