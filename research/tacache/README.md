# TACache: trajectory-aware caching

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can we skip model calls and still get the same sprite as 40 steps of Euler? **Not reliably.** TACache cut 40 model calls to 11 and sped up sampling by 3.60×. Estimating the missing velocities worked better on average than just repeating the last one. But **ordinary 11-step Euler was about as fast and stayed closer to the reference** on all three mean errors.

**Stage: Inference.** This is a test on Guidance 40-step, not a change to the default sampler. We measured agreement with a longer draw, not which sprite people prefer.

![Pineapple, pear, bicycle and train. Rows are full Euler, TACache, last velocity and short Euler.](comparison.png)

*Top to bottom: full 40, TACache, repeat the last velocity, uniform 11. The first three columns use seed 103 and the train uses 104. Enlarged 5×.*

## How it works

At each Euler step the model predicts a velocity for the entire sprite. [Liu and colleagues](https://arxiv.org/abs/2605.16789v3) separate two ways that velocity can change: its length and its direction. TACache uses full draws to learn where both change slowly enough to skip calls. It's still taking 40 Euler steps; only 11 of them ask the model for a new velocity.

1. **Measure the changes.** For successive velocities `v` and `w` a positive time gap `h` apart, take `a = (w − v) / h`. Project onto `v` to get `k = dot(a, v) / dot(v, v)`. The turn size is `d = h × norm(a − k v) / norm(v)`. We compute these per sprite, over all four channels. At each transition we take the mean plus one population standard deviation of each quantity across sprites.
2. **Pick the calls to keep (anchors).** Always keep the first and last two. Elsewhere choose the longest interval up to 12 steps where the sum of `abs(k) × h` is at most 0.05 and the sum of `d` at most 0.50. If no skip fits, advance one step. These are the paper's FLUX.1-dev settings, not tuned for Solstice.
3. **Fill in the gaps.** Before a skip, take the change from the preceding velocity to the new anchor, removing the component along that preceding velocity. The preceding value may itself be a prediction. On each skipped call project this fixed direction perpendicular to the current `v` and normalize to get `u`. Predict `exp(k × h) v + d × norm(v) u` and use it as the next velocity. The Euler update uses the **negative** time step toward zero. No tokens, features or masks are cached separately.

## Settings and results

Solstice 62M 1.0 Guidance 40-step, guidance 4, native uniform Euler, Prism 60M fp32, 32×32 RGBA. RTX 3090, PyTorch 2.15.0, CUDA 13.2, eager bf16 autocast. Guidance is an input; there's no second model call for an empty prompt.

- **Calibration:** [32 prompts](calibration.txt) × seeds 42 and 43, four packs of 16. We reused full trajectories from the [causal alpha-cache diagnostic](../causal-alpha-cache-diagnostics), not its masks. From each saved float32 implied endpoint `e = x − t v` we recovered `v = (x − e) / t` and advanced `x` in float64. This is approximate. The [per-sprite indicators](indicators.npz) gave a [fixed schedule](table.json) with zero-based calls **0, 1, 2, 9, 10, 11, 18, 30, 37, 38, 39**.
- **Comparison:** [16 different object prompts](prompts.txt) × seeds 101–104, 64 sprites per method. Each pack used one seed shared by all 16 prompts. We matched starting noise across methods and rotated their order by seed. Reuse took the same anchors as TACache but held velocity constant between them. Short Euler spaced its 11 calls uniformly from the start.

| Method | Model calls | Seconds per pack (range) | Alpha changes (px) | RGB MAE | Raw MSE |
|---|---:|---:|---:|---:|---:|
| Full Euler 40 | 40 | 1.849 (1.844–1.855) | 0 | 0 | 0 |
| TACache on 40 | 11 | 0.513 (0.509–0.519) | 19.52 | 11.72 | .03694 |
| Reuse on 40 | 11 | 0.509 (0.507–0.513) | 23.72 | 13.94 | .04363 |
| Uniform Euler 11 | 11 | 0.509 (0.508–0.512) | 16.34 | 9.50 | .03067 |

[Call logs](calls.json): mean and observed range of four synchronized wall times per method, after two untimed model calls. Each timing includes starting noise and any velocity correction, not loading, text encoding, calibration, decoding or file writes. Speedup is the ratio of mean times. Building the schedule from scratch would also require the four full calibration packs.

[Per-sprite results](sprites.csv): mean errors against full Euler 40, lower is closer. We counted changes of binary opacity out of 1,024 pixels, took mean absolute RGB difference per channel (0–255) over pixels opaque in both images, and measured mean squared difference on all four raw channels before clipping. We averaged each measure over sprites, not over all pixels pooled together.

## What changed and what didn't

TACache had lower raw MSE than reuse in **40/64** cases (95% interval 31–49), but lower than short Euler in only **24/64** (18–30). These are percentile bootstrap intervals on counts, resampling the 16 prompts 10,000 times with replacement (seed 42) with methods paired and the four seeds fixed. The mean advantage over reuse didn't extend to median alpha changes: 11.5 for TACache, 10.5 for reuse and 6 for short Euler. No blanks. Total isolated opaque pixels with no opaque eight-neighbour: full 0, TACache 2, reuse 5, short 2.

We inspected eight sheets with randomized row order before revealing the methods. In the examples above the bicycle stays recognizable. TACache kept the train turquoise like the full draw while the other shortcuts made it blue. But the pineapple lost its bright side flowers and much of the base (120 alpha changes), and the pear's purple decorations broke into specks. Those decorations weren't requested: losing them is a change, not necessarily worse art.

One untuned schedule, simple objects, four shared seeds and no independent ratings. This doesn't establish quality equivalence, single-sprite latency, performance with compiled models or CUDA graphs, or results on Turbo.

## How to run

From the repository root after [installing](../../README.md#install). The first command summarizes the saved rows and checks the call indices. The [CPU tests](test_tacache.py) also rebuild the schedule from the saved indicators and check the equations, recursion and matched sampling on a toy backend. No downloads for either check.

```sh
python research/tacache/tacache_results.py
python -m pytest -q research/tacache
```

To redraw on CUDA with the supplied schedule, use a new output directory. Add `--recalibrate` to rebuild the schedule from the calibration prompts first. The public weights download on first use. Hardware and library versions can change the timings, pixels and recalibrated schedule.

```sh
python research/tacache/tacache_pilot.py --out runs/tacache
```

## Sources and code

- **Adapted:** Xiao Liu, Kai Liu and colleagues, [Accelerating Rectified Flow Models via Trajectory-Aware Caching](https://arxiv.org/pdf/2605.16789v3), equations 2–8 and 11–13, Appendix A and Algorithm 1. [Our implementation](trajectory.py) applies the projection and prediction to whole RGBA velocities.
- **Compared, not imported:** the authors' [Apache-2.0 repository](https://github.com/XiaoLiu1237/TACache/tree/62c528b8a563f3061f938442fc9a8dcb3152fc7c). Their `core.py` records both a log-norm change and a projection. Their `calibration.py` uses the log-norm version. We used the paper's signed projection per sprite, not a flattened batch. This isn't a parity test of their code.
- **Used:** [tacache_pilot.py](tacache_pilot.py) wraps the [Solstice sampler](../../generate.py) and uses the [pinned weights](../../solstice_hub.py). [tacache_results.py](tacache_results.py) computes the paired errors and draws the example sheet.
