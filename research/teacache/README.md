# TeaCache for sprite sampling

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can we tell when to skip the transformer stack before running it? **Partly, but the step number alone predicted changes better.** On Guidance 40, TeaCache skipped 115 of 160 stack evaluations. It stayed closer to the full 40-step draw than evenly spaced reuse at the same refresh count, but took about 11 ms longer per batch of 16.

**Stage: Inference.** This is a test of agreement with a full draw, not a change to the default sampler.

![Dense, TeaCache and fixed reuse on seed 103. Both shortcuts change the decorations on the pineapple and pear.](103-8.png)

*Top to bottom: full draw (dense), TeaCache, fixed refreshes. Seed 103, enlarged 5×. Compare the flowers beside the pineapple and the purple leaves around the pear.*

## How it works

[Feng Liu, Shiwei Zhang and colleagues](https://arxiv.org/abs/2411.19108) proposed TeaCache for video diffusion. Instead of running the transformer to find out how much its output changed, they estimate that change from the input to its first attention layer. Our [implementation](teacache.py) adapts the idea to the middle of the [Solstice generator](../../model.py), between the 32×32 input and output stages.

- Let `z` be the 16×16 tokens just before the first encoder block. Compute that block's actual modulated attention input `F = norm(z) × (1 + scale) + shift`. The cached residual is `R = stack(z) − z`, from the first encoder through the last decoder, including all three core passes and both decoder passes.
- Measure `d(F) = sum(abs(F_now − F_prev)) / sum(abs(F_prev))` across the entire batch. Fit a fourth-degree polynomial mapping `d(F)` to adjacent `d(R)` on dense trajectories. Unlike a direct output comparison, `d(F)` does not require running the stack. Use the most recent **input**, even after a skip.
- Clamp negative predictions to zero. Add up predicted changes until the sum reaches or exceeds the threshold. Refresh on that step and reset the sum. Force first and last evaluations. On a skip, use **current** `z + last refreshed R`; do not reuse the last velocity. Clear the cache for each draw. We still compute the stem, time and prompt conditioning, two pixel blocks and output head on all 40 evaluations. Euler reaches zero without calling the network there; its velocity denominator floor stays 0.05.

## Does the input predict drift?

[Inputs](inputs.json) and [traces](traces.json). Two dense batches of 16 objects (seeds 311, 312) supplied 78 adjacent transitions for calibration. From 1,001 evenly spaced thresholds between zero and the larger calibration sum, we picked the lowest threshold closest to 11 mean refreshes, to compare with a previous 11-call study. This gave **0.288187** and 11 refreshes on both calibration batches. The threshold was fixed before validation. Two dense batches with 16 different prompts and seeds 313, 314 supplied 78 validation transitions. For a step-only estimate, we averaged the two calibration values of `d(R)` at each step.

| Predictor of adjacent residual change | Pearson r | Mean absolute error | Error by validation seed |
|---|---:|---:|---:|
| Raw token change | .811 | .03629 | .03468, .03791 |
| Modulated input change | .864 | .03278 | .03141, .03415 |
| Modulated change with quartic | .978 | .01735 | .01944, .01526 |
| Mean calibration change at that step | .998 | .01134 | .01229, .01040 |

The last transition has a large influence. Without it, correlation was .920 for the quartic and .989 for the step-only estimate. Across the 58 validation positions where the gate would skip, mean accumulated prediction was .165 and mean **direct** residual change relative to the last refresh was .178. In 5/58 cases that direct change reached or exceeded the threshold (4/30 and 1/28 by seed). These steps come from just two dense draws. They cannot tell us the true residual after reuse has changed the trajectory. A sum of adjacent predictions need not equal a direct distance. We did not run a step-only cache policy.

## Settings and cost

Frozen Solstice 1.0 **Guidance 40**, uniform Euler, guidance 4, Prism 60M fp32, 32×32 RGBA. RTX 3090, PyTorch 2.15.0, CUDA 13.2, eager bf16 generator autocast. No second CFG branch or moving self-conditioning state on this checkpoint.

The 16 validation prompts × four evaluation seeds 101–104 gave 64 sprites per method. All 16 prompts in a batch shared the same starting noise. We checked identical starts across methods and kept prompt order, encoder and checkpoint fixed.

The fixed control rounds equally spaced indices between 0 and 39 using the gate's realized count per batch. It does not compute the gate. This compares refresh placement at equal stack work, not equal latency. MSE below is the mean squared difference from the dense draw across all four raw channels before clipping.

| Seed | Stack refreshes each | Skipped each | TeaCache seconds | Fixed seconds | TeaCache MSE | Fixed MSE |
|---|---:|---:|---:|---:|---:|---:|
| 101 | 11 | 29 | .700 | .690 | .01360 | .01673 |
| 102 | 11 | 29 | .701 | .690 | .02141 | .02479 |
| 103 | 11 | 29 | .701 | .691 | .04493 | .05522 |
| 104 | 12 | 28 | .743 | .732 | .03729 | .04934 |

Actual block entry counters recorded 45 stack refreshes per method instead of 160. Each skipped stack avoided 4 encoder, 24 core and 8 decoder block invocations. That is **4,140 avoided packed block calls** out of 6,080 including the pixel blocks (68.1%). It is not 115 skipped generator calls or a FLOP estimate. The generator still runs 40 times per batch.

Mean synchronized elapsed time was **.711 s vs .701 s** per 16 sprites. Time includes noise, instrumentation, gate synchronization and sampling; excludes loading, encoding, calibration, decoding and writes. TeaCache always ran before its paired fixed control. With only four pairs and no randomized timing order, the difference is not an isolated measurement of gate overhead.

**Up-front work:** two untimed calls gave identical outputs with the stock generator and the dense wrapper. Calibration cost 80 full calls (3.710 s with instrumentation) plus .006 s to fit and select the threshold. Validation used another 80 full calls (3.730 s). These diagnostics are not baseline timings. Including the eight timed batches, that makes 482 batched generator calls and 252 stack evaluations, excluding the saved controls.

## What changed in the sprites?

[All per-sprite measurements](metrics.csv). Relative to dense: alpha XOR counts changed mask pixels, RGB MAE compares 8-bit channels on common foreground, MSE compares all raw RGBA entries before clipping. Isolated pixels have no opaque neighbour in eight directions. No blanks.

| Method | Mean mask XOR | Mean RGB MAE | Mean MSE | Isolated pixels, total | Seconds per batch |
|---|---:|---:|---:|---:|---:|
| Dense 40, saved | 0 | 0 | 0 | 0 | 1.849 |
| TeaCache | 15.81 | 7.91 | .02931 | 1 | .711 |
| Fixed residual reuse | 19.72 | 9.04 | .03652 | 2 | .701 |
| TACache, saved | 19.52 | 11.72 | .03694 | 2 | .513 |
| Short Euler 11, saved | 16.34 | 9.50 | .03067 | 2 | .509 |

The dense reference and two previous 11-call controls came from the [TACache comparison](../tacache) on the same card, **not retimed here**. TACache compensates velocities between eleven real generator calls on a 40-step grid. Both saved shortcuts were faster in their session; they are not matched-latency controls.

TeaCache had lower MSE than fixed reuse on **48/64** sprites (95% interval 42–54), but lower than short Euler on only **33/64** (25–41). These are percentile bootstrap intervals on counts: 10,000 resamples of the 16 prompts with replacement, keeping methods paired and the four seeds fixed (bootstrap seed 42). They describe sensitivity to the prompt mix, not uncertainty across new seeds.

One AI reader inspected all eight sheets with shuffled rows before revealing the labels. The examples had been seen before, so this was not an independent blind test. The dense seed-103 pineapple has side flowers and the pear has purple leaves. Both shortcuts replace them with smaller marks. At 104, both turned a turquoise engine blue. These changes were not necessarily wrong for the prompt. There was no consistent visual winner. No independent preference ratings, single-image latency test, graph benchmark or evidence about Regular or Turbo.

| Seed | First eight prompts | Last eight prompts |
|---|---|---|
| 101 | [sheet](101-0.png) | [sheet](101-8.png) |
| 102 | [sheet](102-0.png) | [sheet](102-8.png) |
| 103 | [sheet](103-0.png) | [sheet](103-8.png) |
| 104 | [sheet](104-0.png) | [sheet](104-8.png) |

Each sheet shows dense, TeaCache and fixed, in that order. No output selection.

## How to run

From the repository root after [installing](../../README.md#install). No weights or GPU needed for these checks. [teacache_analyze.py](teacache_analyze.py) uses NumPy to refit the polynomial, verify the threshold, decisions and block totals, and summarize the saved measurements. The [CPU tests](test_teacache.py) also check residual reuse and dense parity on a small generator.

```sh
python research/teacache/teacache_analyze.py
python -m pytest -q research/teacache
```

To redraw, use one visible CUDA device and a new output directory. The [pilot](teacache_pilot.py) uses the [pinned public weights](../../solstice_hub.py) for Guidance 40-step and [Prism 60M](../../generate.py), downloaded on first use. Set `HF_HUB_OFFLINE=1` if already cached. The measured run used generator SHA-256 `bd31bb89eacd85b76a842ebdaf0add7eca70e2c68907a2e81d63fbfe44f60296` and encoder revision `6a290b0490f7b3dfd824d860019b177c57fa646a`.

```sh
python research/teacache/teacache_pilot.py --out runs/teacache
```

The replay recalibrates, checks validation drift and runs the matched comparison. Unlike the original run, it then **redraws** the three saved controls (248 extra batched generator calls using the supplied [TACache schedule](../tacache/table.json)). It checks starting noise and RGBA decoding and writes raw arrays, traces, scores and all eight sheets. Hardware and library versions can change the schedule, pixels and timings.

## Sources and code

- **Adapted from the equations:** Feng Liu, Shiwei Zhang et al., [Timestep Embedding Tells: It’s Time to Cache for Video Diffusion Model](https://arxiv.org/pdf/2411.19108), v2 §§3.2–3.4, equations 4–7 and Table 3. We used relative L1 change, polynomial scaling, accumulation and residual reuse. We fitted our own quartic to the whole batch and forced both endpoints to refresh.
- **Comparison only:** Xiao Liu, Kai Liu et al., [Accelerating Rectified Flow Models via Trajectory-Aware Caching](https://arxiv.org/pdf/2605.16789v3). The replay uses our [trajectory wrapper](../tacache/trajectory.py) for the controls and the same [error definitions](../tacache/tacache_results.py) for all methods. TeaCache itself never reuses a velocity.
- **Related, not tested here:** other ways to reuse a diffusion model's own features between steps. Ma and others, [DeepCache](https://arxiv.org/abs/2312.00858); Wimbauer and others, [Cache Me if You Can](https://arxiv.org/abs/2312.03209); Selvaraju and others, [FORA](https://arxiv.org/abs/2407.01425); Joseph Liu and others, [SmoothCache](https://arxiv.org/abs/2411.10510). The second and the last also set their schedules from measured changes in layer outputs.
