# Alpha-sensitive trajectory calibration

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can we preserve more of a 40-step sprite's outline by changing **which 11 model calls** we keep? **A little, compared with our [standard TACache schedule](../tacache).** Moving three calls reduced the average number of pixels that changed opacity from 19.52 to 17.45. Ordinary 11-step Euler still came closer on average, at 16.34.

**Stage: Inference.** We measured agreement with a longer draw, not which sprite looks better. This is a development comparison, not a change to the default sampler.

![Seed 103: pineapple, apple, carrot, pear, bicycle, sailboat, airplane and train drawn five ways](comparison.png)

*Top to bottom: full Euler, alpha-sensitive schedule, standard TACache, repeat the last velocity, short Euler. Seed 103, enlarged 5×.*

The new schedule avoids the bright flecks beside the standard TACache sailboat. It still loses the flowers beside the pineapple and leaves a gap in its base. Short Euler keeps more of that base. The prompt was just “pineapple”: losing the flowers isn't necessarily a fault.

## How it works

[TACache](https://arxiv.org/pdf/2605.16789v3) takes all 40 Euler steps but asks the model for a new velocity only at selected steps, called anchors. It predicts the other velocities from how much the full sprite's velocity usually grows and turns at each step. Standard TACache takes the longest allowed jump between anchors. **We kept the same limits and the same velocity predictor, but chose anchors by how well they reconstruct alpha near an edge.** Every prompt and every pixel uses one fixed schedule. We don't predict separate foreground and background paths or compute masks while drawing.

### Choosing the calls

1. **Measure the full trajectories.** We reused draws from the [causal alpha-cache diagnostic](../causal-alpha-cache-diagnostics), not its masks: [32 prompts](../tacache/calibration.txt) × seeds 42 and 43, in batches of 16. From each unclipped float32 endpoint estimate `e = x − t v`, recover `v = (x − e) / t` and advance `x` with Euler in float64. This recovery is approximate. Late in the solve the implied endpoint can differ from the raw model output.
2. **Find all allowed schedules.** For velocities `v` and `w` a positive time gap `h` apart, use `a = (w − v) / h`, `k = dot(a, v) / dot(v, v)` and `d = h × norm(a − k v) / norm(v)`. At each transition take the mean plus one population standard deviation of each indicator over the 64 sprites. Keep steps 0, 1, 2, 38 and 39. One step is always allowed. Longer jumps span at most 12 steps with cumulative `abs(k) × h` at most 0.05 and cumulative `d` at most 0.50. These are the original pilot's limits, not tuned here.
3. **Score boundary errors.** On each full trajectory, use its actual velocity at anchors and recursively predict the rest. Mark pixels whose in-bounds 3×3 neighbourhood contains both positive and nonpositive alpha in the full endpoint estimate. Average `t × abs(predicted alpha velocity − full alpha velocity)` over this two-sided band (zero if empty), then equally over steps and sprites. This measures local reconstruction error at the full state. It ignores how a live draw drifts after a prediction.
4. **Pick one schedule.** Score the first 16 prompts with prediction curves fit on the other 16, then reverse the halves. Both seeds stay together. Only those scoring curves exclude the half being scored: the allowed schedules and the final prediction curves use all 64 sprites. Choose the lowest mean error, preferring the standard schedule then lexicographic order on ties. No comparison outputs entered the search.

| Schedule | Model calls (zero-based steps) | First half | Second half | Mean error |
|---|---|---:|---:|---:|
| [Standard](../tacache/table.json) | 0 1 2 9 10 11 **18 30 37** 38 39 | .11131 | .12219 | .11675 |
| [Alpha-sensitive](table.json) | 0 1 2 9 10 11 **14 20 32** 38 39 | .07257 | .08045 | .07651 |

The reduction of 34.5% is on the **selection score**, not an independent estimate of improvement. [All 219 schedules and both scores](search.json).

### Drawing with the schedule

At the start of each skip, take the velocity change at the anchor and remove the component along the preceding velocity, which may itself be predicted. Keep that direction fixed. At each skipped step project it perpendicular to the current velocity `v` and normalize to get `u`. Predict the next velocity as `exp(k × h) v + d × norm(v) u`. The Euler update uses a **negative** time increment toward zero.

## Matched results

Solstice 62M 1.0 Guidance 40-step, guidance 4, uniform Euler, Prism 60M fp32, 32×32 RGBA. RTX 3090, PyTorch 2.15.0, CUDA 13.2, eager bf16 autocast. [16 object prompts](../tacache/prompts.txt) × seeds 101–104 = 64 sprites per method. Each batch of 16 shared one seed. We verified identical starting noise across methods. Exact prompts and seeds differ from calibration, but subjects such as bicycles overlap.

Only the alpha-sensitive row was new. We reused the four controls from the same model and device. Last velocity repeats the last model prediction between the standard anchors. Short Euler takes 11 evenly spaced steps instead of 40.

| Method | Model calls | Contour F1 ↑ | Alpha flips ↓ | RGB MAE ↓ | Raw MSE ↓ | Median ms / batch |
|---|---:|---:|---:|---:|---:|---:|
| Full Euler | 40 | 1 | 0 | 0 | 0 | 1847 |
| Alpha-sensitive | 11 | .8975 | 17.45 | 10.74 | .03338 | 509 |
| Standard TACache | 11 | .8872 | 19.52 | 11.72 | .03694 | 513 |
| Last velocity | 11 | .8667 | 23.72 | 13.94 | .04363 | 508 |
| Short Euler | 11 | .9105 | 16.34 | 9.50 | .03067 | 508 |

[Per-sprite results](sprites.csv) averaged against full Euler. **Contour F1** compares the exact positions of opaque pixels with any transparent eight-neighbour, counting the outside as transparent. **Alpha flips** count binary opacity disagreements out of 1,024 pixels (opaque if alpha > 0). RGB mean absolute error uses only mutually opaque pixels, 0–255. Mean squared error uses all four raw channels before clipping.

[Call indices and times](calls.json) are for four synchronized batches per method after warmup. Timing includes noise and velocity prediction, not loading, encoding, calibration, decoding or file writes. Separate runs matched model calls, **not latency**. The small timing differences don't establish a speed advantage.

### What changed and what didn't

Compared with standard TACache, the new schedule had fewer flips on 39 pairs, tied 10 and had more on 15. Both mean flips and mean contour F1 improved on each seed, but **the interval for F1 includes zero**. Against short Euler, neither interval rules out a reversal.

| Alpha-sensitive minus control | Mean change in flips (95% interval) | Mean change in F1 (95% interval) |
|---|---:|---:|
| Standard TACache | −2.06 (−4.58 to −0.52) | +.0103 (−.0002 to +.0219) |
| Short Euler | +1.11 (−5.39 to +7.88) | −.0130 (−.0476 to +.0228) |

[Paired percentile intervals](summary.json): resample the 16 prompts and four seeds independently with replacement and keep all their combinations, using the same draws for every method (10,000 repetitions, random seed 401). With only four seeds these intervals are exploratory. They don't include uncertainty from schedule selection.

No blanks. Isolated opaque pixels without an opaque eight-neighbour totalled 0, 1, 2, 5 and 2 in results-table order. Only two reference components were thin by our definition (eight-connected with no filled 2×2). Standard TACache missed one completely; the other methods overlapped both. This says little about attached fine detail.

We inspected all eight 5× nearest-neighbour sheets by eye with a labelled reference and shuffled shortcut rows before revealing the key. The standard examples were already familiar. This was not an independent preference test. We didn't test single-sprite latency, compiled inference, end-to-end speed or other checkpoints.

## How to run

From the repository root after [installing](../../README.md#install). The first command needs only NumPy and Pillow. It independently enumerates the legal schedules, checks the recorded scores, ranking and calls, and rebuilds the statistics from the rows. The [CPU tests](test_alpha_sensitive_trajectory.py) also check the boundary score, contour definitions, saved controls and sampling on a toy model. Neither command downloads weights.

```sh
python research/alpha-sensitive-trajectory/review.py
python -m pytest -q research/alpha-sensitive-trajectory research/tacache
```

To redraw all five methods on CUDA with the saved schedules, use a new output directory. The public weights download on first use. Add `--recalibrate` to regenerate the four dense batches and recompute the fold scores and both schedules first. The raw trajectories aren't bundled. Hardware and library versions can change pixels, times and the search result. Recalibration stops if the standard schedule no longer uses 11 calls.

```sh
python research/alpha-sensitive-trajectory/alpha_sensitive_trajectory.py --out runs/alpha-sensitive-trajectory
```

## Sources and code

- **Adapted:** Xiao Liu, Kai Liu and colleagues, [Accelerating Rectified Flow Models via Trajectory-Aware Caching](https://arxiv.org/pdf/2605.16789v3), §§3.3–3.4 and Appendices A–B. We used the paper's projection, Appendix A's mean plus one standard deviation rather than equation 5's mean alone, and the FLUX.1-dev bounds. The [boundary-based search](calibrate.py) is ours.
- **Compared, not imported:** the authors' [Apache-2.0 repository](https://github.com/XiaoLiu1237/TACache/tree/62c528b8a563f3061f938442fc9a8dcb3152fc7c). Their `core.py` records both projected acceleration and log-norm change. Their image `calibration.py` uses the latter. Our [TACache implementation](../tacache/trajectory.py) uses the signed projection per sprite, not a flattened batch.
- **Used:** [the comparison script](alpha_sensitive_trajectory.py) wraps the [Solstice sampler](../../generate.py) with the [pinned public checkpoint](../../solstice_hub.py). [Review code](review.py) measures the sprites and draws the sheets.
