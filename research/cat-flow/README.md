# CAT-Flow

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Does taking smaller steps when the model changes direction or speed bring a draw closer to a long Heun solve? **Not on average here.** At both settings of CAT-OT, Euler with evenly spaced steps on either side of the guidance switch came closer for the same number of model calls. This is a test of agreement with Heun, not a vote on which sprite looks best.

![Three rows of five sprites: a golden flask, a harp and an airplane, each drawn with Heun and two pairs of shorter schedules](examples.png)

*Left to right: Heun 30, CAT-OT at λ = 4, its Euler control, CAT-OT at λ = 8, its control. Golden flask (seed 21), harp (23), airplane (23). At λ = 8 the flask grows two dark projections with CAT-OT. The last airplane keeps the pink but faces the other way. Here CAT-OT's cream plane is closer to Heun by our measure (.159 vs .228).*

## How it works

[Li and others](https://arxiv.org/abs/2609.01746) use changes in the predicted velocity to choose the next step without asking the model for an extra prediction. We tested their **CAT-OT** (change over time), not CAT-OV. Solstice runs from noise at `t = 1` to the finished sprite at `t = 0`, the reverse of the paper's clock.

1. Take a first step of 0.01. From then on, estimate acceleration as `a = (v − previous_v) / previous_step`, using the step actually taken.
2. Choose `h = min(t, max(0.01, λ / ‖a‖₂))`. The norm covers all 4 × 32 × 32 values of **one** sprite. If it is zero, go straight to the end.
3. Update `x ← x − h v` and `t ← t − h`. Stop at zero. Each sprite has its own clock. We keep the velocity history when guidance starts and don't add the optional startup steps in Appendix F.

**Matching the cost.** Every step uses one prediction with the prompt. At `t ≤ 0.75001` guidance adds a prediction with the empty prompt. Suppose CAT-OT used `n` prompted and `m` empty-prompt calls. The control takes `n − m` equal Euler steps from 1 to 0.75 and `m` equal steps from 0.75 to 0. All 128 pairs matched both counts. This control needs the counts from the adaptive draw first: it tests the spacing, not how to choose a budget in advance.

## Results

Solstice 1.0 Regular at full depth, Prism 60M in fp32, guidance 4, previous clean estimate as self-conditioning. [16 objects, seeds 21–24](inputs.json), in eight batches of eight. Every method starts from the same noise for a seed, also shared across objects. The reference is uniform 30-step Heun with a final Euler step (59 prompted + 44 empty-prompt calls). We chose λ = 4 and 8 before drawing; they are not paper defaults.

We measured mean squared error (MSE) against the reference over **raw RGBA** values, before clipping or making alpha binary. The difference is CAT-OT minus its control, computed before rounding. Lower is closer.

| λ | Objects × seeds | CAT-OT MSE | Control MSE | Mean difference (95% interval) | Lower error with CAT-OT (95% interval for share) |
|---|---:|---:|---:|---:|---:|
| 4 | 16 × 4 | .043918 | .036045 | +.007873 (+.001885 to +.014019) | 22/64 (25.0–43.8%) |
| 8 | 16 × 4 | .072548 | .058739 | +.013810 (+.006741 to +.020948) | 17/64 (15.6–39.1%) |

The mean difference was positive for each seed at both settings, though only +.000013 at λ = 4 for seed 22. The airplane was an exception by subject: averaged over its four seeds, CAT-OT came closer at both settings. No sprite was blank or touched the edge (320 draws including the references).

| λ | Prompted calls, median (range) | Empty-prompt calls, median (range) | Total calls, median (range) | Mean total |
|---|---:|---:|---:|---:|
| 4 | 34.5 (23–58) | 28 (15–51) | 62.5 (38–109) | 65.08 |
| 8 | 16.5 (9–33) | 12 (5–29) | 29 (14–62) | 31.31 |

One λ = 4 draw (train engine, seed 22) took **more** calls than Heun's 103. Calls are per sprite, not batched invocations or elapsed time.

**Limits.** The intervals are percentile bootstraps over the 16 prompts (10,000 resamples, NumPy seed 0), keeping all four seeds and both methods together. They describe sensitivity to the mix of these development prompts, not new seeds or other models. Guidance itself can cause a velocity jump. Changing batch sizes can change rounding. We didn't rank the pictures or measure speed, and Heun is not ground truth.

## How to run

From the repository root after [installing](../../README.md#install), check the [paired data](pairs.csv) and run the [CPU tests](test_cat_flow.py) without weights (tests need pytest):

```sh
python research/cat-flow/verify.py
python -m pytest -q research/cat-flow/test_cat_flow.py
```

To draw again with the public weights (downloaded on first use), give a new output directory:

```sh
python research/cat-flow/draw_cat_flow.py runs/cat-flow
python research/cat-flow/verify.py runs/cat-flow
```

[The runner](draw_cat_flow.py) supplies per-sprite times to the eager PyTorch backend in [generate.py](../../generate.py). [The solver](cat_ot.py) records the steps, acceleration norms and call counts. [Verification](verify.py) checks these traces and the PNGs against the raw arrays, then writes `pairs.csv` and `examples.png` beside the draws. A draw that never reaches a guided evaluation has no matched control and is marked unmatched.

The default is CPU. The table used `--device cuda` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`, PyTorch 2.15, CUDA 13.2, bf16 generator autocast and Transformers 5.24.1. CPU noise differs from CUDA noise even with the same seed. The CSV reproduces the summaries without relying on exact redraws; the original raw tensors aren't bundled.

## Sources

- Qinchan Li, Pedro Cisneros-Velarde, Keru Fu, Samuel Antunes Miranda, Sharan Vaswani and Hao Zhang, [CAT-Flow: Curvature-Adaptive sTeps for Flow Matching](https://arxiv.org/pdf/2609.01746v1), §4.2, equation 6 and Algorithm 1. Our own implementation from the equations and [authors' pseudocode](https://arxiv.org/src/2609.01746v1) (`4-method.tex`).
- The decreasing clock, guidance, per-sprite batching and count-matched comparison are our Solstice setup.
