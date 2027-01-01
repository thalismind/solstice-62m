# Restart Sampling

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

If we add noise and spend two steps drawing part of the way again, do we get more variety for the same number of model calls? **It depends on the comparison.** Across seeds, outlines varied a little more with either restart than with Euler, but less than with Heun. Neither restart increased average RGBA variation over either baseline. More variation needn't mean better sprites.

![Four columns of golden flasks and watering cans: Euler, Heun, late restart and mid restart](examples.png)

*Columns: Euler, Heun, late restart, mid restart. Top: golden flask, seed 101. Below: watering can, seeds 101–104 in order. Read down a column to compare seeds. The flask keeps nearly the same outline across methods. On the brown can (103), the marks below the spout change from scattered dots to a small green patch in the last column. Detached marks count towards variation too.*

## How it works

[Xu and others](https://arxiv.org/abs/2306.14878) interrupt a draw, jump to a noisier state without a model call, then solve back to the interruption point. They study whether that can reduce accumulated errors. Here we tested a narrower question about **variation across seeds**, not error correction.

Solstice draws from `t = 1` to `t = 0`. Its linear path is `x_t = (1 − t) x₀ + t ε`, so simply adding noise as in the paper's diffusion example would leave too much signal. To go from `s` back up to `t > s`, use a new independent standard Gaussian `z`:

```text
a   = (1 − t) / (1 − s)
x_t = a x_s + sqrt(t² − a² s²) z
```

If the incoming state has the intended distribution, the signal coefficient becomes `1 − t` and the noise variance becomes `a² s² + (t² − a² s²) = t²`. That doesn't guarantee that a model's approximate draw has the right distribution.

We made **one jump** (`K = 1`), clearing the previous clean estimate used for self-conditioning. We replayed the interval in two Euler steps, then continued on the main grid without another reset. Both schedules are ours, not settings recommended in the paper.

## Comparison at 33 calls per sprite

Solstice 1.0 Regular at full depth, Prism 60M in fp32, guidance 4. [16 objects × four seeds (101–104)](inputs.json), eight batches of eight with the method order rotated. A seed gives the same starting noise across prompts and methods. The two restart schedules also share their jump noise (seed + 1,000,003). No training or reference pictures.

| Method | Schedule | Prompted + empty-prompt calls |
|---|---|---:|
| Euler | 19 equal steps | 19 + 14 |
| Heun | 10 equal steps, Euler on the last | 19 + 14 |
| Late restart | Euler 17; at 1/17 jump to 5/17, replay via 3/17 to 1/17 | 19 + 14 |
| Mid restart | Euler 17; at 5/17 jump to 9/17, replay via 7/17 to 5/17 | 19 + 14 |

At noise time `≤ 0.75001` the model also runs with the empty prompt for classifier-free guidance. Each schedule has five prompted-only and fourteen guided evaluations. Equal calls don't establish equal time.

## Results

For each object and method we compared all six pairs of seeds, then averaged equally over objects. **Mask distance** is one minus intersection over union of opaque pixels, without aligning the sprites. **RGBA distance** is mean absolute difference across all four channels of all decoded pixels divided by 255 (transparent pixels zeroed). Higher means more change.

| Method | Objects × seeds | Mask distance | RGBA distance | Mean opaque pixels | Mean colours | Isolated pixels (sprites affected) |
|---|---:|---:|---:|---:|---:|---:|
| Euler | 16 × 4 | .321066 | .117636 | 371.64 | 277.84 | 4 (2) |
| Heun | 16 × 4 | .332375 | .122348 | 372.00 | 284.94 | 3 (2) |
| Late restart | 16 × 4 | .329751 | .117627 | 370.94 | 280.09 | 6 (3) |
| Mid restart | 16 × 4 | .326432 | .116694 | 370.38 | 280.48 | 5 (2) |

No sprite was blank or touched the edge (256 draws). An isolated pixel has no opaque neighbour in any of eight directions. Colours are distinct visible 8-bit RGB triples, not perceived shades.

| Restart minus baseline | Mean mask difference (95% interval) | Objects with more mask variation (95% interval for share) |
|---|---:|---:|
| Late − Euler | +.008685 (+.002260 to +.015861) | 11/16 (43.8–87.5%) |
| Mid − Euler | +.005366 (−.000938 to +.011859) | 10/16 (37.5–87.5%) |
| Late − Heun | −.002624 (−.005664 to +.000446) | 6/16 (12.5–62.5%) |
| Mid − Heun | −.005943 (−.009957 to −.002854) | 3/16 (0–37.5%) |

The intervals are percentile bootstraps over prompts (10,000 resamples, NumPy seed 0), keeping methods and seed pairs together. They show sensitivity to this mix of objects, not uncertainty over new seeds.

**Limits.** Four shared seeds, one model and two schedules. We traded main steps for replay and reset self-conditioning, so this doesn't isolate the effect of the new noise. The illustrations are examples, not a ranked visual test. We didn't establish better prompt following, a quality plateau or a speedup.

## How to run

From the repository root after [installing](../../README.md#install), reproduce the summaries from the [per-object distances](prompts.csv) and [per-sprite checks](sprites.csv), or run the [CPU tests](test_restart_sampling.py) without weights (tests need pytest):

```sh
python research/restart-sampling/verify.py
python -m pytest -q research/restart-sampling/test_restart_sampling.py
```

To repeat the draws with the public weights (downloaded on first use), give a new output directory:

```sh
python research/restart-sampling/draw_restart.py runs/restart-sampling
python research/restart-sampling/verify.py runs/restart-sampling
```

[The runner](draw_restart.py) records noise hashes, model calls, raw arrays and sprites. [Verification](verify.py) checks the schedules, guidance, resets, matching seed hashes and raw-to-PNG conversion, then writes both CSVs and `examples.png` alongside the draws.

The default is CPU. The table used `--device cuda` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`, PyTorch 2.15, CUDA 13.2, bf16 generator autocast and Transformers 5.24.1. CPU and CUDA noise differ even for the same seed. The CSVs reproduce the summaries without relying on exact redraws; the raw tensors aren't bundled.

## Sources

- Yilun Xu, Mingyang Deng, Xiang Cheng, Yonglong Tian, Ziming Liu and Tommi Jaakkola, [Restart Sampling for Improving Generative Processes](https://arxiv.org/pdf/2306.14878v2), §4.1, equations 3–4 and Appendix B.2, Algorithm 2. We adapted the jump and replay. The appendix discusses changing the forward kernel and using Euler instead of Heun.
- [Authors' Stable Diffusion implementation](https://github.com/Newbeeer/diffusion_restart_sampling/blob/b1e0022406e619cafb118a69b70a90484fb84c94/diffuser/diffusers/pipelines/stable_diffusion/pipeline_stable_diffusion.py#L752-L817): checked the placement of the restart loop, not copied or run. [Our implementation](restart.py) uses the linear-path transition above and [Solstice's integrator](../../generate.py).
