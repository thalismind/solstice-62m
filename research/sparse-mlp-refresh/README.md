# Sparse MLP refresh with lagged boundary protection

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can we reuse part of a previous model call and keep the sprite's outline closer to a fully recomputed draw?

**Yes, on these batches of 16.** At the same amount of skipped work, giving the previous outline priority cut mean opacity disagreements from **3.06 to 1.78 pixels**. Both sparse policies shortened median sampling time by about 4% on one RTX 3090. At batch one the isolated sparse MLP was **slower** than the dense one.

![Seed 211, dense reference above protected and plain sparse refresh](211.png)

*Protection can still break an outline. The wooden bow in column nine loses part of its upper limb in the middle row: eight pixels changed opacity, against two with plain refresh. At [seed 212](212.png) the same prompt went the other way: one disagreement with protection, 22 without.*

## Background

A transformer block uses attention to mix information across positions. Its feed-forward network (MLP) then processes each position separately. [ToCa](https://arxiv.org/abs/2410.05317) refreshes selected token features and reuses others. We test that idea **only in the 16×16 MLPs**, leaving all attention dense. We don't use ToCa's attention scores or its full caching scheme.

Our earlier [causal alpha-cache diagnostics](../causal-alpha-cache-diagnostics/) measured how often the previous outline caught the next opacity changes **without** reusing features. Here we actually shrink the inputs to the MLP. The timing profile and the sprite comparison below come from **one run**.

## How it works

Solstice 62M 1.0, 32×32, Guidance 40, uniform Euler, embedded guidance 4, Prism 60M float32, PyTorch CUDA bfloat16 autocast.

1. **Save the last dense result.** Cache each SwiGLU output before the residual gate. That's four encoder sites and four decoder sites on each of two passes. The passes share weights but have separate buffers. Batch rows stay in order. Every solve starts dense.
2. **Locate the previous outline.** From the preceding dense call, estimate the clean sprite as `x − t × v`. The model's velocity denominator has a floor of 0.05, so this isn't necessarily the raw prediction. Mark each pixel whose in-bounds 3×3 neighbourhood contains both opaque (alpha > 0) and transparent pixels. A 16×16 token is marked if any of its 2×2 pixels is marked. No current or future output is available to the selector.
3. **Choose 168 of 256 positions per sprite.** The earlier [dense traces](../causal-alpha-cache-diagnostics/transitions.csv) peaked at 167 marked tokens, rounded up to a multiple of eight. Plain refresh takes the highest ranks under `(97 × position + 37 × step/2) mod 256`. Protected refresh adds 256 to each marked rank first. Plain computes the same mask for measurement, not priority. If any protected row exceeds capacity, both policies use a full call for the batch. This never happened here.
4. **Refresh only those positions** at zero-based steps 2, 4, …, 38. Gather their inputs, run both MLP projections on the smaller tensor and scatter the updates over the saved dense results. The rest are one step old. All other steps are dense, including the first two and the last. No model call or loop pass is skipped.

## Matched results

[16 prompts](prompts.json) × four seeds (211–214). Each seed gives one shared starting noise tensor for every prompt and method. The reference is the ordinary uncached CUDA graph. Lower errors and higher boundary F1 mean closer to that output, **not** better art.

| Policy | Median seconds / batch | MLP input vectors avoided / batch | Mean opacity XOR | Exact boundary F1 | RGB MAE | Raw MSE |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 1.6055 | 0 | 0 | 1 | 0 | 0 |
| Plain | 1.5487 | 321,024 | 3.0625 | .98281 | 1.621 | .005503 |
| Protected | 1.5438 | 321,024 | 1.78125 | .98990 | 1.095 | .003171 |

**How we judged it.** Measure each image separately, then average. XOR counts pixels that changed opacity. Boundary F1 is twice the exact overlap divided by the sum of both boundary sizes; a boundary pixel is opaque with a transparent neighbour among its eight in-bounds neighbours. RGB mean absolute error uses rounded bytes on shared foreground (all nonempty). MSE uses all four raw channels before clipping. The labelled sheets were inspected by eye, not scored for preference.

| Mean opacity disagreements by seed | [211](211.png) | [212](212.png) | [213](213.png) | [214](214.png) |
|---|---:|---:|---:|---:|
| Plain | 1.875 | 4.4375 | 4.375 | 1.5625 |
| Protected | 1.5 | 3.4375 | .875 | 1.3125 |

Mean disagreements fell at all four seeds, not on every image. Protection refreshed all 119,439 marked positions across images and steps. Plain hit 78,439 of 119,453. The totals differ because each method follows its own trajectory. [All cases](cases.json) · [Summary](summary.json)

**Timing.** Each median covers four synchronized 16-sprite solves including noise generation, Euler steps, selection and cache bookkeeping. It excludes loading, text encoding, graph setup, decoding and file writes. The dense run rotated through the three slots. Protected always preceded plain so plain could match its fallback schedule. Four timings on one card don't support ranking the sparse policies by their small difference. We didn't measure batch-one sampling speed with the cache or compare with a shorter solver at matched latency.

## What the smaller MLP saved

[Profile](profile.json), RTX 3090, PyTorch 2.15.0+cu132. Synchronized median milliseconds. Five warm measurements for each full model call mode. The other columns use CUDA graphs, seven groups of ten measurements, on the first encoder MLP's native float32 input. Operations were timed separately and aren't additive.

| Batch | Full call eager / graph | Dense MLP | Smaller MLP alone | Gather | Scatter | Sparse MLP incl. both | Selector once per step |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 27.529 / 12.264 | .0493 | .0457 | .0046 | .0035 | .0527 | .0395 |
| 16 | 46.355 / 39.451 | .4710 | .1904 | .0106 | .0074 | .2224 | .0449 |

Only batch 16 cleared the cost check: `12 × (dense − sparse including traffic) > selection`. The selector benchmark excludes the host overflow check and index-buffer writes; the sampler timings include them. A separate third-call probe (seed 210, same 16 prompts) gave 8.25 plain versus 5.625 protected opacity disagreements in the implied clean image. It isn't part of the final averages.

The [recorded graph shapes and replay order](manifest.json) show 4,096 versus 2,688 input vectors at each of 12 sites. Switching 19 of 40 calls saves `19 × 12 × 16 × 88 = 321,024` of 1,966,080 eligible vectors per batch. That's **16.33% of these MLP inputs**, not of the whole model or its running time.

## How to run

From the repository root after [installing](../../README.md#install) and adding [pytest](../../requirements-dev.txt):

```sh
python -m pytest -q research/sparse-mlp-refresh
```

The [CPU tests](test_sparse_mlp_refresh.py) check the selector, batch offsets, overflow fallback, pixel metrics and recorded work. They recompute the summary from the published cases and timings without weights.

To repeat the profile and sampling, use CUDA PyTorch on an otherwise idle device, DejaVu Sans Bold for the sheets, and new output directories:

```sh
p=research/sparse-mlp-refresh
python "$p/pilot.py" runs/refresh-raw
python "$p/refresh_report.py" runs/refresh-raw runs/refresh-report
```

The [driver](pilot.py) loads the public Guidance 40 and pinned Prism 60M weights on first use. Hardware and versions can change the timings, the cost check and individual pixels. If `proceed` in `profile.json` is false, the driver stops after the probe. The [report](refresh_report.py) expects a complete run with no fallback, as recorded here. It checks the noise and every chosen position against the saved masks and ranks before drawing the sheets. Raw arrays named in the manifest are generated by the driver, not included here.

## Sources

- **Adapted idea:** Chang Zou, Xuyang Liu, Ting Liu, Siteng Huang and Linfeng Zhang, [Accelerating Diffusion Transformers with Token-wise Feature Caching](https://arxiv.org/abs/2410.05317), sections 3.4–3.6. Periodic dense refresh and partial recomputation of token features. No external implementation was used.
- **Our code:** [lagged alpha mask](../causal-alpha-cache-diagnostics/causal_alpha_cache_diagnostics.py), [rotating rank, protected selection and per-pass cache](refresh.py), [model](../../model.py), [Torch backend](../../generate.py) and [weight loader](../../solstice_hub.py).
