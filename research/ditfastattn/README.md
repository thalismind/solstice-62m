# DiTFastAttn for 32×32 sprites

*Inference · [Solstice 62M](../../README.md) · [Research](../README.md)*

**What can we save by sharing self-attention?** Reusing whole self-attention outputs across adjacent steps cut measured sampler time by 18%. Sharing across guidance branches cut it by 16%. Both changed the drawings. Local windows with a cached correction stayed closer to the unmodified drawings on average but took slightly longer than dense attention.

![At seed 172 all four rows give the red umbrella a red grip instead of blue. Sharing across guidance branches also loses the yellow lid on the green teapot.](172-binding.png)

*Seed 172. All four rows give the red umbrella a red grip instead of blue. Look at the fourth column: only ASC loses the yellow lid on the green teapot.*

## How it works

Zhihang Yuan, Hanling Zhang, Pu Lu and colleagues, [DiTFastAttn: Attention Compression for Diffusion Transformer Models](https://arxiv.org/pdf/2406.08552v2), §§3.2–3.5, Eqs. 1–2. We wrote [our own implementation](attention.py) from the paper and tested the three ideas separately, without the greedy layer selection or combinations. These are aggressive fixed schedules, **not** a reproduction of the paper’s compression plan.

**Related, not tested here:** Selvaraju and others, [FORA](https://arxiv.org/abs/2407.01425), reuse attention and MLP outputs across steps. Zhao and others, [Pyramid Attention Broadcast](https://arxiv.org/abs/2408.12588), reuse attention outputs for longer or shorter depending on the kind of attention. Lv and others, [FasterCache](https://arxiv.org/abs/2410.19355), also reuse features between the two guidance branches.

- **AST, across timesteps:** evaluate self-attention on even steps, reuse its projected output on the next odd step. Count from zero. Keep each branch, block and tied loop pass separate.
- **ASC, across CFG:** on paired steps, use the conditional self-attention output in the corresponding unconditional block. Still evaluate both branches. The first two steps have no unconditional branch.
- **WA-RS, windows with residual sharing:** at each even step compute full and local attention, save their difference, then add it to fresh local attention on the following step. We use non-overlapping runs of 64 raster tokens after global rotary encoding, not a dense mask. The 8×8 bottleneck already fits one window and stays dense. The projection has no bias, so we can subtract and add after projection, subject to rounding.

Caches start empty on each draw. Cross-attention, MLPs, native self-conditioning and CFG stay intact. An AST or ASC cache hit bypasses QKV projection, normalization, rotary position encoding, scaled dot-product attention (SDPA) and output projection. It does not skip a generator call. WA-RS still computes fresh queries, keys, values and local attention on each step outside the core.

## Where did the time go?

We first measured whole forward calls at batch 16 with fixed noise, `t=.5` and zero self-conditioning. Replacing self-attention SDPA and the reshape before projection with their **already computed exact output** reduced median elapsed time from 45.73 to 44.13 ms. Replacing the entire self-attention module reduced it to 29.88 ms. Five measurements after warmup, rotating order. All outputs matched exactly. These probes leave out refresh costs and describe an opportunity, not an achievable speedup. The bigger saving includes projections, normalization and position encoding. It cannot be attributed to the attention kernel alone.

A dispatch trace exposed only the composite SDPA operator. Before rendering, a separate native forward under the Torch profiler confirmed 38 flash and 38 efficient attention operations across the whole model, including cross-attention. We reused the first timings. [Timing data, dispatch and entry counts](timing.json).

## Actual sampling

Solstice 62M 1.0 Regular, classifier-free guidance (CFG) 4, uniform Euler 8, Prism 60M fp32, eager bf16 autocast (PyTorch 2.15.0, CUDA 13.2, RTX 3090). [Sixteen prompts and two shared seeds](inputs.json); all four methods start from identical noise per seed. Eight conditional and six unconditional calls per batch, 224 row evaluations. The solver reaches zero with no evaluation there and keeps the model’s .05 velocity denominator floor. Counting each loop pass separately, that’s 38 self-attention calls per dense forward, or 532 places to compute or reuse attention per batch.

| Method | Full / local self-attention calls per batch | Seconds at 171 | Seconds at 172 | Mean seconds |
|---|---:|---:|---:|---:|
| Dense | 532 / 0 | .653 | .645 | .649 |
| AST | 266 / 0 | .530 | .532 | .531 |
| ASC | 304 / 0 | .548 | .548 | .548 |
| WA-RS | 434 / 196 | .664 | .664 | .664 |

Synchronized sampler time includes cloning the initial tensor, integration, instrumentation, retaining references to computed features and cache management. It excludes noise creation, text encoding, the separate diagnostic calculations, decoding and writes. Cached hits do not record fresh features. We reversed order on the second seed. This is a small instrumented comparison, not a production throughput estimate or a CUDA graph benchmark.

## Redundancy is not the same as speed

On the two **dense** paths only, we compared each possible reuse to the fresh projected output. For each row we flattened the tokens and channels, then averaged relative L2 (`||estimate−fresh||₂ / ||fresh||₂`) and cosine across rows and site visits. These adjacent comparisons include more positions than the even/odd implementation actually skips.

| Estimate | Site pairs | Relative L2 ↓ | Cosine ↑ |
|---|---:|---:|---:|
| Previous step, same branch | 912 | .406 | .894 |
| Conditional in place of unconditional | 456 | .559 | .836 |
| Local window only, excluding core | 336 | .547 | .864 |
| Local plus previous global correction, excluding core | 336 | .256 | .961 |

[Per-step, module, loop and branch data](drift.csv). Across branches the pixel blocks had .138 relative error but the core had .677. Across time, mean relative error was .712 on the first transition and .232 from step 5 to 6. A high average cosine does not make every site interchangeable. The correction helped on the window diagnostic, but the extra window work cost real time.

## What changed in the drawings?

[Per-sprite data](metrics.csv). Over 32 drawings per method, compare unclipped RGBA MSE, changed mask pixels and mean absolute 8-bit RGB differences on common foreground against dense, not ground truth. No blanks.

| Method | MSE | Mask XOR | RGB MAE | Clear colour bindings, 16 cases [95% Wilson] |
|---|---:|---:|---:|---:|
| Dense | 0 | 0 | 0 | 13 [57–93%] |
| AST | .06005 | 31.16 | 17.45 | 14 [64–97%] |
| ASC | .05625 | 27.00 | 16.95 | 12 [51–90%] |
| WA-RS | .05088 | 25.88 | 13.29 | 13 [57–93%] |

One AI reader inspected all four sheets with the rows shuffled and method names hidden. Only the first eight prompts per seed were scored for colour binding. The remaining eight were inspected for structure without assigning scores. [Marks](binding.csv) require a clear object with both requested part colours. One distinct red sail counted; a narrow green rim on a mostly yellow lid did not. At 171 AST produced the clearest green lid on the yellow pot. At 172 ASC made the green pot’s lid green too. The scissors were hard to read across all methods at 172. Prompts and seeds were familiar; repeated subjects and shared noise make the intervals descriptive only. A single extra confirmed binding does not establish better quality. No consistent visual winner or default change.

| Seed | Colour bindings | Structure |
|---|---|---|
| 171 | [sheet](171-binding.png) | [sheet](171-structure.png) |
| 172 | [sheet](172-binding.png) | [sheet](172-structure.png) |

## Limits and reproduction

These are two seeds on one short Euler schedule and one GPU. Neither the timing nor the visual check tells us how the paper’s layer selection would behave, or how much work would be saved with a compiled sampler.

From the repository root after [installing](../../README.md#install), check the saved [results](ditfastattn_results.py) with the standard library or run the [CPU tests](test_ditfastattn.py) with PyTorch and pytest. Neither needs weights.

```sh
python research/ditfastattn/ditfastattn_results.py
python -m pytest -q research/ditfastattn
```

For fresh draws use one visible CUDA device, a local copy of [Regular](../../README.md#models) (SHA-256 `cef2731f5db023e5be5b1e8d8e72ba494abaa4b709bbb14e1bee16dc442514ef`) and cached Prism 60M revision `6a290b0490f7b3dfd824d860019b177c57fa646a`. The [pilot](pilot.py) calls the public [Torch sampler](../../generate.py) with an adapter on the [model](../../model.py). It checks the initial noise hashes and stops if they differ. Timings and pixels can vary across systems.

```sh
page="$PWD/research/ditfastattn"
weights="$PWD/pytorch/d62-1224/teacher.safetensors"
export HF_HUB_OFFLINE=1
mkdir -p runs/ditfastattn && cd runs/ditfastattn
python "$page/pilot.py" "$weights"
profile="$PWD/results/profile.json"
```

If the first pass produced draws, go straight to verification. If bypassing the module did not lower median time, stop. **Only if bypass was faster but dispatch showed just the composite operator**, as here, confirm native fused operations in a fresh directory without repeating the timing probe:

```sh
mkdir replay && cd replay
python "$page/pilot.py" "$weights" --confirm "$profile"
```

If the profiler cannot confirm fused attention, the pilot stops without drawing. Otherwise, from the directory containing the completed `results/`:

```sh
python "$page/verify.py" results "$profile" report
python "$page/ditfastattn_results.py" report
```

[Verification](verify.py) checks the noise and decoded pixels, then rebuilds the tables and labelled and shuffled sheets (Pillow and DejaVu Sans regular and bold). The raw tensors are not bundled. The original reader’s marks apply only to the original sheets, so the fresh report omits those scores.
