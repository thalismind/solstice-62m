# Adaptive loop depth

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Where can Turbo skip five passes through its core while changing the sprite least? **In the last five sampling steps.** Across 64 paired draws at batch 32, skipping there changed just one pixel of transparency in total. Skipping in the first five steps changed 3,782. Colours still changed even when the outline held.

**Stage: Inference.** Each schedule cuts the core from 60 passes to 55 without dropping any of the 20 model calls or 40 decoder passes. In a [warm timing comparison](#warm-integration-on-an-rtx-3090), skipping at the end saved 2.29–4.76% of solve time in confirmation. We measured agreement with full depth, not visual quality.

## Background

There are two kinds of repetition here. Euler calls the model once per step. Inside each call, the [model](../../model.py) runs the same eight core blocks three times at 8×8. A learned embedding tells the blocks which pass they're on. The four decoder blocks run twice at 16×16, with their own pass embeddings.

[Universal Transformers](https://arxiv.org/abs/1807.03819) also repeat computation and can learn when to stop at each position. That's related work. Here the window is fixed in advance and applies to the whole sprite.

## How it works

We varied the depth with the **noise level**, not with the subject or the model's answer. Inside the chosen window the model takes the first two core passes, with their usual embeddings, then goes straight to the decoder. Outside it the model takes all three. The decoder always takes both passes. Each window is a separate draw, not another cut on top of the previous one.

## Checking the pass counts on CPU

Solstice 62M 1.0 Turbo 20-step, Prism 60M, guidance 4, uniform Euler, 32×32 RGBA, batch 1. **One subject, one seed** for every row: `a red potion bottle`, seed 42. We encoded the prompt once and restarted from the same noise each time. The student takes guidance as an input, so there's no second call for an empty prompt.

| Setting | Skip the third pass when | Calls at reduced depth | Model calls | Core passes | Decoder passes | Check (1 subject, 1 seed) |
|---|---|---|---:|---:|---:|---|
| Full depth | Never | None | 20 | 60 | 40 | Block order and counts matched; output bit-identical to default |
| Q1, noisy end | `0.75 < t <= 1` | 1–5 | 20 | 55 | 40 | Block order and counts matched |
| Q2 | `0.50 < t <= 0.75` | 6–10 | 20 | 55 | 40 | Block order and counts matched |
| Q3 | `0.25 < t <= 0.50` | 11–15 | 20 | 55 | 40 | Block order and counts matched |
| Q4, clean end | `0 < t <= 0.25` | 16–20 | 20 | 55 | 40 | Block order and counts matched |

The model sees `t` go from 1 down to 0.05. The last step lands at zero without another call. Each window catches five calls, so the core makes `5 × 2 + 15 × 3 = 55` passes.

![Five red potion bottle sprites, in order from full depth through Q4](quarters.png)

*Left to right: full depth, Q1, Q2, Q3, Q4. These are the draws counted above, enlarged 4×. The bottle's outline changes at the lower right in Q1 and Q2. We didn't score the sprites by eye.*

### How we checked

- **Counts:** we recorded the time at each model call and the order in which the core and decoder blocks actually ran. We counted complete passes and checked the 20 calls against the five-call ranges above. All four windows matched. [Every call and its counts](passes.csv).
- **Default:** we also ran [the ordinary sampler](../../generate.py) without hooks and compared the bytes of its entire floating-point output with the instrumented full-depth draw, before converting to pixels. They matched. This check does **not** say the four shorter draws match the default.

## Temporal loop placement on GPU

We compared each quarter with full depth on [32 development prompts](placement_prompts.csv), **two seeds per prompt**. Same Turbo 20, guidance 4 and Euler grid as above, now in packs of 32 on an RTX 3090 (PyTorch 2.15.0, CUDA 13.2, eager bf16 autocast, Prism 60M fp32). Each comparison started with the exact noise, conditioning and full-depth reference from the first independent draw of [the noise search](../output-guided-noise-search), not a best-of selection. We ran Q1 to Q4 for the first pack and reversed the order for the second. Hooks counted entries into the first block of each stack: all eight solves matched the per-call counts above.

| Reduced depth at | Mean alpha changes (px) | Unchanged masks out of 64 (95% interval) | RGB MAE | Raw MSE |
|---|---:|---:|---:|---:|
| Q1, steps 1–5 | 59.094 | 3 (0–7) | 21.4245 | .12422141 |
| Q2, steps 6–10 | 13.547 | 10 (3–18) | 8.9187 | .03162024 |
| Q3, steps 11–15 | .719 | 43 (35–51) | 1.7511 | .00172248 |
| **Q4, steps 16–20** | **.016** | **63 (61–64)** | **.7931** | **.00008024** |

[All 256 comparisons](placement.csv). Each error is a mean over sprites, lower is closer. We counted pixels that switched between transparent and opaque out of 1,024. RGB is the mean absolute channel difference on pixels opaque in both sprites (0–255); every pair had some overlap. MSE compares all four raw output channels before clipping, including transparent regions. The intervals show how the unchanged counts vary when resampling prompts (10,000 percentile bootstrap samples, seed 42, keeping both draws together), not uncertainty on a new population.

![Fishing rod, bicycle and moss. Each row goes from full depth through Q1, Q2, Q3 and Q4.](placement.png)

*Full depth, Q1, Q2, Q3, Q4 at 5×. Seeds from top: 262144, 3014656, 1245184. The fishing rod's bobber moves to the other side in Q1. The second bicycle draw has the only Q4 mask change: one extra opaque pixel. On the moss shown here Q4 kept the mask but had higher RGB and raw error than Q3.*

Q4 had the lowest mean error on all three measures in both packs and in each of the eight prompt families. It wasn't always closest: the first flamingo also had higher RGB error in Q4 than Q3. Early changes have more steps in which to spread. We didn't judge prompt following or preference, and these reused development prompts can't establish generalization. Fewer core passes leave the encoder and decoder work intact; cached references and instrumented runs don't give a latency comparison.

## Warm integration on an RTX 3090

**Does Q4 save time, and what if we spend about the same time on fewer full-depth steps?** Q4 was faster than full-depth 20 (F20) in every block. It cost about as much as 19 full steps (F19). Q4 kept more of F20's alpha masks unchanged, but F19 was usually closer in colour where both sprites were opaque.

All four settings used the same Turbo 20 checkpoint, distilled guidance 4, uniform Euler and bf16 autocast. F19 and F18 each used their own grid from 1 to 0, not a truncated 20-step draw. Model calls / core passes / decoder passes per sprite: F20 **20/60/40**, Q4 **20/55/40**, F19 **19/57/38**, F18 **18/54/36**.

### Timing

**Milliseconds per batch**, not per sprite. The clock covered integration from resident noise and precomputed Prism 60M fp32 inputs to the raw endpoint, including solver updates and GPU synchronization. It excluded loading, encoding, noise generation, capture, image conversion, transfer to CPU and file output. Savings are `1 − Q4/F20`; the signed gap is `F19/Q4 − 1` (negative means F19 was cheaper).

| Phase | Execution | Batch | F20 | Q4 | F19 | F18 | Q4 savings | F19 gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Discovery | CUDA graphs | 1 | 244.876 | 233.154 | 232.560 | 220.424 | 4.79% | −0.26% |
| Discovery | CUDA graphs | 16 | 799.327 | 779.578 | 764.869 | 721.895 | 2.47% | −1.89% |
| Discovery | Eager | 1 | 529.053 | 502.692 | 499.083 | 477.335 | 4.98% | −0.72% |
| Discovery | Eager | 16 | 932.014 | 906.523 | 888.285 | 839.046 | 2.74% | −2.01% |
| Confirmation | CUDA graphs | 1 | 244.925 | 233.265 | 232.946 | 220.406 | 4.76% | −0.14% |
| Confirmation | CUDA graphs | 16 | 803.137 | 778.273 | 762.277 | 719.978 | 3.10% | −2.06% |
| Confirmation | Eager | 1 | 525.363 | 501.518 | 502.607 | 474.571 | 4.54% | +0.22% |
| Confirmation | Eager | 16 | 931.660 | 910.280 | 895.939 | 844.559 | 2.29% | −1.58% |

[All 256 synchronized timings](warm_times.csv). Each phase used two blocks on one resident model. We shuffled the four settings within each execution mode and batch size, then ran the whole block in reverse. Discovery used zero-based row 0 for batch 1 and rows 0–15 for batch 16 in the seed order below. Confirmation used row 48 and rows 48–63 with a fresh shuffle. Each cell excluded one warm solve, then timed five solves at batch 1 or three at batch 16. Each table entry is the median of the two block medians.

We chose the nearer of F19 and F18 by absolute time difference in discovery (ties to F19), separately for each mode and batch size. To count as a match the choice had to stay nearest in confirmation, within a preset **±2.5%** in each phase. Q4 couldn't be faster than F18 on the phase median. Both blocks had to show F18 faster than F19 faster than F20, and Q4 faster than F20. **F19 matched in all four comparisons.** F18 was cheaper but outside the margin. This isn't exact equality: in the two confirmation blocks at batch 16 with graphs, F19 was 2.84% and 1.26% cheaper than Q4.

Before timing we counted passes in eager mode, then removed the hooks. Graph replay exactly matched the raw eager output on all 16 timing probes. Four graphs sufficed (two batch sizes × two depths), with no new captures during timing. We observed no other active compute client. These short repeated measurements share one GPU and process (Python 3.12.3, PyTorch 2.15.0, CUDA 13.2, driver 595.112.13, Transformers 5.24.1). They don't measure cold starts, end-to-end speed, or performance on other hardware.

### Fidelity at comparable cost

We scored all 64 draws per setting and batch size **with CUDA graphs only**. These are the same 32 development prompts and two noise draws each as in placement, not a held-out test. Each batch size has its **own fresh F20 reference**. We used the same per-sprite metrics and paired prompt bootstrap as above. No empty outputs, missing overlaps or discarded draws.

| Batch | Setting | Unchanged masks out of 64 (95% interval) | Mean alpha changes (px) | RGB MAE | Raw MSE |
|---:|---|---:|---:|---:|---:|
| 1 | Q4 | 64 (64–64) | 0 | .8002 | .00005881 |
| 1 | F19 | 46 (37–54) | .71875 | .7666 | .00134192 |
| 1 | F18 | 38 (29–46) | 1.65625 | 1.3252 | .00309057 |
| 16 | Q4 | 64 (64–64) | 0 | .7958 | .00005801 |
| 16 | F19 | 53 (46–59) | .46875 | .6777 | .00099078 |
| 16 | F18 | 39 (30–48) | 1.796875 | 1.2465 | .00330303 |

[All 384 comparisons](warm_pairs.csv). F19 had lower shared RGB error than Q4 on 48/64 draws at each batch size. Q4's lower **mean** raw error doesn't mean it usually won: Q4 had lower MSE than F19 on 33/64 draws at batch 1 and 25/64 at batch 16. The batch sizes aren't independent samples. Resampling an all-unchanged set always gives 64; it doesn't guarantee unchanged masks on new prompts. None of these errors establishes visual preference or prompt following.

### Why 64 unchanged masks here but 63 above?

We checked the saved raw endpoints and decoded pixels, with matching noise and conditioning inputs. The one difference within the earlier batch-32 comparison was the second bicycle (seed `3014656`), pixel **x=24, y=9** counting from zero at top left. Raw alpha above zero is opaque.

| Execution | F20 alpha | Q4 alpha | Opaque pixels F20 → Q4 |
|---|---:|---:|---:|
| Eager, batch 32 | −.9842 | +.9685 | 407 → 408 |
| Graphs, batch 1 | +.9842 | +.9881 | 411 → 411 |
| Graphs, batch 16 | +.9764 | +.9764 | 411 → 411 |

The reference itself changed. At the smaller batch sizes that pixel was already opaque in F20, and Q4 matched the whole corresponding mask. Both the batch size and execution mode differ from placement. The saved comparisons don't isolate the cause; parity on the timing probes isn't a cross-batch check.

## How to run

From the repository root after [installing](../../README.md#install):

```sh
python research/adaptive-loop-depth/adaptive_loop_depth.py --out runs/adaptive-loop-depth
```

This CPU check uses the public weights, downloaded on first use. We used Python 3.14.3, PyTorch 2.15.0 and Transformers 5.24.1, eager CPU, four PyTorch threads and float32. No LoRA, reference image or palette changes. The script prints the totals and the parity result, writes `passes.csv` and `quarters.png`, and fails on a trace or parity mismatch. Parity is a comparison within one run, not a promise of identical pixels across systems.

For the placement comparison, the first command just summarizes the saved data. The second redraws **including the references** on CUDA. For zero-based pack `b` and prompt index `i` the seed is `(32*b + i + 1) << 16`.

```sh
python research/adaptive-loop-depth/temporal_loop_placement.py
python research/adaptive-loop-depth/temporal_loop_placement.py --out runs/placement
```

For the warm comparison, the first command reads the two CSVs only. The second runs the comparison on a dedicated bf16-capable CUDA GPU with `nvidia-smi` available. It writes new timing and fidelity CSVs in a fresh directory. It regenerates the noise on CUDA from the same seeds and encodes the 32 prompts together before timing, rather than loading saved tensors. Don't assume bit-identical results across systems.

```sh
python research/adaptive-loop-depth/adaptive_loop_warm.py
python research/adaptive-loop-depth/adaptive_loop_warm.py --out runs/adaptive-loop-warm
```

## The code

- [`adaptive_loop_depth.py`](adaptive_loop_depth.py) supplies the window and counting hooks. It temporarily changes the core loop bound on a dedicated model and restores it when the draw ends. Don't share that model with concurrent draws. The sampler and model files are unchanged.
- [`temporal_loop_placement.py`](temporal_loop_placement.py) uses the same hooks for whole batches. The measured GPU run passed a per-call loop bound directly; this reproduction sets the same bound with the hook above and checks every block, not just stack entries. It saves `placement.csv` and `placement.png`.
- [`adaptive_loop_warm.py`](adaptive_loop_warm.py) uses the public Torch backend, Euler integrator and synchronized timer. The measured implementation passed a per-call depth and keyed graphs by depth as well as shape. This reproduction sets the same loop bound on a dedicated model and keeps separate graph caches per depth. It checks for other compute processes between blocks, not continuously; run on an idle card.
- [`test_adaptive_loop_depth.py`](test_adaptive_loop_depth.py) checks the windows, the recorded trace, default parity and cleanup after an interrupted call on a small CPU model, plus batch handling, placement metrics, recorded pairings, depth routing and timing matches. No downloads. With the [test dependencies](../../requirements-dev.txt) installed:

```sh
python -m pytest research/adaptive-loop-depth/test_adaptive_loop_depth.py -q
```

## Sources

- **Used:** Solstice's [model](../../model.py) and [1.0 configuration](../../configs/d62-1224.json) for the repeated blocks, [generate.py](../../generate.py) for Prism, the Euler sampler and pixel conversion, and [benchmark.py](../../benchmark.py) for its prompt, guidance, seed and `time_runs` timer. The warm timings are specific to this comparison.
- **Public weights:** [solstice_hub.py](../../solstice_hub.py) pins Turbo 20-step to revision `b9dc7667e1dbc1b17d115fed02fcd14d31e9f9f0`. The `prism-60m` alias in `generate.py` pins the encoder and its code to `6a290b0490f7b3dfd824d860019b177c57fa646a`.
- **Related, not used:** Dehghani, Gouws, Vinyals, Uszkoreit and Kaiser, [Universal Transformers](https://arxiv.org/abs/1807.03819). Recurrent computation and per-position halting, not this noise schedule.
- **Ours:** dropping the third core pass in a fixed noise window and checking the resulting block sequence.
