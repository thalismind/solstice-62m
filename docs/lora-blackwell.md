# LoRA performance on the RTX PRO 5000 Blackwell

Measured on one 48 GB card with PyTorch 2.15.0+cu132 and Triton 3.9.0. The workload used the d62-1224 teacher, rank 16, batch 16, BF16 autocast, all blocks and attention + MLP adapters. All flags are opt-in. See [training options](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/FAST_LORA.md) for compatibility and benchmark instructions.

**Best steady-state result** was 26.69 ms/step (599.5 sprites/s), 15.9 times eager. Before `--share-kv`, `--ab-split` and `--ab-shadow`, the complete trainer sustained 29.12 ms/step (549.5 sprites/s) and took 201.6 seconds from launch to exit. For a fresh 1,000-step process with a warm cache, manual graph replay finished fastest at 90.1 seconds, followed by `--compile blocks` at 103.7 seconds.

## Presets

For sustained throughput on rank-16 BF16 ordinary batches, including prior mixing, add the following flags to the trainer.

```bash
--compile reduce-overhead --fast-bf16 --fuse-ab --triton-train all \
    --ab-tiles --ab-split --ab-shadow --trim-prompt --sparse-sc --prefetch-sc --share-kv
```

- **Validation frequency**. For long runs, aim for at most one validation per minute of training. At 1,000 sustained steps/min, use `--eval-every 1000` or higher. For this compiled preset, [use 2,500 steps](#choosing-a-validation-interval) with a validation split.
- **Dense training**. Omit `--sparse-sc --prefetch-sc` to avoid compiling two extra inference shapes. The full gradient pass always uses the original batch.
- **Long prompts**. Omit `--trim-prompt` if any caption fills all 64 positions. This option keeps every unmasked token.
- **Other ranks**. Omit `--ab-tiles`, `--ab-split` and `--ab-shadow`. Fused A/B also supports ranks 8 and 32.
- **Shorter startup**. Replace `reduce-overhead` with `blocks`. This suits most LoRAs, up to tens of thousands of steps. See [startup time](#startup-time).
- **Short runs**. Use `--train-graph --fast-bf16 --fast-prompt --triton-train all --fuse-ab`. This had the shortest measured total time for 1,000 steps. Keep sparse self-conditioning off for fixed-shape replay.

## Training step comparison

The paired benchmark used 144 forest-mimic sprites with cached T5Gemma embeddings, four held out, seed 42, 10 warmup and 100 timed optimizer steps. Time includes batch preparation, forward, backward, clipping and AdamW. Validation Δ is the signed percentage change in held-out loss against the matched eager run. Positive values mean higher loss. Each row is one measurement. Small differences can reflect machine load.

Seconds/LoRA estimates 1,000 optimizer steps at steady state. This gives the same number in seconds as one step takes in milliseconds. See [complete trainer runs](#complete-trainer-runs) for measured wall time including startup, compilation, evaluation and saving. The rows after reduce-overhead are cumulative.

| Configuration | ms/step | Seconds/LoRA | Validation Δ |
|---|---:|---:|---:|
| Eager | 425.43 | 425.43 | 0.000% |
| Reduce-overhead | 43.69 | 43.69 | +0.038% |
| + Fused A/B | 38.64 | 38.64 | +0.037% |
| + Q/K fusion | 37.49 | 37.49 | +0.006% |
| + BF16 pre-casting | 36.19 | 36.19 | +0.066% |
| + Modulated RMSNorm and SwiGLU fusions | 34.01 | 34.01 | +0.090% |
| + Tuned A/B tiles | 31.06 | 31.06 | +0.034% |
| + Trim masked prompt padding | 30.69 | 30.69 | +0.043% |
| + Bucketed sparse self-conditioning | 31.69 | 31.69 | +0.036% |
| + Prefetch self-conditioning selections | 28.70 | 28.70 | +0.084% |
| + Shared K/V | 27.94 | 27.94 | -0.023% |
| + Split projections | 27.37 | 27.37 | not measured alone |
| + BF16 factor copy | **26.69** | **26.69** | -0.017% |

The last three rows come from a later session. Their times are medians of eight 50-step blocks, with the three modes alternating in one process (`bench_share_kv.py`). Their validation changes come from separate 60-step runs against eager, which measured 412 to 418 ms/step then. An earlier alternating run measured 28.59 without and 27.67 ms/step with shared K/V. Two complete 1,000-step runs on the same data ended at validation 0.106313 with `--share-kv` and 0.106287 without it. The split and the factor copy were validated in the 1,000-step `--compile blocks` runs [below](#startup-time).

Use `--sparse-sc` and `--prefetch-sc` together for this workload. Waiting for row indices each step took the dense preset from 30.69 to 31.69 ms/step. Resolving them in windows of 50 brought the mean down to 28.70 ms/step.

With prefetching, throughput rose 52.2% over plain reduce-overhead and 18.5% over the prior 34.01 ms preset. The fastest mode had first-gradient cosine 0.999886, relative gradient error 1.59% and relative adapter-update difference 1.28% against eager. The prompt mask allowed trimming 64 positions to 24 in this fixture and to 36 in the complete trainer. The 30.69 ms trial shared one GPU sampling interval with another process during setup. The fastest trial and the recommended 1,000-step run had no competing training kernels in their timed windows.

### Additional comparisons

| Configuration | ms/step | Seconds/LoRA | Validation Δ |
|---|---:|---:|---:|
| Manual graph | 87.50 | 87.50 | -0.004% |
| Manual graph + all three block fusions | 55.92 | 55.92 | +0.049% |
| Above + pre-casting and prompt reuse | 52.28 | 52.28 | +0.040% |
| Above + fused A/B | 46.71 | 46.71 | -0.023% |
| Reduce-overhead + Q/K | 42.90 | 42.90 | -0.005% |
| Reduce-overhead + pre-casting | 42.50 | 42.50 | +0.072% |
| Reduce-overhead + A/B + pre-casting | 37.12 | 37.12 | +0.064% |
| Reduce-overhead + A/B + all three block fusions | 35.31 | 35.31 | +0.052% |

All listed modes passed the gradient and adapter-update gates. The largest relative per-step training loss difference from eager was 0.224% across the listed modes and 0.143% for the fastest mode. With manual replay, adding A/B fusion reduced profiled GPU kernels from 13,215 to 8,357 per step. Generated Inductor code also contained the fused projection and Q/K kernels.

## Complete trainer runs

The CLI used FP8 text encoding, the same 144 sprites with a 10% validation split, a fixed folder of 400 teacher-generated prior sprites, 50% prior sampling, seed 42 and validation plus checkpointing every 250 steps. Wall time includes Python startup, loading, encoding and saving. Steady-state time is the median of 50-step intervals excluding startup and validation. The cache was populated before each fresh process.

| Configuration | Steady ms/step | Measured 1,000 steps | Final validation loss |
|---|---:|---:|---:|
| Reduce-overhead | 44.19 | 116.3 s | 0.105861 |
| Reduce-overhead + A/B + Q/K + pre-casting | 36.55 | 191.9 s | 0.105882 |
| Compiled preset through prefetching | **29.12** | 201.6 s | 0.105900 |
| Manual graph + all three block fusions + A/B + pre-casting + prompt reuse | 47.03 | **90.1 s** | 0.105850 |

The earlier compiled A/B + Q/K repeat spent 116.6 seconds in the first 50 training steps including graph setup. Maximum relative per-step loss difference versus plain reduce-overhead was 0.255%. The manual graph run differed by at most 0.311%. In the first comparison sheet, 0.26% of pixels for the compiled A/B + Q/K adapter and 0.39% for the manual graph adapter changed by more than eight levels in any channel against the compiled baseline.

### Startup time

Compiling dominates a short run. These 100-step runs of the full preset report the time to finish step 50 and the mean of the last 50 steps. They ran under a profiler, partly alongside other jobs. The first two rows include the check on your data, about 7 seconds with empty caches and 1 second with filled ones. The last row does not.

| Configuration | Step 50, empty caches | Step 50, filled caches | ms/step |
|---|---:|---:|---:|
| Reduce-overhead | 413 s | 138 s | 26.9 |
| + Remembered kernel analysis | 331 s | not measured | 26.9 |
| `--compile blocks`, with the same analysis cache | 127 s | 36 s | 28.4 |

Complete 1,000-step runs with `--compile blocks`, compared with a whole-model run on the same data and seed. The prior sprites differ from the table above, so do not compare validation between the two.

| Configuration | Steady ms/step | Launch to exit | Final validation | Largest loss difference |
|---|---:|---:|---:|---:|
| Reduce-overhead through prefetching | 29.03 | not recorded (410 s in the training loop) | 0.106287 | reference |
| Blocks, empty caches | 40.01 (shared card) | 238.0 s | 0.106255 | 0.35% |
| Blocks, filled caches | 28.31 | 103.7 s | 0.106252 | 0.25% |

The reference started with empty caches and predates the kernel analysis cache. A new prompt width or batch size changes the compiled shapes, so expect a partly empty cache with a new dataset. From these figures, whole-model compilation catches up with blocks after roughly 70,000 steps with filled caches.

### Effective steps per minute

The compiled preset through prefetching should exceed **1,000 steps/min at about 10,600 steps** with a warm disk cache and `--eval-every 250`. The first scheduled checkpoint above that rate is step 10,750. Effective throughput counts all time from launch to exit, including graph setup, validation and saving.

| Steps per LoRA | Wall time | Effective steps/min |
|---:|---:|---:|
| 1,000 (measured) | 3m 22s | 298 |
| 2,000 | 4m 07s | 486 |
| 5,000 | 6m 23s | 784 |
| 10,000 | 10m 09s | 985 |
| 10,500 | 10m 32s | 997 |
| **10,750** | **10m 43s** | **1,003** |
| 11,000 | 10m 54s | 1,009 |
| 15,000 | 13m 56s | 1,077 |
| 20,000 | 17m 42s | 1,130 |
| 50,000 | 40m 20s | 1,240 |

Only the 1,000-step process was timed. Longer rows assume the same data, settings and GPU availability. Each is a single run. Starting a new process for each LoRA incurs the fixed cost again.

The model uses the trainer's 29.12 ms/step and about 4.04 seconds per validation and checkpoint, estimated from the extra time in the 50-step windows containing validation. Subtracting 1,000 steps and four such events from the measured 201.6 seconds leaves 156.32 seconds of fixed overhead, including the initial evaluation.

```text
wall_seconds ≈ 156.32 + 0.02912 × steps + 4.04 × floor(steps / eval_interval)
effective_steps_per_minute = 60 × steps / wall_seconds
```

### Choosing a validation interval

For throughput, leave at least a minute of training between validation passes. Set `--eval-every` to at least `ceil(60000 / steady_ms_per_step)`. Use the sustained training speed because process startup only affects the first interval. The trainer schedules checks by step count, so wall-clock spacing can vary.

At 29.12 ms/step the trainer completes about 2,060 steps per minute, so the minimum interval is 2,061 steps. **Use `--eval-every 2500` for long runs on this Blackwell preset.** That gives 72.8 seconds of training per check and lands on the last step of both 5,000- and 20,000-step runs. The 250-step interval above was chosen for frequent loss comparisons.

| Validation interval | Training time between checks | Validation and saving share | Long-run steps/min | First checkpoint above 1,000 steps/min |
|---|---:|---:|---:|---:|
| 250 steps | 7.3 s | 35.7% | 1,325 | 10,750 |
| 1,000 steps | 29.1 s | 12.2% | 1,809 | 6,000 |
| 2,500 steps | 72.8 s | 5.3% | 1,952 | 7,500 |

These projections use 4.04 seconds per check. The percentage is the share of each training and validation cycle spent evaluating and saving, excluding fixed overhead. At 20,000 steps, moving from 250 to 2,500 cuts the projected wall time from 17m 42s to 12m 51s. The average cost per step puts the 1,000 steps/min crossover near 5,800 steps for checks every 1,000 steps and 5,300 for checks every 2,500. More widely spaced checkpoints can record that crossover later.

Fewer checks mean fewer candidate checkpoints and slower early stopping because `--patience` counts evaluations. For a shorter run, set the interval to the run length if you need a final validation score. The trainer evaluates the initial model separately and only schedules later evaluations at multiples of the interval.

### Second-pass checks

The recommended preset took 134.2 seconds for its first 50 steps including graph setup. The 16 steady-state windows averaged 29.17 ms/step, with a median of 29.12 and a range of 29.01–29.53. Splitting rare selections above 12 rows into two calls to the 8-row graph avoided a third compilation mid-run.

| Validation step | Reduce-overhead | Recommended preset | Repeat |
|---:|---:|---:|---:|
| 0 | 0.134212 | 0.134212 | 0.134212 |
| 250 | 0.115965 | 0.115959 | 0.115969 |
| 500 | 0.109037 | 0.109040 | 0.109049 |
| 750 | 0.107234 | 0.107246 | 0.107236 |
| 1,000 | 0.105861 | 0.105900 | 0.105878 |

Across these two runs the largest relative per-step loss difference against reduce-overhead was 0.250% and the largest relative validation difference was 0.037%. The repeat overlapped GPU tests and is included for numerical checks only. The saved adapters’ effective weight changes (all B × A products concatenated) differed by 1.18% and 1.25% in relative L2 norm from the compiled baseline. Cosine similarities were 0.999931 and 0.999922.

On four prompts with two fixed seeds, 0.21% and 0.16% of pixels changed by more than eight levels in any RGBA channel compared with the baseline. These checks cover one dataset and one training seed. They cannot establish identical convergence on other tasks.
