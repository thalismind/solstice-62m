# Adaptive loop depth

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Where can Turbo skip five passes through its core while changing the sprite least? **In the last five sampling steps.** Across 64 paired draws, skipping there changed just one pixel of transparency in total. Skipping in the first five steps changed 3,782. Colours still changed even when the outline held.

**Stage: Inference.** Each schedule cuts the core from 60 passes to 55 without dropping any of the 20 model calls or 40 decoder passes. We measured work and agreement with full depth, not speed or visual quality.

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

## The code

- [`adaptive_loop_depth.py`](adaptive_loop_depth.py) supplies the window and counting hooks. It temporarily changes the core loop bound on a dedicated model and restores it when the draw ends. Don't share that model with concurrent draws. The sampler and model files are unchanged.
- [`temporal_loop_placement.py`](temporal_loop_placement.py) uses the same hooks for whole batches. The measured GPU run passed a per-call loop bound directly; this reproduction sets the same bound with the hook above and checks every block, not just stack entries. It saves `placement.csv` and `placement.png`.
- [`test_adaptive_loop_depth.py`](test_adaptive_loop_depth.py) checks the windows, the recorded trace, default parity and cleanup after an interrupted call on a small CPU model, plus batch handling, placement metrics and recorded pairings. No downloads. With the [test dependencies](../../requirements-dev.txt) installed:

```sh
python -m pytest research/adaptive-loop-depth/test_adaptive_loop_depth.py -q
```

## Sources

- **Used:** Solstice's [model](../../model.py) and [1.0 configuration](../../configs/d62-1224.json) for the repeated blocks, [generate.py](../../generate.py) for Prism, the Euler sampler and pixel conversion, and [benchmark.py](../../benchmark.py) for its prompt, guidance and seed. No benchmark timings were used.
- **Public weights:** [solstice_hub.py](../../solstice_hub.py) pins Turbo 20-step to revision `b9dc7667e1dbc1b17d115fed02fcd14d31e9f9f0`. The `prism-60m` alias in `generate.py` pins the encoder and its code to `6a290b0490f7b3dfd824d860019b177c57fa646a`.
- **Related, not used:** Dehghani, Gouws, Vinyals, Uszkoreit and Kaiser, [Universal Transformers](https://arxiv.org/abs/1807.03819). Recurrent computation and per-position halting, not this noise schedule.
- **Ours:** dropping the third core pass in a fixed noise window and checking the resulting block sequence.
