# Adaptive loop depth

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can Turbo do less work inside the model without dropping any of its 20 sampling steps? **Yes. Skipping the last pass through the core for one quarter of the draw cut the count from 60 to 55.** The model still ran 20 times and the decoder still made 40 passes. With no skip, the result matched the ordinary sampler bit for bit.

**Stage: Inference.** We changed how often the core runs during sampling, not the weights. These are counts, not timings. We don't know whether this makes a draw faster or what it costs in sprite quality.

## Background

There are two kinds of repetition here. Euler calls the model once per step. Inside each call, the [model](../../model.py) runs the same eight core blocks three times at 8×8. A learned embedding tells the blocks which pass they're on. The four decoder blocks run twice at 16×16, with their own pass embeddings.

[Universal Transformers](https://arxiv.org/abs/1807.03819) also repeat computation and can learn when to stop at each position. That's related work. Here the window is fixed in advance and applies to the whole sprite.

## How it works

We varied the depth with the **noise level**, not with the subject or the model's answer. Inside the chosen window the model takes the first two core passes, with their usual embeddings, then goes straight to the decoder. Outside it the model takes all three. The decoder always takes both passes. Each window is a separate draw, not another cut on top of the previous one.

## Results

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

## Limits

These are exact execution counts for one input, not estimated success rates, so confidence intervals don't apply. Five fewer passes through the core don't remove the work of the encoder or decoder. We didn't measure latency, test a GPU or judge sprite quality. The counts can't tell us which quarter, if any, is worth skipping.

## How to run

From the repository root after [installing](../../README.md#install):

```sh
python research/adaptive-loop-depth/adaptive_loop_depth.py --out runs/adaptive-loop-depth
```

The script uses the public weights, downloaded on first use. We used Python 3.14.3, PyTorch 2.15.0 and Transformers 5.24.1, eager CPU, four PyTorch threads and float32. No LoRA, reference image or palette changes. The script prints the totals and the parity result, writes `passes.csv` and `quarters.png`, and fails on a trace or parity mismatch. Parity is a comparison within one run, not a promise of identical pixels across systems.

## The code

- [`adaptive_loop_depth.py`](adaptive_loop_depth.py) supplies the window and counting hooks. It temporarily changes the core loop bound on a dedicated model and restores it when the draw ends. Don't share that model with concurrent draws. The sampler and model files are unchanged.
- [`test_adaptive_loop_depth.py`](test_adaptive_loop_depth.py) checks the windows, the recorded trace, default parity and cleanup after an interrupted call on a small CPU model. No downloads. With the [test dependencies](../../requirements-dev.txt) installed:

```sh
python -m pytest research/adaptive-loop-depth/test_adaptive_loop_depth.py -q
```

## Sources

- **Used:** Solstice's [model](../../model.py) and [1.0 configuration](../../configs/d62-1224.json) for the repeated blocks, [generate.py](../../generate.py) for Prism, the Euler sampler and pixel conversion, and [benchmark.py](../../benchmark.py) for its prompt, guidance and seed. No benchmark timings were used.
- **Public weights:** [solstice_hub.py](../../solstice_hub.py) pins Turbo 20-step to revision `b9dc7667e1dbc1b17d115fed02fcd14d31e9f9f0`. The `prism-60m` alias in `generate.py` pins the encoder and its code to `6a290b0490f7b3dfd824d860019b177c57fa646a`.
- **Related, not used:** Dehghani, Gouws, Vinyals, Uszkoreit and Kaiser, [Universal Transformers](https://arxiv.org/abs/1807.03819). Recurrent computation and per-position halting, not this noise schedule.
- **Ours:** dropping the third core pass in a fixed noise window and checking the resulting block sequence.
