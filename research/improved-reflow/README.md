# Improved Reflow

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can the distillation trainer pair the teacher's starting noise with its final sprite instead of matching a few teacher steps at a time?

**Yes, in a toy CPU test.** The trainer built the expected pairs. Within the run, `gate` reproduced the final evaluation exactly. After an interruption, the student finished with the same moving-average weights as in uninterrupted training. We didn't test sprite quality. This is an experimental [patch](improved-reflow.patch) for [distill.py](../../distill.py), not an option in the stock trainer, `generate.py` or the ComfyUI nodes.

**Supplement:** [Paired evaluation from saved arrays](paired-evaluation.md) checks batch matching, blind sheet replay and ballot decoding on CPU fixtures.

**Supplement:** [Original-image Reflow](original-image-reflow.md) checks what changes when the teacher supplies the noise instead of the image. CPU equations only.

**See also:** [Conditional minibatch OT](../conditional-minibatch-ot) checks another way to pair noise and sprites, by distance, and why it can give a prompt the wrong noise.

**See also:** [Flow map matching](../flow-map-matching) checks jumps between any two noise levels, and what a round trip can notice.

## Background

An ordinary Solstice distillation round starts between a training sprite and fresh noise. It asks the teacher how far to move over **one student step**. Reflow asks a different question: where would this very noise end up after **all the teacher's steps**? The straight line between the two supplies the target. The teacher needn't have followed that line.

[Lee, Lin and Fanti](https://arxiv.org/abs/2405.20320) give more weight to both ends of that line by sampling there more often. We adapted the time distribution and pseudo-Huber loss from **Table 1, configuration D**. The paper's later LPIPS-Huber variants use a perceptual comparison. We don't use LPIPS or multiply the Huber term by `1 − t`.

## How it works

1. Draw Gaussian noise `z`, a prompt and a guidance scale `w` between 1 and 7. Run the frozen, guidance-distilled teacher from time 1 to 0. Keep its raw 32×32 RGBA output `x`, without clipping or converting it to a PNG. The data supplies prompts and splits, not the target pixels.
2. Give the student the same prompt and `w` at a continuous time `t`. Its input is `(1 − t)x + tz` and its velocity target is `z − x`. The sign follows Solstice's clock: sampling runs **backwards** from 1 to 0. Drawing fresh noise here would break the pair.
3. Weight the squared velocity errors using [the channel weights](../../solstice_data.py) of **the teacher endpoint**. Transparent RGB counts less, the silhouette counts more, and alpha counts everywhere. Sum the weighted errors for one sprite to get `s`. With `d = 4 × 32 × 32` and `c = 0.00054 d`, the loss is `(sqrt(s + c²) − c) / d`. Average over sprites, not separate Huber penalties per pixel.

**What differs from D.** We make the pairs online with a guided Solstice teacher, not a saved set of EDM pairs. We keep Solstice's model, initialization from the teacher by default, optimizers and RGBA weighting. Its clean-image prediction still converts to velocity with a denominator floored at 0.05. This isn't a replication of the paper's training run.

### Settings in the patch

| `distill.py round` option | Meaning |
|---|---|
| `--improved-reflow` | Use a Guidance or Turbo teacher with a positive sampling step count. Each training **and evaluation** pair costs a full solve at that count. `--student-steps` records the student's sampling count, not a training grid. No halving requirement. |
| `--target-solver` | `euler` by default, or `heun` with Euler on the last step. Both use a uniform teacher grid. |
| `--reflow-time` | `u` by default: sample a density proportional to `exp(4t)` by inverse CDF, pool the draws with their reflections `1 − t`, shuffle and take a batch. `uniform` skips the exponential transform. Both rescale to `[0.00001, 0.99999]`. This changes where the **student** is queried, not the teacher grid. |
| `--reflow-loss` | `huber` by default, or weighted `mse` (`s / d`). Both use the endpoint weights. |

## Results

**Seven focused CPU checks passed.** The [fixture](../../tests/test_distill.py) makes rectangles, a toy text encoder and a tiny model. No released weights, real training data or visual judging: **zero visual subjects and zero visual seeds**. These are software checks, not success rates with confidence intervals.

The end-to-end checks used a synthetic three-step guided teacher, a one-step student, seed 0, two optimizer updates, batch 8 split into two micro-batches, and evaluation batches of 4. Unless noted: Euler, U-shaped time and pseudo-Huber. The one-step setting is deliberate: three to one isn't a halving round.

| Check | Inputs and settings | How judged and result |
|---|---|---|
| Time and loss | 40,000 draws per distribution, seed 7; three synthetic residuals | Mass in each outer tenth agreed with the expected distribution within 0.005. The loss matched the formula, with finite gradients and zero gradient at zero error. |
| Pair, Euler | Two inputs, teacher velocity `t × w`, two steps, `w = 1, 5` | Calls at 1 and 0.5 gave displacement `0.75w`. Endpoint, target and interpolation matched the calculation. |
| Pair, Heun | Same inputs, last step Euler | Calls at 1, 0.5 and 0.5 gave `0.625w`. Both solvers preserved the initial noise and conditioning and ran without teacher gradients. |
| Training, evaluation and `gate` | Two batches per split, evaluation seed 1234; also weighted MSE training | No training-pixel batch lookup. Switching loss changed the training loss but not the initial validation MSE. `gate` matched the final evaluation means and time-bin lists exactly on both splits. |
| Resume | Interrupt after update 1 | Changing evaluation batch size, time distribution or loss separately was refused. Unchanged resume gave evaluations 0, 1, 2 and matched all **136** final exponential moving average (EMA) tensors by name, shape, dtype and bytes. |
| `--pick clean` | Two held-out toy prompts, one seed (900), uniform time, Heun | The default reference used all three teacher steps, not twice the student's one. The saved best and offline pick agreed (step 1 in the recorded run). This checks the picker, not visual quality. |
| Arguments | Incompatible flags and teacher types | Rejected a Regular teacher, extra palette or outline terms and explicit `--target-substeps 2` in either order. An ordinary round still defaults to two substeps. |

### What the loss numbers mean

Evaluation measures **unweighted mean squared velocity error on matched pairs**, even when training uses weighted pseudo-Huber. In the original toy run the final means were **0.516707** on held-out designs and **0.441950** on seen examples. [Recorded values and nonempty time bins](results.json). The trainer divides time into five equal intervals and omits empty bins.

The check is equality between `gate` and evaluation **within the run**. Across runs, the last decimals varied: on the GitHub base the means were **0.516706** and **0.441950** respectively (see `github_replay` in the recorded values). Batch size affects the seeded sequence of noise, times and guidance, so the patch records it and reuses it in `gate`. Comparing losses requires the same prompts, teacher, solver, time distribution and evaluation batching. An ordinary round has a different target.

The separate `--pick clean` rule needs held-out designs. It minimizes the sum of two fractions: sprites with damaged outlines and sprites with over 20% more colours than the reference. Agreement on a checkpoint doesn't tell us whether either sprite looks good.

### What didn't finish or wasn't tested

In the original validation of the patch, the wider `tests/test_distill.py` run hit a 360-second limit after 18 passes and three skips. The two unfinished cases ran separately: one passed, one skipped. **19 passed, four optional ONNX skips** across 23 distinct tests, including the seven above. This wasn't one uninterrupted pass.

There was no comparison with progressive distillation or between trained students. No pictures were rated. The checks don't establish few-step quality, speed or the benefit of any individual change. Released teacher metadata, GPU memory, full-solve cost, bfloat16 and compiled execution haven't been verified.

## How to run

From the repository root with Git, CPU PyTorch and the [test dependencies](../../requirements-dev.txt) installed:

```sh
python -m pytest -q -s research/improved-reflow/test_improved_reflow.py
```

Expect **7 passed, 16 deselected** inside one passing wrapper test. [The wrapper](test_improved_reflow.py) verifies the patch hash, checks and applies it in a temporary copy, runs the focused tests offline and compares the resumed EMA payloads. It doesn't edit the checkout or download weights. The toy inputs are generated at test time. The recorded environment was Python 3.12.13, PyTorch 2.16.0+cpu, one thread; [results.json](results.json) lists the other versions.

### The code

[improved-reflow.patch](improved-reflow.patch) is the entire tested change: `distill.py`, `tests/test_distill.py` and `docs/fine-tuning.md`. We replayed the seven focused checks on GitHub base `e3e38910cae00d0bbe97e7ade341dd86e8cffa99`. All three files match the [synced](../../tools/sync.lock.json) model repository revision `1db44496f652701ad0966e35137185f753c81f72` used for the original validation. To inspect or replay the patch directly against that base, from a clone containing the commit:

```sh
patch="$PWD/research/improved-reflow/improved-reflow.patch"
copy=$(mktemp -d) && (
  set -e
  git archive e3e38910cae00d0bbe97e7ade341dd86e8cffa99 | tar -x -C "$copy"
  cd "$copy"
  git apply --check "$patch"
  git apply "$patch"
  export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  python -m pytest tests/test_distill.py -q -k reflow -v
)
```

The temporary copy remains available at `$copy`. Omit `-k reflow` to run the wider file. ONNX skips depend on installed packages.

## Sources

- **Background:** Xingchao Liu, Chengyue Gong and Qiang Liu, [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003). Replacing independent endpoints with pairs connected by a learned flow.
- **Adapted:** Sangyun Lee, Zinan Lin and Giulia Fanti, [Improving the Training of Rectified Flows](https://arxiv.org/abs/2405.20320), §4 and Table 1 D. Endpoint-heavy times and the per-example pseudo-Huber penalty.
- **Implementation references:** the authors' [time sampler](https://github.com/sangyun884/rfpp/blob/f7b10a5d71c6a0079e0bd46eccce2dbf99836f09/t_dist.py) for reflection, shuffling and bounds, and [training code](https://github.com/sangyun884/rfpp/blob/f7b10a5d71c6a0079e0bd46eccce2dbf99836f09/train.py#L128-L134) for normalization and [pair direction](https://github.com/sangyun884/rfpp/blob/f7b10a5d71c6a0079e0bd46eccce2dbf99836f09/train.py#L194-L200). Their code is [Clear BSD](https://github.com/sangyun884/rfpp/blob/f7b10a5d71c6a0079e0bd46eccce2dbf99836f09/LICENSE). The patch uses Solstice's own implementation, with no `rfpp` dependency.
