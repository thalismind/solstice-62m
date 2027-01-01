# CoFlow feasibility: choosing a step count before drawing

*Inference · [Solstice 62M](../../README.md) · [Research](../README.md)*

**Did remembering a step count for each prompt beat using one count for all of them?** No. On new noise, the CoFlow reward still favoured 10 steps for every prompt. Fixed 20 came closer to the 40-step reference than the per-prompt choices did. Splitting a batch between 10 and 20 took **28% longer** than drawing everything at 15, even though the total number of sprite evaluations was identical.

![At seed 104 the carrot at 40 has a clean outline. Small marks appear beside it at shorter budgets. The turquoise engine becomes blue.](104-8.png)

*Seed 104. At 40 steps (top) the carrot has a clean outline. The shorter draws add stray marks beside it and change the engine from turquoise to blue.*

## How it works

Divya Jyoti Bajpai, Arun Verma and Manjesh K. Hanawal, [Contextual Flow Matching: Adaptive Step Selection in Flow Models for Efficient Visual Generation](https://arxiv.org/abs/2610.03202), [v1, §3.2, Eqs. 3–5 and Algorithm 1](https://arxiv.org/pdf/2610.03202v1). The paper trains a contextual bandit to choose a budget from the prompt **before** sampling. We implemented the reward from the equations, not the trained policy. We measured all three budgets and asked whether remembering the best budget for each known prompt helps on different noise. We did not train a router or test unseen text.

For each sprite and budget `b`, take the mean of `||v[i+1]−v[i]||₁ / max(||v[i]||₁, 1e−8)` over the `b−1` consecutive velocity pairs. The reward is `max(0, 1−mean−b/20)`. We used the paper's cost coefficient `1/max(budgets)` with our own budgets. This makes the longest action score zero **by construction**. Separately, we minimized raw RGBA endpoint MSE to an existing 40-step draw from the [TACache comparison](../tacache/README.md) with caching **off**. This is a fidelity check, not the paper’s reward or a quality score.

[Inputs](inputs.json): Solstice 62M 1.0 Guidance 40-step at 32×32, guidance 4, uniform Euler, Prism 60M fp32 and eager bf16 autocast (PyTorch 2.15.0, CUDA 13.2, RTX 3090). We varied the number of steps on this one model, not the choice of Turbo checkpoint. Sixteen object prompts share one noise tensor per seed. All budgets start from the same noise as the saved reference. We checked the prompt order and model and encoder versions. The reference embeddings were not saved for direct comparison. No second CFG branch. Sampling ends at zero without evaluating there; the velocity denominator floor remains 0.05. Replaying the stored velocities reproduced all 192 candidate endpoints exactly.

## Results

[Per-sprite measurements](metrics.csv), means over 16 prompts × four seeds. Alpha XOR counts changed mask pixels and RGB MAE compares 8-bit channels on common foreground. No empty outputs.

| Steps | Velocity change | Reward ↑ | MSE ↓ | Alpha XOR | RGB MAE |
|---|---:|---:|---:|---:|---:|
| 10 | .08123 | .41877 | .03533 | 19.06 | 10.88 |
| 15 | .05822 | .19178 | .02113 | 11.48 | 6.99 |
| 20 | .04350 | 0 | .01235 | 6.70 | 4.98 |

We [froze choices](choices.json) using seeds 101–102 before scoring 103–104. For each objective we compared the best fixed budget with a **lookup** of the best budget per prompt. We also forced an even **split**: eight prompts at 10 steps, eight at 20. The prompts that gained most (or lost least) by going from 10 to 20 got the extra steps. Ties go to the smaller budget or earlier prompt. There were no best-action ties in either half. Only the 20-step rewards were zero (all 64).

| Replay rule, 16 prompts × two seeds | Mean steps | Score | Fixed comparison | Paired difference [95% interval] |
|---|---:|---:|---:|---:|
| Reward lookup ↑ | 10 | .41306 | 10: .41306 | 0 [0, 0] |
| Reward split ↑ | 15 | .21166 | 15: .18753 | +.02412 [.02225, .02598] |
| MSE lookup ↓ | 19.06 | .01999 | 20: .01681 | +.00318 [.00051, .00534] |
| MSE split ↓ | 15 | .03373 | 15: .02958 | +.00415 [−.00383, .01517] |

Intervals are paired percentile bootstraps over prompts within the assigned budgets, 10,000 resamples. They condition on these two shared noises and the selected allocation, not selection uncertainty or new seeds. The best fixed budgets stayed the same on replay. All 16 prompts in both halves prefer 10 to 20 on reward and 20 to 10 on MSE. The three prompts that preferred 15 over 20 on MSE in the first half did not repeat that preference. A different prompt preferred 15 on replay. Forcing a split improved reward against 15, **not** against fixed 10. Even the two predetermined even/odd splits scored .20382 and .20924. The MSE split beat 15 on seed 103 but lost on 104. The predetermined splits gave .03725 and .02898 MSE.

## What batching cost

[Timing logs](timing.json). To avoid rendering anything twice we ran 10 and 20 steps in separate even and odd groups of eight. Fifteen ran as one batch of 16. We timed each pack with CUDA synchronization and rotated order across seeds. Includes indexing, noise, tracing, sampling and scattering; excludes encoding, scoring, loading, decoding and writes. The splits below sum separately timed packs. They measure the **batch shapes**, not the exact prompt assignment or a deployed router. Batch rounding can affect comparisons with 15.

| Work for 16 sprites | Packed forwards | Row forwards | Mean seconds, four seeds |
|---|---:|---:|---:|
| All 15 | 15 | 240 | .690 |
| Even rows 10, odd rows 20 | 30 | 240 | .886 |
| Odd rows 10, even rows 20 | 30 | 240 | .877 |

The split mean was .881 seconds. Every paired split was slower. This does not predict single-image latency or the cost in a queue large enough to regroup jobs.

## Visual check

One AI reader inspected all eight sheets with the rows shuffled and budgets hidden. These objects and reference outputs had been seen before. At seed 103 the 40- and 20-step draws show flowers beside the pineapple and purple petals beside the pear. At 10 and 15 those become smaller marks. The train resembles a rail car across budgets. There was no consistent prompt-following winner by eye. No independent preference ratings or default change.

| Seed | First eight | Last eight |
|---|---|---|
| 101 | [objects](101-0.png) | [fruit and vehicles](101-8.png) |
| 102 | [objects](102-0.png) | [fruit and vehicles](102-8.png) |
| 103 | [objects](103-0.png) | [fruit and vehicles](103-8.png) |
| 104 | [objects](104-0.png) | [fruit and vehicles](104-8.png) |

## Limits and reproduction

This measures two proxies on recurring object prompts with four shared seeds. Neither proxy establishes which drawings people prefer, or whether a trained policy would work on new prompts.

From the repository root after [installing](../../README.md#install), [check the saved rows, choices, intervals and timings](coflow_results.py) with NumPy. The [reward tests](test_feasibility.py) and [sampler tests](test_coflow.py) run on CPU without weights:

```sh
python research/coflow/coflow_results.py
python -m pytest -q research/coflow
```

To collect new traces, use one visible CUDA device, a local copy of [Guidance 40-step](../../README.md#models) (SHA-256 `bd31bb89eacd85b76a842ebdaf0add7eca70e2c68907a2e81d63fbfe44f60296`) and a cached Prism 60M revision `6a290b0490f7b3dfd824d860019b177c57fa646a`. The [collector](coflow.py) uses the [Torch sampler](../../generate.py). It rebuilds the four 40-step reference batches **after** timing the candidates. The historical raw tensors aren't bundled. Different kernels or batch sizes can change pixels and times.

```sh
page="$PWD/research/coflow"
weights="$PWD/pytorch/d62-1224/guidance-40-step.safetensors"
mkdir -p runs/coflow && cd runs/coflow
HF_HUB_OFFLINE=1 python "$page/coflow.py" "$weights"
python "$page/verify.py" results report
python "$page/coflow_results.py" report
```

[Verification](verify.py) checks matching noise and Euler replay, applies the [scoring equations](feasibility.py), freezes choices before scoring the replay seeds, and writes tables and labelled and shuffled sheets to a new directory. The sheets use Pillow and DejaVu Sans (regular and bold).
