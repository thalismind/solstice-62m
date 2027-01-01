# ToCa sensitivity ranking for sparse MLP refresh

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

**Which tokens should we recompute?** At the same MLP budget, attention-based ranking cut mean opacity disagreements with dense sampling from **3.06 to 2.00 pixels** compared with rotating positions. Protecting the previous outline still did better overall (**1.78**). Ranking lost fewer thin foreground pixels, but its median batch time was **1.631 s**, versus **1.606 s** for dense sampling. We saw no speedup.

![Seed 211: dense, ranked, protected and rotating refresh](211.png)

*Look at the bow, column nine. Ranking and outline protection both open a gap in the upper limb. The plain rotation keeps it connected. At [seed 212](212.png) the ranked bow matches the dense opacity mask exactly, while plain differs by 22 pixels.*

## Background

[ToCa](https://arxiv.org/abs/2410.05317) estimates where stale features might cause the most damage. We tested that selection idea with the same starting noise and step schedule as [sparse MLP refresh](../sparse-mlp-refresh/), rather than changing which parts of the transformer are cached. Only the ranked arm is new. The three comparison arms are saved results. This is **not** the paper's full method: we retain dense attention, use a fixed budget and do not vary the refresh cycle by layer or time.

## How it works

The [model](../../model.py) uses fused attention, which returns features, not probabilities. The [ranker](toca_rank.py) observes the normalized queries and keys (after rotation for self-attention) and actual text mask. It recomputes the two scaled attention maps in float32 on partial calls, leaving the feature path intact. For each sprite at each eligible MLP:

1. Sum the self-attention probabilities **received** by each image position over all queries. Average across heads. Summing the outgoing row instead would give one everywhere.
2. Compute each image query's text-attention entropy in nats, excluding padding. Average the entropies across heads.
3. Add `0.25 × n / 2` to the sum of these two scores. Here `n` counts consecutive reuses at the same position across the preceding eligible MLPs. A refresh resets it. Each partial call starts at zero because the previous call was dense. This is our **across-layer** interpretation of frequency: counting only past steps at one site would always give zero here.
4. Double the highest score in each non-overlapping 2×2 tile. Refresh the highest 168 of 256 scores, breaking ties in raster order. We chose unit weights for both attention terms and the spatial bonus. The frequency weight and grid size follow the paper's sensitivity study. No alpha mask or future prediction enters the score.

Gather the chosen positions, run both smaller MLP projections, and scatter into the preceding dense output before the current residual gate. There are 12 sites at 16×16: four encoder MLPs once and four decoder MLPs on each of two weight-sharing passes. Buffers are separate per logical site; rows never mix. Every solve starts dense. Partial steps are 2, 4, …, 38 counting from zero. All 40 calls still run. Observed linear inputs fall from 4,096 to 2,688 vectors per site on 19 calls, saving **321,024 of 1,966,080 eligible vectors per batch** in all three sparse arms. Ranked refresh chooses independently at each site; the earlier selectors shared one set of positions across sites.

## Matched results

Solstice 62M 1.0, 32×32, Guidance 40, uniform Euler, embedded guidance 4, Prism 60M float32, CUDA graphs with bfloat16 autocast. [16 prompts](../sparse-mlp-refresh/prompts.json) × four seeds, 64 paired draws. One starting noise tensor shared across prompts per seed, checked identical across arms. Dense is the reference, not ground truth.

| Policy | Median s / batch of 16 | Opacity XOR ↓ | Boundary F1 ↑ | RGB MAE ↓ | Raw MSE ↓ | Thin pixels lost ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 1.6055 | 0 | 1 | 0 | 0 | 0 |
| Ranked | 1.6312 | 2.0000 | .98750 | 1.082 | .003655 | 41 |
| Previous outline | 1.5438 | 1.78125 | .98990 | 1.095 | .003171 | 52 |
| Rotating | 1.5487 | 3.0625 | .98281 | 1.621 | .005503 | 68 |

| Mean opacity XOR | [211](211.png) | [212](212.png) | [213](213.png) | [214](214.png) |
|---|---:|---:|---:|---:|
| Ranked | 2.0625 | 1.4375 | 3.0625 | 1.4375 |
| Previous outline | 1.5 | 3.4375 | .875 | 1.3125 |
| Rotating | 1.875 | 4.4375 | 4.375 | 1.5625 |

**Judgment.** XOR counts changed opacity decisions (alpha > 0); boundary F1 compares exact opaque pixels with a transparent in-bounds eight-neighbour. RGB error uses rounded bytes on shared foreground; MSE uses all four unclipped channels. These are means over images. The last column instead counts losses over **2,861** dense foreground pixels with neither a left/right nor an up/down pair of opaque neighbours. This includes corners and isolated dots, not just long fine lines, and ignores additions. Its advantage over protection was concentrated at seed 212 (7 lost versus 24); at 213 ranking lost 16 versus 9. The four labelled sheets were inspected by eye, not scored for preference. Better aggregate agreement does not establish a visual win.

**Timing and limits.** One RTX 3090, PyTorch 2.15.0+cu132. Four synchronized solves per arm including noise, Euler, scoring, sorting, gather/scatter and on-device recording; excluding model load, text encoding, graph setup, CPU transfer, decoding and file writes. The earlier timings are from a separate idle run on the same device, not interleaved. The ranked time includes recomputing the attention maps and recording the selected positions. These short runs cannot isolate the cost of individual operations. **Equal MLP work is not equal latency.** With no measured saving over dense, there was no positive acceleration budget to match against whole-block reuse. No such comparison, batch-one conclusion or general claim about ToCa follows.

[Paired cases](cases.json) · [Summary](summary.json) · [Ranked calls and timings](manifest.json) · [Saved control calls](../sparse-mlp-refresh/manifest.json)

## How to run

From the repository root after [installation](../../README.md#install), run the [score](test_toca_rank.py) and [report](test_toca_report.py) checks without weights. They recompute the summary from the published cases and compare every original control metric.

```sh
python -m pytest -q research/toca-ranking research/sparse-mlp-refresh
```

For a new reproduction use an idle CUDA device, the public Guidance 40 Safetensors checkpoint and Prism 60M, DejaVu Sans Bold and fresh output paths. The [driver](toca_run.py) runs only the ranked arm, using the [public weight loader](../../solstice_hub.py) (downloads on first use). Supply the original sparse-refresh raw directory to the [audit](toca_report.py). If starting without those arrays, obtain them with the [original driver](../sparse-mlp-refresh/#how-to-run); the original cost check must pass and no overflow fallback may occur. The arrays are generated, not bundled. We reused the existing arrays without running the controls again.

```sh
p=research/toca-ranking
python "$p/toca_run.py" runs/ranked
python "$p/toca_report.py" runs/ranked runs/refresh-raw runs/ranked-report
```

The audit checks the schedule, captured MLP sizes and initial noise, then reconstructs all 14,592 ranked lists from logged incoming mass and entropy using NumPy. This checks the selection rule, not an independent reconstruction of the underlying attention maps. Different hardware or libraries may change timings and pixels.

## Sources

- Chang Zou, Xuyang Liu, Ting Liu, Siteng Huang and Linfeng Zhang, [Accelerating Diffusion Transformers with Token-wise Feature Caching](https://arxiv.org/abs/2410.05317), ICLR 2025. Adapted §3.5, Figures 4 and 11 and Algorithm 1. Written from the paper, not third-party code.
- Solstice [Torch backend](../../generate.py), [cache and sparse update](../sparse-mlp-refresh/refresh.py), [metrics and sheets](../sparse-mlp-refresh/refresh_report.py).
