# Causal alpha-cache diagnostics

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can the outline **already available** at one sampling step tell us where the next step will change the sprite's transparency?

**Yes, on these uncached draws.** Marking 34.93% of the 16×16 tokens on average caught 98.21% of the next step's opacity changes. A random mask of the same size would catch 36.47% in expectation. We ran every model evaluation, so this doesn't tell us which features we can safely reuse or how much time that would save.

![Opacity changes per step across all 64 draws, and the changes the previous 16 by 16 mask missed](changes.png)

*Different vertical scales. Step 10 means comparing estimates 10 and 11. Of 712 changes there, 20 fell outside the mask. Even when the mask missed nothing, it still cost tokens to protect the outline.*

## Background

[ToCa](https://arxiv.org/abs/2410.05317) (Zou and others, sections 3.4–3.6) selectively refreshes intermediate token features. That motivates asking where reuse might be risky. [TACache](https://arxiv.org/abs/2605.16789) (Liu and others, sections 3.3–3.5) instead skips whole model evaluations and estimates the missing velocities. We implemented neither cache. Our diagnostic uses the alpha channel of Solstice's own intermediate image estimates, not attention scores or predicted velocities for skipped steps.

## How it works

1. At each of 40 real calls to [the sampler](../../generate.py), record the implied clean image `e = x − t × v` from the noisy state, time and returned velocity. Pass the original velocity straight back. This estimate is unclipped. It can differ from the raw prediction because [the model](../../model.py) divides by at least 0.05 when converting an image to velocity.
2. Treat alpha **strictly above zero** as opaque. At step `i`, mark every 32×32 pixel whose 3×3 neighbourhood contains both opaque and transparent pixels. At a corner or edge only the in-bounds neighbours count. A token is protected when **any** pixel in its aligned 1×1, 2×2 or 4×4 block is marked.
3. Only now compare the binary maps at `i` and `i+1`. Count every changed pixel as an event. Count it as covered if its token was protected at `i`. The mask uses neither the next estimate nor the finished sprite. That's what **causal** means here, not a measured effect of intervening in the sampler.
4. For each prompt, seed and transition separately, suppose we chose the same number of tokens uniformly without replacement. Every changed pixel would be covered with probability `protected tokens / total tokens`. Multiply **that row's** fraction by its changes, sum expected hits and divide by all changes. Multiplying overall averages would miss how mask size varies with the number of changes.

## Results

Solstice 62M 1.0, Guidance 40-step, uniform Euler, guidance 4, Prism 60M. [32 development prompts](prompts.json), each with seeds 42 and 43. Within a seed, all prompts start from identical noise. Four batches of 16; 160 batched calls, 2,560 row evaluations. All grids use the same draws. These are automatic counts, not visual judgements.

| Token grid | Mean protected | Changes covered / 6,759 | Recall | Expected uniform recall | Missed |
|---|---:|---:|---:|---:|---:|
| 32×32 | 24.22% | 6,537 | 96.72% | 25.44% | 222 |
| 16×16 | 34.93% | 6,638 | 98.21% | 36.47% | 121 |
| 8×8 | 54.18% | 6,684 | 98.89% | 55.72% | 75 |

Mean protected includes all 64 × 39 = 2,496 transitions, even the 1,489 with no changes. No mask covered the whole grid. Recall counts **events**, not transitions or successful sprites. At 16×16, recall was 97.91% for seed 42 and 98.50% for seed 43. Moving to 8×8 caught 46 additional events but protected another 19.25 percentage points of the grid.

**A miss:** the pitchfork had the lowest 16×16 recall, 138/153 (90.20%). At step 3 of seed 42, 74 of 256 tokens were marked. Only 11 of the 19 changes at the next step fell inside them. Even a high overall recall can hide a poor transition.

**Limits:** adjacent pixels and steps are correlated, and the same two noise seeds recur across subjects. The two seed results show the observed spread, not a confidence interval from thousands of independent trials. These aren't held-out data. RGB, continuous alpha and attention features can change without a single opacity flip. Reusing features could itself move later outlines. We didn't test reuse, quality under caching or acceleration.

## Reproduce

From the repository root with the [dependencies](../../requirements.txt) and pytest installed:

```sh
p=research/causal-alpha-cache-diagnostics
python "$p/causal_alpha_cache_diagnostics.py" --plot changes.png
python -m pytest -q "$p"
```

This replays [all transition counts](transitions.csv) offline. `source_step` is one-based, `changed` counts pixels, `tokens16` counts marked tokens and `hits16` counts changed pixels inside them (likewise for 32 and 8). The [script](causal_alpha_cache_diagnostics.py) checks completeness and recomputes the [overall, seed, prompt and step summaries](summary.json). Recall is undefined (`null`) when a group has no events. The [CPU tests](test_causal_alpha_cache_diagnostics.py) also check the one-step lag, pooling, matched expectation and that observation leaves toy sampling unchanged.

To measure the boundaries again rather than replay the counts, use CUDA PyTorch and a new output directory:

```sh
python "$p/causal_alpha_cache_diagnostics.py" --capture runs/alpha-traces --plot changes.png
```

This loads the public Guidance 40 and Prism 60M weights (downloaded on first use), captures the estimates in memory and writes `transitions.csv` and `summary.json`. The saved run used PyTorch 2.15, eager CUDA bfloat16 autocast and float32 noise and Prism. Rounding near zero can change individual counts. The recorded counts alone can't reconstruct the original maps.
