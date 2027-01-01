# Reference-Mean Guidance

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can a few examples steer the colour of a new sprite without also steering its outline?

**Colour moved consistently, but the outline followed the examples too.** At both orientations, all 64 matched draws had more blue relative to red with the blue reference set than with the amber one. Rotating the references shifted the outlines even when we removed the reference colours.

![Five matched draws and the first example from each reference set. The upright sets turn the button into a fruit-like shape; the sideways sets tip the pineapple.](examples.png)

*First row: one of four references per column. Below: five selected prompts and seeds, starting from the same noise across each row. Compare the watering can under AP and BP, then the pineapple under MP and MQ. The button at seed 22 shows why a colour shift alone doesn't mean the prompt worked. These are illustrations, not ratings.*

## What we changed

[Curvo and colleagues](https://arxiv.org/abs/2605.10302) steer a frozen flow model by changing its estimate of the finished image. A second estimate comes from a weighted average of the examples, called the **reference bank**. Reference-Mean Guidance (RMG) moves the first estimate towards the second. No training or extra model calls are needed.

The paper's text-to-image experiments use compressed image features. Solstice works directly on 32×32 RGBA pixels. A difference in transparency counts just like a difference in red, green or blue. That makes the outline part of the match, even when we only want a colour.

### The comparison

We used **Solstice 62M 1.0 Turbo 20-step, Prism 60M, uniform Euler, guidance 4**. Each column has the same 16 object prompts × seeds 21–24. We reused each seed across prompts and checked that the starting noise matched across columns. Four prompts and their four seeds made a batch of 16. We rotated the column order by one place per batch. That's 32 batches, **512 outputs** and 640 batched model calls. No image initialization, LoRA, palette edit or self-conditioning update.

- **O** is the ordinary draw. **U** uses four unrelated rings, not matched for area.
- **A** uses four blue plaques with amber trim and pale diagonal bars. **B** reverses the colours and replaces the bars with checks. The transparency masks match member for member.
- **P** means upright. **Q** rotates each plaque 90° clockwise.
- **M** uses the same masks with RGB set to zero in model coordinates for both matching and correction. The grey in the picture represents zero, not a grey PNG fed to the sampler. The only difference between MP and MQ is the mask. Both can still pull the model's colour estimate towards neutral.

The [reference sheet](banks.png) contains our geometric test inputs, four per row in order U, AP, BP, AQ, BQ. The [output sheet](sprites.png) has every generated sprite, unscaled, in the table order from left to right. Rows follow the [prompt list](rmg_pilot.py), four seeds in order for each prompt.

## Results

**Colour** is mean blue minus red in 8-bit units over each sprite's own opaque pixels. A positive change can still leave the sprite redder than blue. **Layout** measures how much better the sprite fits an upright plaque than a sideways one. Take the best mask overlap (intersection divided by union) among the four upright masks and subtract the best among the four sideways masks, without moving the sprite. **Edge** counts sprites with at least one opaque pixel on a canvas edge, not necessarily clipped sprites.

| Bank (16 prompts × 4 seeds each) | Mean blue − red | Mean layout | Edge, out of 64 | Edge fraction, 95% interval |
|---|---:|---:|---:|---:|
| O · off | −60.72 | 0.0553 | 2 | 0–0.078 |
| U · rings | −57.34 | 0.0309 | 2 | 0–0.078 |
| AP · blue upright | −43.16 | 0.0958 | 7 | 0.047–0.172 |
| BP · amber upright | −66.73 | 0.0936 | 5 | 0.031–0.141 |
| AQ · blue sideways | −43.96 | −0.0012 | 2 | 0–0.078 |
| BQ · amber sideways | −69.99 | 0.0018 | 2 | 0–0.078 |
| MP · mask upright | −54.19 | 0.0830 | 5 | 0.031–0.141 |
| MQ · mask sideways | −56.41 | 0.0019 | 3 | 0–0.094 |

**Matched changes.** Subtract within each prompt and seed first. A positive layout change means the upright references gave a more upright match than the sideways ones did. It doesn't mean a sprite rotated by 90°.

| Comparison | Measure | Mean change (95% interval) | Positive, out of 64 | Positive fraction, 95% interval |
|---|---|---:|---:|---:|
| AP − BP | Blue − red | +23.57 (17.96–29.56) | 64 | 1–1 |
| AQ − BQ | Blue − red | +26.04 (20.80–31.64) | 64 | 1–1 |
| AP − AQ | Layout | +0.0970 (0.0746–0.1181) | 61 | 0.906–1 |
| BP − BQ | Layout | +0.0918 (0.0711–0.1112) | 60 | 0.859–1 |
| MP − MQ | Layout | +0.0811 (0.0619–0.1002) | 59 | 0.844–0.984 |

[Measurements for each draw](diagnostics.csv). Intervals show sensitivity to the mix of prompts, **conditional on these four seeds and these banks**. We resampled 16 prompts with replacement 10,000 times, keeping all four seeds and all columns together, and took the 2.5th and 97.5th percentiles. When every difference is positive, resampling can only give 1. This isn't a guarantee about new prompts or seeds.

**Limits.** The test measures a relative colour shift, not reliable recolouring. Even the blue columns averaged more red than blue. Colour and markings changed together, and the pixels being averaged can change with the outline. The layout score is sensitive to size and position too. More sprites touched the edge with AP than with RMG off (7 versus 2). None of the 512 was empty or pixel-identical to any of the 20 supplied RGBA inputs. That check can't rule out partial copying. This was one synthetic pilot, with no independent visual ratings or comparison to reference attention. It doesn't establish transfer of markings, style or identity, better prompt following, quality or speed.

## How it works

Solstice counts down from noise at `t = 1` to clean at `t = 0`. The paper counts up, so its time is `1 - t` and its velocity has the opposite sign. For a noisy sprite `x`, model velocity `v` and clean references `r[i]`, above the cutoff:

```text
score[i] = -sum((x - (1 - t) * r[i])²) / (2 * temperature * t²)
w        = softmax(score)
mean     = sum_i w[i] * r[i]
clean    = x - t * v
gamma    = strength * t²
v_guided = v - (gamma / t) * (mean - clean)
```

[The code](reference_mean.py) sums squared differences over all four channels and all pixels, dropping the term common to all references. Each sprite gets its own weights. At pure noise every reference has equal weight. Later, better matches count more. With one reference and `gamma = 1`, the new clean estimate equals that reference. This describes one estimate, not the final draw.

We used **strength 0.25**, temperature `sqrt(4 × 32 × 32) = 64` and a cutoff of **0.15**, the paper's 0.85 on the reversed clock. At zero strength or `t ≤ 0.15` we return the velocity unchanged. That leaves 17 of 20 steps active here. The peak strength was an example setting, not fitted to these prompts. This is guidance, not exact sampling from a mixture.

The [research sampler](rmg_sampler.py) applies the correction after classifier-free guidance and before any palette edit or self-conditioning update. It uses each call's actual time, including Heun's second evaluation and FireFlow's midpoints. During inversion only the return leg gets RMG. These other solver paths were checked on toy inputs, not used for the pictures. RMG is separate from the self-conditioning hint in [generate.py](../../generate.py).

## How to run

From the repository root, **reproduce both tables and the example sheet on CPU** without downloading weights:

```sh
python -m pip install -r requirements-dev.txt
page=research/reference-mean-guidance
python "$page/rmg_pilot.py" --output runs/rmg-check
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q "$page"
```

The script reads the two supplied RGBA sheets and writes `examples.png` and `diagnostics.csv`. The [28 CPU checks](test_reference_mean_guidance.py) cover the equations, alpha and batch isolation, solver times, inversion, command line, bank controls and agreement with all 512 saved measurements. They use the repository's [toy backend](../../tests/test_generate_many.py) and [fake engine](../../tests/test_generate_engine.py).

**Redraw the comparison** with the public weights (downloaded on first use):

```sh
CUBLAS_WORKSPACE_CONFIG=:4096:8 python "$page/rmg_pilot.py" --draw --device cuda --output runs/rmg-redraw
```

This also writes a new `sprites.png`. The saved run used eager PyTorch 2.15.0, CUDA 13.2 on an RTX 3090, Transformers 5.24.1, fp32 weights and text encoding, and bf16 generator autocast. The script checks the Turbo checkpoint hash and uses the repository's pinned `prism-60m` encoder. You can use `--device cpu`, but initial noise and rounding can differ across devices and versions. Use the saved sheet for exact measurements.

**Try your own examples** with the folder's sampler, not the root CLI:

```sh
python "$page/rmg_sampler.py" --prompt "gem" --seed 21 \
  --rmg-image first.png --rmg-image second.png --rmg-strength 0.25 --output gem.png
```

Repeat `--rmg-image` for each example. Transparent 32×32 PNGs go in pixel for pixel; larger inputs are fitted to the grid. `--rmg-temperature` defaults to 64 and `--rmg-cutoff` to 0.15. The output PNG settings include the reference filenames.

## Sources

- **Adapted from the equations:** Pedro M. P. Curvo, Maksim Zhdanov, Floor Eijkelboom and Jan-Willem van de Meent, [Follow the Mean: Reference-Guided Flow Matching](https://arxiv.org/abs/2605.10302), [v4](https://arxiv.org/pdf/2605.10302v4), equations 5–6 and 11, section 4 and appendix C.2.1. We used the reference weights, endpoint correction, quadratic schedule, cutoff and temperature rule, not the separately trained semi-parametric model. The RGBA adaptation, banks and measurements are ours.
- **Solver in the CPU checks only:** Yingying Deng, Xiangyu He, Changwang Mei, Peisong Wang and Fan Tang, [FireFlow: Fast Inversion of Rectified Flow for Image Semantic Editing](https://arxiv.org/abs/2412.07517), [algorithms 1–2](https://arxiv.org/pdf/2412.07517). The [Solstice solver](../fireflow/README.md) reuses the previous midpoint velocity as in the authors' [implementation](https://github.com/HolmesShuan/FireFlow/blob/main/src/flux/sampling.py#L185-L248) ([Apache-2.0](https://github.com/HolmesShuan/FireFlow/blob/main/LICENSE)).
