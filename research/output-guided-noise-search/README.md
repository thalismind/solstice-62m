# Output-guided noise search

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

If we can afford eight sprites, should we draw eight independent ones or spend the last four draws exploring the most promising starting noise?

**No clear advantage to exploring nearby noise.** Keeping the best of eight independent draws scored 0.783. Steering the search scored 0.830, but it won only 22 of the 64 comparisons, lost 15 and tied 27. Both scored much higher than picking a sprite at random. This is a test of a score, not of which sprite people would prefer.

![Local minus independent scores for the eight prompt families, from −0.275 for people to +0.236 for tools](families.png)

*Each bar averages four prompts drawn twice. A positive bar favours local search. The result depends on the subject.*

## What we compared

[Inference-Time Scaling for Diffusion Models beyond Scaling Denoising Steps](https://arxiv.org/abs/2501.09732) (Ma and others, sections 3–4) compares independent draws with searching near a promising starting point. We adapted that comparison. Our proposal rule, score and random-pivot control are specific to this test. Every score needs a **finished** sprite.

1. **Independent:** draw eight sprites from separate Gaussian noises. Keep the highest score.
2. **Local pivot:** start with the same first four. Take the starting noise of the highest scorer so far (the pivot). Draw two more, each starting at `0.6 × pivot + 0.8 × fresh noise`. Pick the best of the six and make two more neighbours of that one.
3. **Random pivot:** same as local, but choose the pivot uniformly from the four, then the six, ignoring scores. This separates the effect of feedback from drawing related candidates.

Both siblings use the pivot chosen **before** that round. All three methods pick from all eight at the end, breaking ties in favour of the earliest. The fresh noises in the last two rounds are the last four independent starts. We also picked a random slot in the independent batch, and separately averaged all eight scores to get the exact expectation for that random choice. Neither required extra draws. An ordinary single draw would cost much less.

**Example:** for the beekeeper's first repeat, the second of the four roots led with 0.745. Neither neighbour (0.506 and 0.327) displaced it. The next pair scored 0.811 and 0.476. The local search kept the seventh draw; the independent search kept its eighth, scoring 2.086.

## How we judged it

- **Selection score, higher wins:** `z(text cosine) − z(structure penalty)`. We used [SigLIP](https://arxiv.org/abs/2303.15343) (Zhai and others), specifically [Google's SO400M checkpoint](https://huggingface.co/google/siglip-so400m-patch14-384). Composite RGBA on white, enlarge to 384×384 by nearest neighbour, compare normalized image and text features with `pixel art of ` before the prompt. **Contrast** subtracts the cosine for a [foil](prompts.json) with one detail changed. It's not in the score but shares the same model, so isn't independent corroboration.
- **Structure:** `10 × (opaque pixels < 8) + max(components − 1, 0) + 0.15 × pixels outside the largest component + 0.3 × sparse pixels − 2 × dark edge fraction + 3 × break fraction`. Use eight neighbours for components and count opaque pixels with at most one opaque neighbour as sparse. The edge terms come from [`outline` in distill.py](../../distill.py). This can penalize intentional gaps and detached details.
- **Fixed scales:** subtract the mean and divide by the population standard deviation. We reused controls from a Turbo 8 schedule comparison (uniform and shifts 0.8, 0.95, 1.05 and 1.25, same prompts, different seeds). Cosine: 0.239910 ± 0.020024; structure: −1.877577 ± 0.270211. [Full precision constants](output_guided_noise_search.py) never change between rounds.
- **Self-loss, lower is easier to reconstruct:** only after picking winners, re-encode each decoded sprite with signed alpha and zero RGB outside it. Mix it with noise at fractions 0.3, 0.5 and 0.7. Ask Regular for the clean estimate `x − t × velocity` with the prompt alone and no previous estimate. Average squared error over pixels, channels, levels and two matched noise batches (seeds 10000 and 10001). This model didn't choose the winners. Easier reconstruction needn't mean a better sprite.
- **Between repeats:** mean absolute RGBA difference divided by 255, and differing opacity pixels divided by the opaque union (zero for two empty masks). Larger distances don't necessarily mean useful variety. No selected pair was byte-identical.

## Results

Solstice 62M 1.0, 32×32, Turbo 20-step uniform Euler, guidance 4, Prism 60M. Automatic means over [32 development prompts](prompts.json) × two repeat blocks; distances over 32 pairs. The expectation row has no single chosen image.

| Eight draws per choice | Score ↑ | Self-loss ↓ | Contrast | RGBA distance | Mask distance |
|---|---:|---:|---:|---:|---:|
| Independent, random slot | −0.39265 | 0.019984 | 0.01333 | 0.09651 | 0.27031 |
| Independent, random expectation | −0.43747 | 0.020664 | 0.01288 | — | — |
| Independent, best | 0.78309 | **0.019559** | 0.01301 | 0.09325 | 0.26454 |
| Random pivot, best | 0.79137 | 0.020268 | 0.01367 | 0.09405 | 0.27213 |
| Local pivot, best | **0.82966** | 0.019733 | 0.01386 | 0.09596 | 0.27535 |

| Local minus… | Score difference (95% range) | Self-loss difference (95% range) |
|---|---:|---:|
| Independent best | +0.04657 (−0.06856 to +0.15023) | +0.000174 (−0.001064 to +0.001331) |
| Random pivot best | +0.03828 (−0.01330 to +0.09840) | −0.000535 (−0.002029 to +0.001035) |
| Random expectation | +1.26713 (+0.73274 to +2.00254) | −0.000931 (−0.002661 to +0.000812) |

We paired by prompt and repeat and resampled eight whole prompt families with replacement 10,000 times (NumPy seed 7, percentile endpoints). These are descriptive ranges. The score gain over choosing at random didn't establish a reconstruction benefit. The two best-of-eight comparisons include zero for both measures. The roots are shared, children are correlated, and we tried only one mixing ratio. These aren't unseen subjects or a blinded visual test. We didn't train a preference model or predict scores before generation.

## Reproduce

From the repository root, with [dependencies](../../requirements.txt) and pytest installed:

```sh
p=research/output-guided-noise-search
python "$p/output_guided_noise_search.py" --plot families.png
python -m pytest -q "$p"
```

CPU replay reads [candidate measurements](candidates.jsonl): each block header gives repeat, method, winning slots and work counts, followed by eight slots × 32 prompts in file order. It checks the scores, parents, common roots and winners, then recomputes the means and paired ranges. The [full diagnostics](diagnostics.json) also include the two pixel distances, which require a redraw, not just the saved RGBA hashes. Secondary colour measurements use [Ottosson's OKLab](https://bottosson.github.io/posts/oklab/) and `distill.py`'s four-bit colour counts.

For a [fresh run](draw_noise_search.py) with CUDA PyTorch, public weights (downloaded on first use) and a new output directory:

```sh
python -m pip install scipy sentencepiece protobuf
python "$p/output_guided_noise_search.py" --redraw runs/noise-search
```

This writes both data files and a sheet for the first four prompts, first repeat (columns: random slot, independent best, random pivot, local pivot). The script passes starting noise directly to [generate.py](../../generate.py). For zero-based repeat `r`, prompt `i` and slot `s`, the noise seed is `65536 × (32r + i + 1) + s`. Separate Python random streams choose pivots and random slots. We used eager PyTorch 2.15 with CUDA bfloat16 autocast, float32 noise and Prism, float16 SigLIP, 32 prompts per slot. Rounding differences can change later pivots.

Each decision costs 160 Turbo row evaluations and eight image scores, plus 48 Regular evaluations for the audit. Across three searches: 30,720 Turbo, 1,536 image scores and 9,216 Regular evaluations. Text encodings are shared. Equal counts don't imply equal latency; local proposals must wait for scores. No speed comparison.
