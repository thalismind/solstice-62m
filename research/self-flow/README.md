# Self-Flow: two noise levels and a moving teacher

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Self-Flow is a way to train an image model that learns from a slower copy of itself. One copy, the *student*, gets a picture with more noise on some patches than on others. The other, the *teacher*, gets the same picture with only the lower of the two noise levels. The student has to remove the noise, and also predict what the teacher sees in each patch. No outside image encoder is needed.

We asked two things about the arithmetic:

- **Does the mask in Self-Flow mark the patches with more noise?** Not necessarily. It only says which patches use the second noise level. In one example we marked 12 of 64 patches, and those were the **12 least noisy**.
- **Can the student learn from the teacher without changing the teacher?** Yes, if the gradient, the signal that changes weights in training, is stopped there. Switching a trainable copy to evaluation mode alone did not stop it.

**No model was trained or run, and no sprites were drawn or tested.** These are arithmetic checks on two made-up arrays. They show how the method is wired, not what a trained model does or whether pictures improve.

**See also:** [Representation alignment (REPA)](../repa/README.md) matches patches in the same way, but to a fixed outside encoder that sees the clean picture.

## How it works

[Self-Flow](https://arxiv.org/abs/2603.06507v1) (Hila Chefer, Patrick Esser and others, §3, equations 1–7) draws **two noise levels** for each picture, `t` and `s`. A random **mask** then decides patch by patch: marked patches use `s`, the others `t`.

- **A mixed mask** is the normal case. Some patches are cleaner than others, so the student can use the cleaner ones to work out the noisier ones.
- **A full mask** marks every patch. The whole picture gets `s`, and `t` goes unused.
- **An empty mask** marks none. The whole picture gets `t`, and `s` goes unused.

The teacher's weights are a slowly moving average of the student's (an exponential moving average, EMA). In steps:

1. **Zero is clean, one is noise.** Between clean data `x` and Gaussian noise `e`, the input at noise level, or *time*, `a` is `X(a) = (1−a)x + ae`. The student predicts the direction from picture to noise, the *velocity* `e−x`, at every patch. Drawing runs the path backwards.
2. **Student:** draw two times `t,s` independently from the same distribution for each example. At each patch, independently choose `s` with probability ¼ and `t` otherwise. Keep every patch and tell the student its own time `τ`. Don't sort the draws or force exactly 16 patches to use `s`.
3. **Teacher:** give every patch time `u = min(t,s)`. We use the same noise endpoint for both views, following the single `x₁` in equations 5–6. Then `X(τ)−X(u) = (τ−u)(e−x)` patch by patch. The teacher has no larger noise fraction. That allows ties and doesn't mean the teacher sees a clean picture.
4. **Compare matching patches.** Inside the model each patch is a list of numbers, a *vector*. A small network (the *projection*) turns each vector from an early student layer into a prediction of the vector from a deeper teacher layer. Normalize each vector to unit length, take their dot product and negate it. Average over all positions and examples to get `A`. Add `0.8 A` to the velocity loss `B`. Only the student and projection receive gradients from `A` (the `sg` in Figure 3). The EMA is a separate weight update, not a gradient.

| Part | Whose |
|---|---|
| Two noise levels, mask, averaged teacher at the lower level, early-to-deep matching, `B + 0.8 A` | Self-Flow |
| Cosine score per patch | as in REPA |
| Averaging over all patches, same noise for both copies | our reading of the paper |
| Small stand-in network, RGBA arrays, full and empty masks, gradient controls | ours, to check the arithmetic |
| Transparency weights and the 0.05 floor | Solstice ([weights](../../solstice_data.py), [floor](../../model.py)) |

**None of our public trainers does this.** [`train_model.py`](../../train_model.py), [`train_lora.py`](../../train_lora.py), [`train_head.py`](../../train_head.py), [`distill.py`](../../distill.py) and the [ControlNet trainer](../controlnet/train_controlnet.py) use one noise level for a whole sprite. `train_model.py` also keeps an averaged copy of its weights, but only to test and save, not as a teacher.

### Full and empty masks: which level does the teacher get?

The paper can be read in two ways here. Figure 3 and its caption, and the [authors' page](https://black-forest-labs.github.io/Self-Flow/), give the teacher `min(t, s)`: the lower of the two **drawn** levels. Section 3.4 writes `min(τ) ∈ {t, s}`, where `τ` lists the levels the patches **got**. With a mixed mask both mean the same. With a full or empty mask one level was never given out, and if that was the lower one, they differ.

**By hand, full mask:** `t = 1/8`, `s = 7/8`, every patch takes `s`.

- By Figure 3 the teacher gets min(1/8, 7/8) = **1/8**, which is 3/4 cleaner than the student.
- By the letter of section 3.4 it gets the minimum of 7/8, 7/8, … = **7/8**, the same as the student.

**This is a loose end, not an error.** It hardly ever comes up. If each patch is marked with probability ¼, an empty mask has a chance of (¾)⁶⁴, about 1 in 100 million, on our 64 patches. On the 256 patches of a 256 px ImageNet picture it's (¾)²⁵⁶, about 1 in 10³². Full masks are rarer still. We follow Figure 3.

**The authors' code doesn't settle it.** They released inference only, with no mask and no teacher in it. A separate reimplementation by [Jiang and others](https://github.com/vvvvvjdy/SRA/blob/1723f85069408f6df7d11db35549575c97bfa5b2/SiT-SRA_DTS_AS/loss.py#L293-L313) takes the minimum of the drawn levels, as in Figure 3.

## Results

Two synthetic 32×32 RGBA arrays, each with 64 patches of 4×4 pixels. One Gaussian noise seed (3301) for the batch, CPU double precision. We fixed the mixed masks by coordinates so both draw orders are easy to check. These rows reuse inputs. They're not independent trials, so there are no confidence intervals or visual ratings.

| Example and mask | t | s | Patches using s | Lowest student time | Teacher time | Patches above teacher time |
|---|---:|---:|---:|---:|---:|---:|
| First, mixed | 1/8 | 7/8 | 13 | 1/8 | 1/8 | 13 |
| Second, mixed | 3/4 | 1/64 | 12 | 1/64 | 1/64 | **52** |
| First, full | 1/8 | 7/8 | 64 | 7/8 | 1/8 | 64 |
| Second, empty | 3/4 | 1/64 | 0 | 3/4 | 1/64 | 64 |

The last two rows show where the two readings differ, by **3/4** and **47/64**. Using the lowest assigned time would tie every patch with the teacher in those rows. Swapping the draws and reversing the mask left both mixed views unchanged. The largest absolute error in the shared-path identity was `4.44e−16`.

**Why the mask isn't a difficulty score.** Both levels come from the same distribution, so a student patch has that distribution whichever one it takes. The teacher, with the lower of two draws, gets low noise more often: if a single draw is at or below some level with probability `F`, the teacher is with probability `1−(1−F)²`. For four equally likely times (0, ¼, ½, ¾) and four equally likely mask outcomes (one picks `s`), we checked all 64 combinations at one patch. Counts in that order were `16,16,16,16` for the student and `28,20,12,4` for the teacher. The 28, for example: 7 of the 16 pairs of draws contain a 0, times 4 mask outcomes. Individual patches keep the same distribution, but their times are not independent because they share the two draws. Separately, with uniform continuous draws on 32 examples (seed 3302), 517 of 2,048 patches took `s` and `s` was smaller in 21 examples. Those counts describe that seed only.

### Which weights get a gradient?

We checked the gradient (how a change in each weight affects the loss) on the two mixed examples. Numbers below are vector lengths. A dash means no path through the calculation, not a small number rounded down.

| Loss | Value | Early student | Later student | Clean prediction | Projection in | Projection out | Teacher |
|---|---:|---:|---:|---:|---:|---:|---:|
| Velocity B | 41.837246 | 2.52359 | 5.25497 | 8.95689 | — | — | — |
| Alignment A | 0.087008 | 0.65627 | — | — | 0.78973 | 0.56924 | — |
| B + 0.8 A | 41.906852 | 2.71948 | 5.25497 | 8.95689 | 0.63178 | 0.45539 | — |

- All 128 projected vectors received a gradient. Counting **only marked patches** instead gave `A = 0.067975`. Negating the teacher's second matrix reversed the sign of `A` without changing `B`.
- We checked the sum of the gradient **vectors**, not their lengths, element by element. For one projected vector `p` and teacher vector `y`, the derivative of `A` is `((p̂·ŷ)p̂−ŷ)/(128 ‖p‖)` where hats mean unit vectors. We compared this with automatic differentiation (relative tolerance `1e−11`, absolute `1e−12`).
- The teacher had separate frozen weights and ran under `no_grad` even when its input required a gradient. Its weights stayed unchanged after backpropagation. The loss also detached a deliberately live target. **Failure control:** on a trainable copy in `eval()` mode, with neither gradient barrier and both sides using the teacher view, the later teacher matrix got a gradient of length **0.898367**.

## What we adapted for pixels

The paper's SD-VAE ImageNet setting uses uniform training times, a ¼ mask probability, EMA decay 0.9999, alignment weight 0.8 and layers around 30% and 70% of the depth (appendices A.2–A.3 and H). We used the time and loss settings but not the autoencoder or transformer.

- Our small network reads the four mean channel values and local time in each patch. The first layer produces six numbers. The second mixes in the spatial average, then predicts through a separate clean-data head. The student projection branches from the first layer (6→12→6 with SiLU). All matrices are analytic. The teacher uses one snapshot `0.9999 previous + 0.0001 student`, with `previous = 0.1 − 0.7 student`, not a training history.
- [Solstice](../../model.py#L296-L363) takes one time per example. We instead copy each 8×8 time to its 4×4 footprint at 32×32. The 16×16 check is coordinates only. For the clean prediction `x̂`, velocity is `(X(τ)−x̂)/max(τ,0.05)`. Only the divisor is floored. In the mixed batch, 12 patches × 16 = **192 pixels** fell below the floor. One time per example and its broadcast grid gave the same outputs on uniformly noised inputs (`B = 22.082011`, a consistency check, not a ranking). On fixed mixed inputs, substituting `t` changed the first layer exactly at the marked patches.
- As in the [base loss](../../train_model.py#L1243-L1263), `B` averages weighted squared velocity error over **all entries**, not the sum of weights. [RGB weights](../../solstice_data.py#L415-L421) are 1 on opaque pixels and 0.15 elsewhere, alpha weight 1. A 3×3 neighbourhood containing both kinds adds 0.5 to RGB and 1 to alpha, treating outside as transparent. These weights don't enter `A`. We chose an all-patch mean following REPA; Self-Flow equation 6 doesn't specify all the averaging axes.

This checks neither the full model's repeated blocks and self-conditioning nor convergence, speed or the quality of learned features. The gradient paths above describe separate, nonzero matrices in this example.

## What the release and earlier work establish

Black Forest Labs released [ImageNet inference code](https://github.com/black-forest-labs/Self-Flow/blob/8e65aefa9d5146acd8f226d97951b7e345e8121f/README.md#L21-L31), **not a trainer**. Its [per-token model](https://github.com/black-forest-labs/Self-Flow/blob/8e65aefa9d5146acd8f226d97951b7e345e8121f/src/model.py#L455-L492) accepts a time per example or patch and can return raw or [projected](https://github.com/black-forest-labs/Self-Flow/blob/8e65aefa9d5146acd8f226d97951b7e345e8121f/src/model.py#L232-L243) features after a numbered block. That doesn't verify mask construction, shared training noise, loss averaging or EMA timing.

**Two reversals in the code.** The [sampling path](https://github.com/black-forest-labs/Self-Flow/blob/8e65aefa9d5146acd8f226d97951b7e345e8121f/src/sampling.py#L80-L91) uses `r` for the data fraction, so the paper's noise fraction is `1−r`. The [sample call](https://github.com/black-forest-labs/Self-Flow/blob/8e65aefa9d5146acd8f226d97951b7e345e8121f/sample.py#L189-L201) leaves [reverse enabled](https://github.com/black-forest-labs/Self-Flow/blob/8e65aefa9d5146acd8f226d97951b7e345e8121f/src/sampling.py#L440-L503). The sampler complements time and negates the prediction; the [model wrapper](https://github.com/black-forest-labs/Self-Flow/blob/8e65aefa9d5146acd8f226d97951b7e345e8121f/src/model.py#L391-L414) does both again. The inner model gets `r`, and the signs cancel. Taking just one reversal into our calculation would mix conventions.

| Related work | Difference from this check |
|---|---|
| [Diffusion Forcing](https://arxiv.org/abs/2407.01392v4), Boyuan Chen and others, [Algorithm 1](https://arxiv.org/html/2407.01392v4#S3.SS2) | Already draws independent noise levels per sequence token. Self-Flow §3.3 contrasts that with routing just two shared times. |
| [REPA](https://arxiv.org/abs/2410.06940v4), Sihyun Yu and others, equations 8–9 | A similar [patch score](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/loss.py#L80-L90), but [targets](https://github.com/sihyun-yu/REPA/blob/67f714503e3892f993844aab088ffc5791c92613/train.py#L295-L311) come from an external encoder on the clean image. See our [REPA check](../repa/README.md). |
| [SD-DiT](https://arxiv.org/abs/2403.17004v1), Rui Zhu and others, 2024 | Already gives an averaged teacher a version with less noise, fixed at the lowest level, and the student a noisier one. It compares only the patches the student can see, by classifying them, not with a cosine score. |
| [SRA](https://arxiv.org/abs/2505.02831v5), Dengyang Jiang and others, §§2.2–2.3 | Already aligns a projected earlier layer to a stopped, deeper EMA target. Its [SiT example](https://github.com/vvvvvjdy/SRA/blob/1723f85069408f6df7d11db35549575c97bfa5b2/SiT-SRA/loss.py#L83-L122) uses one student time per example and subtracts a random offset, clipped at zero, for the teacher. |
| [HASTE](https://arxiv.org/abs/2505.16792v1), Ziqiao Wang and others, §§2.2–2.4 | Aligns **both features and attention** to an external teacher, then [switches off both losses](https://github.com/NUS-HPC-AI-Lab/HASTE/blob/eb7b1f1f0210abc5e533685ce1b386588be503bd/train.py#L280-L303) and continues denoising. Stopping REPA alone is a separate comparison. Neither is a switch to Self-Flow. |
| [LayerSync](https://arxiv.org/abs/2510.12581v2), Yasaman Haghighi and others | [Detaches a deeper layer](https://github.com/vita-epfl/LayerSync/blob/e621ff2b25fe53fc9c471ffd96e75e31dcbbcebb/transport/transport.py#L167-L182) of the same network, without the separate lower-noise EMA view. |

**Later work, not the original release.** Jiang and others' [From SRA to Self-Flow](https://arxiv.org/abs/2607.02508v1) (§§4–5) reports that blocking attention between the two noise groups gave comparable or better results in their setting. They argue that seeing more combinations of noise levels matters. Their [unmasked teacher branch](https://github.com/vvvvvjdy/SRA/blob/1723f85069408f6df7d11db35549575c97bfa5b2/SiT-SRA_DTS_AS/loss.py#L293-L313) uses the minimum across group draws in `self_flow` mode. That is a separate implementation. Our arithmetic cannot distinguish explanations for training gains.

## How to run

From the repository root with Python 3.10+, PyTorch and pytest. Our [calculation](self_flow_pixels.py) prints JSON. The [tests](test_self_flow_pixels.py) compare with [recorded results](results.json) and check the equations independently. No downloads, external implementations or weights are needed.

```sh
python research/self-flow/self_flow_pixels.py
python -m pytest -q --confcutdir=research/self-flow research/self-flow
```
