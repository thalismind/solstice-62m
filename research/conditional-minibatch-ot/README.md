# Conditional source distributions in minibatch optimal transport

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

Can we give each training sprite the noise that lies closest to it, and still start from ordinary noise for every prompt? **Not necessarily.**

**No model was trained, and no sprites were drawn or tested.** We counted every case of one small made-up example on the CPU. It shows how the mismatch arises, not how often or how much it matters for pictures.

**The main finding isn't ours.** Cheng and Schwing published it in [*The Curse of Conditions*](https://arxiv.org/abs/2503.10636) (2025), with a fix and [code](https://github.com/hkchengrex/C2OT). This page works through it with exact numbers and adds a case we didn't find there: matching within groups that are too broad.

## In plain words

**Ordinary rectified-flow training** takes a sprite, draws random Gaussian noise and teaches the model the straight line between them. The noise is drawn without looking at the sprite. So many lines cross, and the learned paths bend.

**Minibatch optimal transport (OT) pairing** changes who gets which noise. Take a batch of sprites and as many noise draws. Hand out the draws so that the total squared distance between sprites and their noise is as small as possible. Every draw is still used once. The lines get shorter and cross less, which can help a model that draws in few steps.

**Why each caption still needs ordinary noise.** When we generate, we have a caption but no sprite, so all we can do is draw ordinary Gaussian noise. Suppose the matching always gave "dark cave" sprites the darker noise. The model would then learn caves only from dark noise, but would be asked to draw them from any noise. The noise looks fine over the whole batch. It is wrong for that caption.

**Conditional** here means "for one given condition", such as one caption or label. The noise a condition gets in training is its **source distribution**. **Exact** matching only swaps noise between rows with the *same* condition. **Coarse** matching swaps within a broader group, such as all weapons instead of one caption.

**What we found.** Coarse matching kept the noise distribution of both broad groups and even **the mean of every finer label** right. But each finer label got the wrong distribution. Exact matching fixed that and still shortened the lines. **With just one row per label in the batch, it has nothing to swap** and is the same as ordinary training.

## What has to match?

[Multisample Flow Matching](https://arxiv.org/abs/2304.14772v2) and [minibatch OT-CFM](https://arxiv.org/abs/2302.00482v4) introduced this pairing for flow models. We study the pairing alone. Conditioning a path on a pair of endpoints is different from asking for a particular external condition, such as a prompt, at generation time.

Let each row `i` have target `xᵢ`, condition `cᵢ` and an original noise slot `Zᵢ`. Draw the slots independently from the same distribution `R`, independently of the rows and batch layout. Keep the rows fixed and give row `i` slot `p(i)`. Pick a row `I` uniformly, independently of the noise. For an independent sampler to start on the intended conditional path, we need

```text
Q_c = distribution of Z[p(I)] given c_I = c
Q_c = R for each c, not just on average over c.
```

- **Global matching** uses a permutation within each batch. For any set of values, the number of noise slots in it stays the same. This proves the pooled result. A cost that never reads labels can still separate them if the targets do.
- **Exact matching** permutes only the original slots of rows with the same full condition in the same batch. The same counting argument now holds separately for each condition: divide the unchanged count by group size, then average over draws to get `R`. This is the argument behind the fix for class labels in [Cheng and Schwing](https://arxiv.org/abs/2503.10636) (§3.3.2, Eq. 11). It's sufficient, not necessary. A particular row can still get the minimum every time. The proof is for one random occurrence, not independent noise across the ordered batch.
- **Coarse matching** uses a broader key. The proof then covers only that key, not each condition inside it. For prompts, Cheng and Schwing instead add a penalty for swapping between *unlike* prompts. They call that approximate; we didn't test it.

A separate issue is **replacement**. We use all edges of one optimal permutation once, each with mass `1/B` for batch size `B`. Drawing `B` edges independently with replacement from that same plan instead misses a given slot with probability `(1 − 1/B)^B`. The widely used [torchcfm](https://github.com/atong01/conditional-flow-matching/blob/df912a8/torchcfm/optimal_transport.py) library draws with replacement by default; the [Curse of Conditions code](https://github.com/hkchengrex/C2OT/blob/813c720/c2ot/ot.py) uses a permutation. Correct probabilities on both sides of a plan do not guarantee using every row in a draw. The conditional failure below happens even without replacement.

## How we checked

One fixed example, four exact labels, two broader groups (A and B). Within each letter, **o** marks the outer two targets by rank and **i** the inner two.

| Row | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Target | −7 | 1 | −5 | 3 | −1 | 7 | −3 | 5 |
| Label | Ao | Bo | Ai | Bi | Ao | Bo | Ai | Bi |

Each slot draws −1, 0 or +1 with equal probability. Three possible values let distributions differ while the mean stays the same. **Independent** keeps draw order. The other methods pair sorted targets with sorted noise in each allowed group. This minimizes squared distance in one dimension: for `x ≤ y` and `u ≤ v`, crossing the pairs costs an extra `2(y−x)(v−u)`. Tied noise values occupy distinct slots; their order doesn't affect the scores.

We counted all `3⁸ = 6,561` ordered possibilities by multiplicity. In a block of size `n`, a sorted list with `a` negatives, `b−a` zeros and `n−b` positives represents `choose(n,b) × choose(b,a) × 3^(8−n)` complete draws. The last factor accounts for all slots outside the block. Only 45 such lists are needed for a block of eight. There are no random seeds, subjects or sampling intervals.

## Results

**Cost** is expected squared distance per row, not model loss. **TV** (total variation) is half the sum of absolute probability differences from `R`; zero means an exact match. For each label we pool occurrences before taking TV, then average those distances by label frequency. **Coarse TV** does this for the two broad groups, **Exact TV** for the four labels. **Worst local** instead takes the largest TV for an exact label in a single batch. Pooled TV without labels was zero throughout.

Each slash separates batches; digits are row indices. All layouts use the same rows. [Full counts and scores](results.json) include all four methods in all six layouts.

| Layout | Matching | Cost | Coarse TV | Exact TV | Worst local |
|---|---|---:|---:|---:|---:|
| Any | Independent | 65/3 | 0 | 0 | 0 |
| `01234567` | Global | 139/9 | 2006/6561 | 2048/6561 | 2198/6561 |
| `01234567` | Coarse | 19 | 0 | **4/27** | 4/27 |
| `01234567` | Exact | 179/9 | 0 | **0** | 0 |
| `0246/1357` | Global or coarse | 19 | 0 | 4/27 | 4/27 |
| `0246/1357` | Exact | 179/9 | 0 | 0 | 0 |
| `0123/4567` | Global | 1363/81 | 22/81 | 22/81 | 38/81 |
| `0123/4567` | Coarse | 187/9 | 0 | 0 | 2/9 |
| `0123/4567` | Exact | 65/3 | 0 | 0 | 0 |
| `01/23/45/67` | Global | 163/9 | 2/9 | 2/9 | 2/9 |
| `01/23/45/67` | Coarse or exact | 65/3 | 0 | 0 | 0 |
| `04/15/26/37` | Any of the three matches | 179/9 | 0 | 0 | 0 |
| `0/1/2/3/4/5/6/7` | Any of the three matches | 65/3 | 0 | 0 | 0 |

**Why the mean misses it.** Match within each letter in the mixed batch of eight. The outer rows get the minimum and maximum of four draws. Averaging their chances of getting −1 gives `[1 − (2/3)⁴ + (1/3)⁴] / 2 = 11/27`. Symmetry gives the same chance of +1. The inner rows get what's left.

*By hand for Ao:* four noise draws go to the four A rows. The lowest is −1 unless all four miss it: `1 − 16/81 = 65/81`. The highest is −1 only if all four are: `1/81`. Ao is one of these two rows, each half the time: `(65/81 + 1/81)/2 = 33/81 = 11/27`. Ordinary noise gives 9/27. The same goes for +1, so 5/27 is left for 0. TV is `(2/27 + 4/27 + 2/27)/2 = 4/27`.

| Condition | P(−1) | P(0) | P(+1) | Mean |
|---|---:|---:|---:|---:|
| Ao or Bo | 11/27 | 5/27 | 11/27 | 0 |
| Ai or Bi | 7/27 | 13/27 | 7/27 | 0 |
| Either letter, or independent for any label | 9/27 | 9/27 | 9/27 | 0 |

**Why batch composition matters.** With `0123/4567`, coarse matching gives Ao the lower rank in one batch and the upper rank in the other. The two distributions `(5,3,1)/9` and `(1,3,5)/9` cancel exactly at equal weights. The pooled conditional match is real for that mixture, not a guarantee if the proportions change.

**When exact matching helps.** With two rows per exact label together, cost fell by `16/9` from independent without changing the conditional source. With one per label *in each assignment batch*, exact matching was the identity even though each label occurred twice overall. A batch of size one forces identity for every fresh permutation method.

## Gaussian noise has the same problem

Take two conditions, one row each, with the first target always lower. For two independent standard normal draws, global matching assigns the minimum to the lower condition and the maximum to the higher. Write `Φ` for the normal cumulative distribution function (CDF).

| Start | CDF at z | Probability of starting at or below zero | TV from standard normal |
|---|---|---:|---:|
| Lower | `F_L = 1 − (1 − Φ(z))²` | 3/4 | 1/4 |
| Higher | `F_H = Φ(z)²` | 1/4 | 1/4 |
| Equal mixture or independent | `Φ(z)` | 1/2 | 0 |

The minimum exceeds `z` only if both draws do; the maximum is at most `z` only if both are. Relative to the normal density the two densities have factors `2(1−Φ)` and `2Φ`. Each crosses 1 just at zero, so the absolute CDF gap there gives TV. There are no ties to blame.

**What could go wrong at the output?** For uniform targets on `[−2,−1]` and `[1,2]`, the increasing maps `−2 + F_L(z)` and `1 + F_H(z)` transport their respective assigned sources exactly. At the images of zero, the intended output CDFs are 3/4 and 1/4. Starting both maps from ordinary Gaussian noise gives 1/2 for each. These are illustrative transports, not fitted flows. An invertible flow preserves TV between starting laws; a noninvertible map can hide a discrepancy.

## What this means for Solstice

**None of our public trainers pairs noise this way.** [train_model.py](../../train_model.py), [train_lora.py](../../train_lora.py), [train_head.py](../../train_head.py), [distill.py](../../distill.py) and the [ControlNet trainer](../controlnet/train_controlnet.py) never match noise to sprites by distance. So this mismatch can't come from them, and nothing here needs fixing. [Improved Reflow](../improved-reflow) does pair noise and sprites, but the other way round: it draws ordinary noise for a prompt first and lets a teacher turn it into the sprite. The noise for each prompt stays ordinary.

- If someone adds OT pairing, the group must be the condition the model actually sees, after any caption changes or dropout. A category isn't a caption. Where nearly every caption in a batch differs, exact matching has almost nothing to swap.
- In Solstice, the noise end is time 1, not 0 as in the papers. [Generation](../../generate.py) starts from Gaussian noise without a target.
- The proof assumes fresh independent noise and equal weights within a group. Changing either calls for checking the noise of each condition again. A few projections can't certify a high-dimensional distribution.
- **Assignments kept between updates are another matter.** LOOM-CFM does this, and its authors name label-conditional sources as a limitation (Appendix G). A condition could then reuse a few stored draws. We didn't test it.
- **A mismatch need not ruin the pictures.** [Immiscible Diffusion](https://arxiv.org/abs/2406.12303) matches noise across a batch and reports better class-conditional FID early in training. In *The Curse of Conditions*, plain OT did worse than independent noise with an accurate solver on a conditional toy set. We measured neither speed nor quality.

## How to run

Python 3.10 or newer, standard library only. From this folder:

```sh
python3 conditional_minibatch_ot.py | diff -u results.json -
python3 -m unittest -v test_conditional_minibatch_ot
```

[Calculation](conditional_minibatch_ot.py) · [CPU tests](test_conditional_minibatch_ot.py). The saved row counts are in −1, 0, +1 order, each row summing to 6,561. Tests also integrate the two Gaussian order densities numerically on `[−8,8]` with midpoint spacing `1/1024` and check the output probabilities. The Gaussian table itself is analytic.

## Sources

- **Main source for the finding:** Cheng and Schwing, [The Curse of Conditions: Analyzing and Improving Optimal Transport for Conditional Flow-Based Generation](https://arxiv.org/abs/2503.10636), §§3.2–3.3. They show that OT pairing skews the noise for each condition, that matching within one class repairs it and that unique conditions leave nothing to match. We read their code (revision `813c720`) but didn't run it.
- **Adapted:** Pooladian and others, [Multisample Flow Matching: Straightening Flows with Minibatch Couplings](https://arxiv.org/abs/2304.14772v2), Lemma 4.1 and sections 4.1–4.2. Endpoint marginals, independent reference and BatchOT. The marginal result does not assert independence from an external label.
- **Adapted:** Tong and others, [Improving and generalizing flow-based generative models with minibatch optimal transport](https://arxiv.org/abs/2302.00482v4), Algorithm 3. Choose pairs from a minibatch transport plan before constructing paths. The algorithm does not require replacement. We study one common equal-mass permutation case, not two competing solvers.
- **Related:** Davtyan and others, [Faster Inference of Flow-Based Generative Models via Improved Data-Noise Coupling](https://arxiv.org/abs/2603.15279v1), Algorithm 1 and Appendix G. Persistent assignment updates and the warning about label-conditional sources.
- **Related:** Li and others, [Immiscible Diffusion: Accelerating Diffusion Training with Noise Assignment](https://arxiv.org/abs/2406.12303). Noise assignment within a batch for diffusion models.
- **Ours:** the exact example, including broad groups with the right means but the wrong distributions and the cancellation between batches, the two-row Gaussian calculation and the code. No external solver or model required.
