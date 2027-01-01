# Hard example mining with adaptive repeats

*Part of [Solstice 62M](../../README.md). More pages: [research](../README.md), [docs index](../../docs/README.md).*

A LoRA learns some of its training images worse than others. Does showing those more often help? **Short answer: no, not in this test.** Showing the images with the highest loss more often made the weakest group of a character LoRA about 3% *worse* at the last save, on sprites it hadn't seen. Ranking them by the loss for their level of detail made no clear difference to that group.

![Held-out loss during training, for the weak group and for all other sprites](results/loss.png)

*Held-out loss at every save. Lines are the mean of two seeds, bands run from one seed to the other. All arms are the same until step 500, the first scoring. The two panels have different scales.*

## Background

**Hard example mining** means training more on the examples a model gets wrong. [Online Hard Example Mining](https://arxiv.org/abs/1604.03540) did this for object detection and got better detectors. [Online Batch Selection](https://arxiv.org/abs/1511.06343) picks examples by the rank of their last known loss, and trained faster on MNIST. [Just Train Twice](https://arxiv.org/abs/2107.09044) trains a second model with more weight on what the first got wrong, and its weakest groups improved.

There are warnings too:

- **High loss often means noise.** [RHO-LOSS](https://arxiv.org/abs/2206.07137) points out that high-loss examples are often noisy or can't be learned at all.
- **Detail raises the loss.** In other generative models, [the complexity of a picture](https://arxiv.org/abs/1909.11480) has a strong effect on its likelihood, [diffusion models included](https://arxiv.org/abs/2310.17432). So a high loss may only mean a busy picture.
- **The closest published test was negative.** In [an ablation on SANA 0.6B](https://arxiv.org/abs/2612.11542) (Table 2), giving higher weights to samples with larger losses made the FID worse, 33.60 against 31.61.

## Method

1. Measure the loss of every training image at the start and every 500 steps, always with the same noise for the same image.
2. Sort the images by loss into three equal bands. An image moves by one band at most each time.
3. Until the next scoring, show the top band 3 times as often as the bottom one, and the middle band twice as often. The number of steps stays the same, so the easy images are shown less.
4. Images whose caption helps less than it should stay at the lowest rate, because [the caption may be wrong](../finding-wrong-captions-by-loss).

We compared three ways to train:

| Arm | What is shown more often | Trainer options |
|---|---|---|
| Even passes | nothing | `--epoch-shuffle` |
| Highest loss | the images with the highest loss | `--adaptive-repeats --repeat-by loss` |
| Loss for its detail | the images with a higher loss than others with as many colours and edges, and the same size | `--adaptive-repeats --repeat-by detail` |

## Settings

- **Data:** one character, with several outfits, views and two body proportions. We picked this set because an ordinary LoRA had a real weak spot in it: head-and-shoulders portraits seen from behind.
- **Held out:** whole outfits, so the test asks for known views in new clothes.
- **Training:** the [1.0 recipe](../../docs/fine-tuning.md#character-loras-the-10-recipe) at rank 16, learning rate 2e-4, batch 16, half of it prior sprites; 5,000 steps with a save every 500; two seeds for each arm. The `RECIPE` in [`compare.py`](compare.py) has every setting.
- **Measured:** the trainer's own loss on the held-out sprites, at nine noise levels (0.1 to 0.9) with four noise draws each, with T5Gemma in fp8.

**The rule was fixed before the first run.** An arm passes only if the weak group improves at the last save and at its best save, in both seeds, by more than the **seed gap**, and nothing else gets worse by more than that. The seed gap is the larger difference between the two seeds, in the even arm and in the arm compared. An arm that passed would have been repeated on a second character.

## Results

At step 5,000, seed 0 / seed 1. Lower is better.

| Arm | Weak group, loss | Everything else, loss | Copying | Passes |
|---|---:|---:|---:|---|
| Even passes | 0.1390 / 0.1407 | 0.1003 / 0.1011 | 3.1% / 4.2% | |
| Highest loss | 0.1440 / 0.1453 | 0.1004 / 0.1014 | 3.1% / 3.1% | no |
| Loss for its detail | 0.1383 / 0.1407 | 0.0991 / 0.1012 | 3.1% / 4.2% | no |

**Copying** is the share of drawings, made from the held-out captions, that lie closer to a training sprite than 95% of the real held-out sprites do.

Change against even passes, mean of both seeds, with 95% bootstrap intervals over the held-out sprites (10,000 draws, the two seeds averaged first):

| Arm | Weak group, step 2,500 | Weak group, step 5,000 | Everything else, step 2,500 | Everything else, step 5,000 |
|---|---:|---:|---:|---:|
| Highest loss | -0.9% (-2.2 to +0.3) | **+3.4% (+2.6 to +4.4)** | -2.5% (-3.4 to -1.6) | +0.2% (-0.5 to +0.9) |
| Loss for its detail | -1.1% (-2.6 to +0.3) | -0.3% (-1.1 to +0.6) | -1.2% (-1.9 to -0.5) | -0.5% (-1.3 to +0.2) |

- **Highest loss did aim at the weak group.** Those portraits were shown 1.4 times as often as with even passes. In our per-sprite losses, every held-out one ended up worse than with even passes, averaged over the two seeds.
- **The gap isn't steady.** In the chart, highest loss is worse at steps 4,000 and 5,000, but not at 4,500. What holds is that it never gave the weak group a gain our rule would count.
- **It looks like memorising.** On the *training* portraits of the weak group the loss fell further than with even passes, 59% below the base model against 55%. On the held-out ones it rose.
- **The weak group didn't need more training.** In every run, even passes included, its held-out loss was lowest at step 500 or 1,000 and rose from there.
- **Loss for its detail barely aimed at it:** 1.15 times as often as with even passes.
- **Halfway there was a small gain elsewhere.** At step 2,500 both arms were 1 to 2.5% better on everything else. By step 5,000 it was gone. We didn't plan to decide on that step, so take it as an observation.
- **With Prism 60M as the text encoder** highest loss is also worse on the weak group, in both seeds (0.1500 / 0.1498 against 0.1407 / 0.1438).

**Some features were learned quickly and lost again, others slowly or hardly at all,** and repeats didn't even that out. With even passes, the held-out loss fell this far below the base model's:

| Sprites | Step 500 | Step 2,500 | Step 5,000 |
|---|---:|---:|---:|
| Big-headed game proportions | 26% | 32% | 32% |
| Slim film proportions | 17% | 13% | 9% |
| Portraits from behind (the weak group) | 21% | 17% | 14% |
| Seen straight from behind, all sizes | 15% | 16% | 14% |

The spread between such groups at step 5,000 was about the same in all three arms: 6.1 / 5.8 points with even passes, 5.5 / 5.8 with highest loss, 5.6 / 5.6 with loss for its detail.

## How it was judged

By script, on loss. **Nobody has compared the drawings yet,** so this page doesn't say which arm looks better. A lower loss doesn't always look better.

Our rule also had a limit on drift, the change to prompts without the character. We dropped it after the runs: drift is a number to report, not a reason to reject a LoRA. It was 1.6% to 1.8% in every arm. With or without it, neither arm passes.

## Limits

- One character, one weak group, and a small number of held-out sprites in it.
- One range (1 to 3), one length, and one scoring interval. A gentler range or a shorter run may do something else.
- The intervals cover the choice of held-out sprites, not the choice of training seeds. There are only two of those.
- A few captions in the set named the wrong view, which we found after the runs. None was in the weak group, and every arm had the same ones, but the numbers for everything else are slightly affected. The trainer's caption check found only one of those in the training part.
- T5Gemma in fp8 gives slightly different numbers depending on which captions are encoded together. In a check on two runs that moved every loss by about 0.1%, and the difference between the arms hardly at all.
- Some numbers on this page can't be checked from this folder. [`results.json`](results/results.json) has the averages of both groups, copying, drift and the Prism losses. It doesn't have the losses of single sprites behind the intervals and "every held-out one", how often images were shown, the losses on training sprites, or the table by feature. Those come from scripts of our own that aren't here.
- The numbers are for one training set, which isn't part of this page. The code runs on any set of your own.

## How to run

**To use it while training,** see [`--adaptive-repeats`](../../docs/fine-tuning.md#experimental-hard-example-mining). It's off by default, and this test gives no reason to turn it on. `--score-images` alone measures every image and changes nothing in the training.

**To repeat the comparison on your own sprites,** run this from the top of the repository, after [installing](../../README.md#install). You need a GPU, a folder `train_lora.py` can train on, and a text file with the names of the sprites to hold out, one per line:

```sh
python research/adaptive-repeats/compare.py train my-sprites --val-list val.txt --out runs/repeats

python research/adaptive-repeats/compare.py score my-sprites --val-list val.txt --out runs/repeats --weak "portrait, back"
```

`train` makes six LoRAs, one after another; `--dry-run` only prints the commands. `--weak` is a pattern that matches the captions of the group you want to improve. `score` measures the loss at every save and copying at the last one, and applies the rule. Our drift, Prism and step 2,500 copying numbers were measured separately, and `score` doesn't make them.

To apply the rule to the numbers of this page:

```sh
python research/adaptive-repeats/compare.py rule
```

## The code

- [`compare.py`](compare.py): trains the arms, measures them and applies the rule.
- [`plot.py`](plot.py): draws the chart.
- [`results/results.json`](results/results.json): the loss of both groups at every save, and copying, drift and the weak group's loss with Prism at steps 2,500 and 5,000, for all six runs.
- The repeats themselves are in [`train_lora.py`](../../train_lora.py): `image_detail`, `next_bands`, `repeat_plan` and `ImageScores`.

Test: `python -m pytest research/adaptive-repeats/test_adaptive_repeats.py`

## Sources

- **The idea we tested,** published by others. Our code was written for this trainer and came from none of theirs:
  - Hard examples more often: Shrivastava, Gupta and Girshick, [Training Region-based Object Detectors with Online Hard Example Mining](https://arxiv.org/abs/1604.03540).
  - Picking by the rank of the last known loss: Loshchilov and Hutter, [Online Batch Selection for Faster Training of Neural Networks](https://arxiv.org/abs/1511.06343).
  - More weight for what a first model got wrong: Liu, Haghgoo, Chen, Raghunathan and others, [Just Train Twice](https://arxiv.org/abs/2107.09044).
- **Why a high loss can mislead:**
  - Mindermann, Brauner, Razzak, Sharma and others, [Prioritized Training on Points that are Learnable, Worth Learning, and Not Yet Learnt](https://arxiv.org/abs/2206.07137) (RHO-LOSS).
  - Serrà, Álvarez, Gómez, Slizovskaia and others, [Input complexity and out-of-distribution detection with likelihood-based generative models](https://arxiv.org/abs/1909.11480).
  - Goodier and Campbell, [Likelihood-based Out-of-Distribution Detection with Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2310.17432).
  - Das, Dey, Biswas, Nigam and others, [Learning from Relative Difficulty](https://arxiv.org/abs/2612.11542).
- **The caption check:** see [finding wrong captions by loss](../finding-wrong-captions-by-loss#sources).
- **Ours:** the bands that move one step at a time, the correction for colours, edges and size, holding back suspicious captions, and the test.
