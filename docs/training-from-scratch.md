# Training Solstice from scratch

This page covers what it takes to train a Solstice base model (the "Regular" model, also called the teacher) from random weights. It uses **Solstice 62M 1.0 (d62-1224)** and its 336,000-step run as the worked example. The **d62-1211** beta, which has the same architecture and ran 280,000 steps on older, smaller data, is the comparison throughout, and the earlier **l62-1204** and **r80-1202** runs appear where they add evidence. On this page "1.0" means d62-1224, "the beta" means d62-1211, and "d62" alone means the layout the two share.

Every number on this page was measured on our runs unless it says "estimate" or "not measured". Loss values are unweighted rectified-flow MSE on held-out sprites. Loss levels from different data sets or held-out splits can't be compared with each other, only trends within one run. That includes 1.0 and the beta: 1.0 has new data and a new held-out split.

> **Status of the worked example.** Solstice 62M 1.0 (d62-1224) is released. It is the beta's architecture trained from scratch on a new set with nearly three times as many sprites: 336,000 steps at batch 256 on one RTX PRO 5000 Blackwell, about 50 hours with evaluations. Its Regular model (the teacher) is the **slow EMA (0.999875) at step 332,000**, picked from three finalists with a blind comparison (see [Picking the checkpoint to release](#picking-the-checkpoint-to-release)). Config: [`configs/d62-1224.json`](../configs/d62-1224.json), the same model as [`configs/d62-1211.json`](../configs/d62-1211.json). The beta's Regular model is the EMA at step 268,000 of its 280,000-step run; its files and card are kept in [Older releases](older-releases.md#d62-1211-beta).
>
> The trainer is [`train_model.py`](../train_model.py), and the 1.0 run used it as published: see [Train your own](train-your-own.md) for how to run it. The beta was trained with an in-house trainer that has the same model, optimizer and caption code. `train_model.py` builds the text cache itself; [`build_text_cache.py`](../build_text_cache.py) and [`build_pack.py`](../build_pack.py) prepare the cache and the sprite pack ahead of time. The Guidance and Turbo models are distilled from the Regular model with [`distill.py`](../distill.py) and exported with [`export_onnx.py`](../export_onnx.py) (see [Fine-tuning](fine-tuning.md#distillation-the-guidance-and-turbo-models)). `train_model.py` scores held-out losses and text gain and draws sample sheets, and with `--probes` and `--term-probe` it runs the binding, swap and term probes too ([`solstice_probes.py`](../solstice_probes.py)). [`release_model.py`](../release_model.py) builds a Regular model from one EMA save or the mean of several. The blind-comparison tools named here are not in this repository yet (see [Scripts planned for release](README.md#scripts-planned-for-release)).

## Contents

- [Architecture](#architecture)
- [Architectures we tested](#architectures-we-tested)
- [Hardware and memory](#hardware-and-memory)
- [What it costs](#what-it-costs)
- [Text cache: CPU RAM and disk](#text-cache-cpu-ram-and-disk)
- [Optimizer, batch and schedule](#optimizer-batch-and-schedule)
- [Learning-rate decay: when to start it and where to stop](#learning-rate-decay-when-to-start-it-and-where-to-stop)
- [Evaluation during training](#evaluation-during-training)
- [Picking the checkpoint to release](#picking-the-checkpoint-to-release)
- [What a healthy run looks like](#what-a-healthy-run-looks-like)

## Architecture

Solstice is a rectified-flow hourglass diffusion transformer. It works directly on 32×32 RGBA pixels: no latent space, no autoencoder. The text encoder is frozen and is not trained. The table describes the released 1.0 Regular model, [`pytorch/d62-1224/teacher.safetensors`](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1224/teacher.safetensors) (also as [bf16 Safetensors](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1224/bf16/teacher.safetensors) and [ONNX](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/onnx/d62-1224/teacher/fp32.onnx); every file is listed under [Pick a model](https://huggingface.co/ThalisAI/solstice-62m-pixel-art#pick-a-model)). The beta's Regular model, [`pytorch/d62-1211/teacher.safetensors`](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/pytorch/d62-1211/teacher.safetensors), has exactly the same layout: only the data, the schedule and the weights differ. The full constructor is in [`configs/d62-1224.json`](../configs/d62-1224.json) (the same as [`configs/d62-1211.json`](../configs/d62-1211.json)), whose `size` field names the layout `r80p-loop83-d2`, and the model code is [`model.py`](../model.py). [Full diagram](../images/architecture-d62-1224.png).

| Part | d62 Regular (teacher): 1.0 and the beta |
|---|---|
| Parameters (not counting the text encoder) | **61.56M** (61,559,446, counted from `teacher.safetensors`): stem and head 2.63M, 16×16 stages 29.0M, 8×8 core 26.59M, conditioning 3.35M |
| Stem and head | convolutions at 32×32, 128 channels |
| 16×16 encoder | 4 DiT blocks, width 384, 6 heads, MLP 1152, run once |
| 8×8 core | 8 DiT blocks, width 384, 6 heads, MLP 1024, **run 3 times** with a learned loop embedding (24 block evaluations from 8 blocks of weights) |
| 16×16 decoder | 4 DiT blocks, **run 2 times** with a pass embedding that starts at zero, so the second pass begins as a copy of the first |
| Pixel blocks | 2 small DiT blocks at full 32×32 resolution (width 128, 4 heads, MLP 384), for outlines and single-pixel detail |
| Target | the clean sprite (x0 prediction). `forward()` returns a velocity, `v = (x_t − x̂0) / max(t, 0.05)`, so velocity samplers work unchanged |
| Self-conditioning | the stem takes 8 channels: the noisy sprite plus the model's previous clean-sprite estimate. In training, half of each batch gets the model's own estimate (computed without gradients), and the other half gets zeros |
| Text encoder | frozen T5Gemma-2b encoder (`google/t5gemma-2b-2b-ul2`), **64 tokens × 2304**. Token states feed cross-attention; their masked mean feeds the conditioning |
| Prompt template | `pixel art, 32px, <caption>` |
| Output | 4 channels, RGBA, alpha in −1…1, sampled to binary transparency |
| Sampling | 30 Heun steps, classifier-free guidance 4 down to t = 0.75 (from the config's `sampling` block) |

**The Guidance and Turbo models share this layout.** Guidance 40-step and Turbo 20-, 8-, 4- and 2-step (`guidance-40-step.safetensors` and `student-N-step.safetensors` in the same folder; 1.0 also has the beta ladder's 10- and 5-step students) use the same config file and the same blocks, with one addition: a guidance-scale embedding, a two-layer MLP that adds the guidance weight to the conditioning (246,528 parameters). Each of them has **61.81M** parameters (61,805,974). They take the guidance weight as an input instead of running the model twice for classifier-free guidance, and their self-conditioning input is zeros. How they are made: [Distillation](fine-tuning.md#distillation-the-guidance-and-turbo-models).

**Loss.** MSE on the velocity, weighted per pixel. On the colour channels the weights are 0.15 on transparent background, 1.0 on the sprite and +0.5 on a one-pixel ring around the silhouette. On alpha the weights are 1.0, plus 1.0 on the same ring. Outlines carry most of a sprite's identity at 32 px, and the ring weight puts the loss on them.

**Why this layout (measured):**

- **T5Gemma-2b** beat a frozen SigLIP-base and flan-T5 text encoder on the same backbone at the same step budget.
- **The looped core** (61.6M) matched a 74.6M flat layout on held-out designs at 24k steps and drew better structure by eye. The 8×8 core is saturated: two loops score about like three, and six blocks nearly like eight.
- **The second decoder pass** adds 768 parameters and about 1.28× step time. At 12k steps it lowered held-out design loss from 0.1076 to 0.1067 against the same layout without it, with the gain in the middle and high-noise steps (t = 0.7: 0.1380 → 0.1358). It was behind at 6k and crossed over. Three older 24k-step runs that moved blocks from 8×8 to 16×16 point the same way. The failures left on sample sheets are 1-2 px marks, which 8×8 tokens (4×4 px each) cannot resolve.
- **The pixel blocks** were the largest single architecture gain in the 24k-step A/B tests.

## Architectures we tested

The layout above was not the first one. This section lists every architecture we trained on the way to it, in the order we tried them, with one diagram each. Diagrams read top to bottom; orange is the 32×32 pixel stage, teal a 16×16 token stage, blue the 8×8 token stage; dashed lines are skip connections and a looped arrow marks blocks that run more than once with the same weights. Each stack of thin lines is one line per block. Layouts are written *encoder + core + decoder* in DiT blocks, and *4 − (8 × 3) − 4* means a core of 8 blocks run 3 times.

Losses here are held-out design loss (unseen designs, lower is better). They can only be compared inside one group: the groups used different data and step counts. Two runs of the same layout with different seeds differed by about 0.0001 to 0.0004 at 24k steps, so smaller gaps decide nothing. Most of these are short A/B runs from scratch (6k to 24k steps at batch 256) with one seed each; only the four marked releases were trained to the end.

### Features the layouts share

| Feature | First tested | In which layouts | Kept? |
|---|---|---|---|
| Pixel space with built-in transparency, no autoencoder | 2026-11-24 | all | yes (RGBA from layout 2 on) |
| Frozen text encoder read by cross-attention | 2026-11-24 | all | yes; T5Gemma-2b from 2026-11-30 |
| Hourglass: conv stem and head at 32×32, DiT stages at 16×16 and 8×8, two skip connections | 2026-11-29 | 2 to 16 (16 has no 8×8 stage) | yes |
| Rectified flow, velocity prediction | 2026-11-29 | 2 to 5 | replaced by clean-sprite prediction |
| Per-block AdaLN from timestep + pooled text | 2026-11-29 | 2, 4 to 16 | yes (the shared form, 3, was dropped) |
| Guidance-scale embedding (distilled models only) | 2026-12-01 | Guidance and Turbo models of every release | yes |
| Depth moved from 8×8 to 16×16, wider stem | 2026-12-02 | 6 to 16 | yes |
| Clean-sprite (x̂₀) prediction, returned as velocity | 2026-12-02 | 6 to 16 | yes |
| Self-conditioning (previous x̂₀ as 4 more input channels) | 2026-12-02 | 6 to 16 | yes |
| Pixel blocks (2 DiT blocks over all 1,024 pixels) | 2026-12-02 | 7 to 16 | yes |
| Looped (weight-tied) core with a loop embedding | 2026-12-03 | 10 to 16 | yes, 8 blocks × 3 |
| Decoder run twice with a pass embedding | 2026-12-06 | 14 | yes |

### 1. Before the hourglass: a masked palette-index model (2026-11-24)

| 1. Masked palette-index transformer |
|:---:|
| <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-01-masked-palette.png" width="330" alt="Masked palette-index transformer: palette indices in, 2×2 pixel patches, a flat stack of transformer blocks with the palette swatches in the sequence, pointer head out"> |

The first from-scratch model was not a diffusion model. Each pixel is one of the sprite's own palette swatches, transparent, or hidden; pixels are packed 2×2 into 256 tokens, the swatches sit in the same sequence, and a pointer head scores every pixel against the swatches. Colours are exact and transparency is binary by construction. The stack is flat: one resolution, no hourglass. The frozen text encoder is read by cross-attention, with a row prompt (the subject) and a cell prompt (the variant).

**Outcome.** Not released. It was trained on a few hundred designs and memorised them; none of the regularisation runs changed that. What we took from it: the problem was the number of subjects, not the masking, and the proposal that followed put most of the parameters at low resolution, in an hourglass. Pixel space, binary transparency and the frozen text encoder carried over. The palette pointer did not: later models draw continuous RGBA.

### 2. The 2 + N + 2 hourglass with velocity prediction (2026-11-29 to 2026-12-01)

| 2. 2 + 8 + 2, three text encoders | 3. 2 + 8 + 2, shared modulation |
|:---:|:---:|
| <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-02-2-8-2-encoders.png" width="330" alt="2 + 8 + 2 hourglass, 36M, with one of three frozen text encoders"> | <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-03-2-8-2-shared-adaln.png" width="330" alt="2 + 8 + 2 hourglass with a shared AdaLN projection and a rank-32 residual per block"> |

| 4. 2 + 28 + 2, about 160M | 5. 2 + 20 + 2, s80-1201 |
|:---:|:---:|
| <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-04-2-28-2-160m.png" width="330" alt="2 + 28 + 2 hourglass with a width-512 core, about 160M"> | <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-05-2-20-2-s80-1201.png" width="330" alt="2 + 20 + 2 hourglass, s80-1201, 76.6M"> |

**2. The starting point (2026-11-29).** Nyx Image 36M's rectified-flow hourglass, unchanged: a conv stem and head at 32×32 (64 channels), 2 DiT blocks on each side at 16×16 (width 256), 8 DiT blocks at 8×8 (width 384), skip connections at 32×32 and 16×16, velocity prediction. We trained it three times at the same step budget with a different frozen text encoder each time: SigLIP-base (the original's), flan-T5-base and T5Gemma-2b. **Outcome:** T5Gemma-2b won on held-out design loss (0.1214 against 0.1236 for SigLIP and 0.1244 for flan-T5 at 12k steps) and on the prompt-binding probes. Every later layout uses it, with 64 tokens × 2304, the tokens in cross-attention and their mean in the conditioning.

**3. Shared modulation (2026-11-30).** The same layout with the per-block AdaLN projections replaced by one shared projection per width plus a rank-32 residual per block, which removes 7M parameters (29.0M against 36.0M). **Outcome:** it matched the per-block form on loss, and was dropped because it cost prompt binding. Every later layout keeps per-block AdaLN.

**4 and 5. The capacity ladder (2026-11-30 to 2026-12-01).** Parameters were added to the 8×8 core only, depth first and then width: 20 blocks at width 384 (about 80M) and 28 blocks at width 512 (about 160M), with the 16×16 stages and the stem left as they were. **Outcome:** at 24k steps the three sizes were within 1% of each other on held-out design loss (0.1207 at 36M, 0.1198 at 80M, 0.1197 at 160M), while halving the number of designs cost about 3%. The model was limited by data, not size, so the long run used the 80M layout. That run is **s80-1201** (alpha 1, 76.6M, 2026-12-01): [`configs/s80-1201.json`](../configs/s80-1201.json), [full diagram](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-s80-1201.png). A larger step on the same ladder (30 core blocks at width 640, about 250M) was deferred and never trained.

### 3. Rebalanced depth, clean-sprite prediction and self-conditioning (2026-12-01 to 2026-12-03)

| 6. 4 + 12 + 4, r80-1202 | 7. 4 + 12 + 4 + pixel blocks |
|:---:|:---:|
| <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-06-4-12-4-r80-1202.png" width="330" alt="4 + 12 + 4 hourglass, r80-1202, with clean-sprite prediction and self-conditioning"> | <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-07-4-12-4-pixel.png" width="330" alt="4 + 12 + 4 hourglass with two pixel blocks at 32×32"> |

| 8. 3 + 14 + 3 | 9. 6 + 8 + 6 |
|:---:|:---:|
| <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-08-3-14-3.png" width="330" alt="3 + 14 + 3 hourglass with pixel blocks"> | <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-09-6-8-6.png" width="330" alt="6 + 8 + 6 hourglass with pixel blocks"> |

**6. Rebalanced (2026-12-02).** s80-1201 had 20 of its 24 blocks at 8×8, where one token covers 4×4 pixels. This layout moves depth outward: 4 + 12 + 4 blocks, the 16×16 stages widened from 256 to 384 and the stem and head from 64 to 128 channels. Two training changes came with it: the head predicts the clean sprite (returned as a velocity), and the stem takes the model's previous estimate as four more input channels (self-conditioning). In short A/B runs both changes were neutral on held-out loss (within 0.0007 at 6k steps, 0.0002 at 24k). **Outcome:** released as **r80-1202** (alpha 2, 73.1M): [full diagram](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-r80-1202.png) and [details](older-releases.md#r80-1202-alpha-2).

**7. Pixel blocks (2026-12-02).** Two small DiT blocks (width 128) over all 1,024 pixels, between the decoder and the head, for outlines and single-pixel detail: 74.6M. **Outcome:** held-out design loss at 6k steps fell from 0.1131 to 0.1089, the largest single architecture gain we measured. Every later layout has them; r80-1202 does not. This layout became the flat reference for the looped ones.

**8 and 9. Depth split (2026-12-03).** With the pixel blocks in and 20 blocks of depth kept, how should they be split between 16×16 and 8×8? Three 24k-step runs: 3 + 14 + 3 (74.3M), 4 + 12 + 4 (layout 7) and 6 + 8 + 6 (75.1M). **Outcome:** loss fell with every block moved from 8×8 to 16×16: 0.1021, 0.1014 and 0.1002, with the same order at the noisiest steps. Neither was trained further (the first looped core was in the same round of runs), but the result is one reason the later experiments spend compute at 16×16.

### 4. The looped core (2026-12-03 to 2026-12-06)

| 10. 4 − (6 × 2) − 4 | 11. 4 − (12 × 2) − 4 |
|:---:|:---:|
| <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-10-4-6x2-4.png" width="330" alt="Looped core of 6 blocks run twice, 55.1M"> | <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-11-4-12x2-4.png" width="330" alt="Looped core of 12 blocks run twice, 74.6M"> |

| 12. 4 − (8 × 3) − 4, l62-1204 | 13. 4 − (6 × 3) − 4 |
|:---:|:---:|
| <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-12-4-8x3-4-l62-1204.png" width="330" alt="Looped core of 8 blocks run three times, l62-1204, 61.6M"> | <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-13-4-6x3-4.png" width="330" alt="Looped core of 6 blocks run three times, 55.1M"> |

The core blocks run several times per forward with the same weights; a learned loop embedding, added to the conditioning, tells each pass which one it is. Everything else is layout 7.

**10. Six blocks, twice (2026-12-03).** The same 12 block evaluations as the flat 4 + 12 + 4 core from half the weights: 55.1M against 74.6M. **Outcome:** it matched the flat layout at 24k steps (0.1019 against 0.1014) and looked a little better by eye on dice, arrows and crates, a little worse on playing cards. One pass to two was free.

**11 and 12. Twenty-four evaluations, two ways (2026-12-04).** The freed parameters were spent in two ways: 12 blocks run twice (74.6M, the flat layout's size) and 8 blocks run three times (61.6M). **Outcome:** 0.1018 and 0.1011 at 24k steps. Twelve-by-two led early and lost by 24k; by eye it was better on arrows and hands, eight-by-three on dice, cards, dominoes, crates and spiders. Eight-by-three was picked for the long run, **l62-1204** (alpha 3, 61.6M), [full diagram](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-l62-1204.png) and [details](older-releases.md#l62-1204-alpha-3).

**13. Six blocks, three times (2026-12-06).** Does the third pass need eight blocks? 55.1M. **Outcome:** 0.1039 against 0.1035 for eight-by-three at 24k steps, inside the noise, and slightly worse at the noisiest steps: a cheaper option, not a better one. Run on the trained l62-1204 with passes left out or added, two passes scored like three (0.1005 to 0.1007 against 0.1006) and a fourth pass was worse (0.1047). The 8×8 core was saturated, so the next experiments left it alone.

### 5. More compute at fine resolution (2026-12-06 to 2026-12-24)

| 14. Decoder run twice, d62-1211 and d62-1224 | 15. Pixel blocks run twice | 16. Core at 16×16 |
|:---:|:---:|:---:|
| <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-14-decoder-x2-d62.png" width="290" alt="Looped 8 × 3 core with the 16×16 decoder run twice: the released d62 layout"> | <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-15-pixel-x2.png" width="290" alt="Looped 8 × 3 core with the two pixel blocks run twice"> | <img src="https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/architecture-history-16-core-16x16.png" width="290" alt="Looped core of 6 blocks run twice on the 16×16 grid, no 8×8 stage"> |

What l62-1204 still got wrong on sample sheets was 1 to 2 pixels wide: dice pips, fingers, eyes, skewed edges. The 8×8 core got 24 block evaluations per forward and the 16×16 stages 8. All three layouts here start from l62-1204 and move compute toward the pixels.

**14. Decoder run twice (2026-12-06).** The four 16×16 decoder blocks run twice with shared weights and their own pass embedding, which starts at zero so the second pass begins as a copy of the first. It adds 768 parameters and about 1.28× step time. **Outcome:** behind l62-1204's layout at 6k steps, ahead from 12k on: 0.1028 against 0.1035 at 24k and 0.1005 against 0.1016 at 48k, with the gain at the middle and high noise levels. Chosen for the next long runs: **d62-1211** (the beta, 2026-12-11) and **d62-1224** (1.0, 2026-12-24), which have the same architecture ([`configs/d62-1224.json`](../configs/d62-1224.json), [full diagram](../images/architecture-d62-1224.png)).

**15. Pixel blocks run twice (2026-12-10).** The same idea one stage further out: the two 32×32 pixel blocks run twice. Also 768 more parameters. **Outcome:** 0.1030 at 24k steps, between l62-1204's layout (0.1035) and the looped decoder (0.1028). Recorded, not pursued.

**16. Core at 16×16 (2026-12-10).** The 8×8 stage is removed: the looped core (6 blocks run twice) works on the 16×16 grid, 256 tokens, with 1×1 convolutions where the down- and up-sampling were. 53.4M, the smallest layout since the first hourglass. **Outcome:** the lowest loss of the group at every evaluation, 0.1014 at 24k steps against 0.1028 for the looped decoder, again at the middle and high noise levels, at about the step time of layout 15 and a little more memory than the looped decoder. It finished a few hours before the d62-1211 run started, with one seed and its sample sheets not yet judged, and an earlier run that scored better had looked worse, so the long run kept the looped decoder. It has had no long run, and [`model.py`](../model.py) does not include it (nor layout 15).

A fourth layout in this group, with the 32×32 path widened (stem 128 → 192 channels and wider pixel blocks, 64.0M), was prepared and never trained.

### All layouts side by side

| # | First tested | Layout (encoder + core + decoder) | Parameters | Core grid | Pixel blocks | Prediction | Self-cond. | Text encoder | Outcome |
|---:|---|---|---:|---|---|---|---|---|---|
| 1 | 2026-11-24 | flat masked transformer, palette indices | – | 16×16 only | – | palette index | – | frozen, cross-attention | not released; memorised a small set |
| 2 | 2026-11-29 | 2 + 8 + 2 | 36M | 8×8 | – | velocity | no | SigLIP-base, flan-T5-base, T5Gemma-2b | T5Gemma-2b kept |
| 3 | 2026-11-30 | 2 + 8 + 2, shared AdaLN | 29.0M | 8×8 | – | velocity | no | SigLIP-base | dropped: cost binding |
| 4 | 2026-11-30 | 2 + 28 + 2, core width 512 | about 160M | 8×8 | – | velocity | no | T5Gemma-2b | no gain over 80M |
| 5 | 2026-11-30 | 2 + 20 + 2 | 76.6M | 8×8 | – | velocity | no | T5Gemma-2b | **s80-1201** |
| 6 | 2026-12-02 | 4 + 12 + 4 | 73.1M | 8×8 | – | x̂₀ | yes | T5Gemma-2b | **r80-1202** |
| 7 | 2026-12-02 | 4 + 12 + 4 | 74.6M | 8×8 | 2 | x̂₀ | yes | T5Gemma-2b | pixel blocks kept; flat reference |
| 8 | 2026-12-03 | 3 + 14 + 3 | 74.3M | 8×8 | 2 | x̂₀ | yes | T5Gemma-2b | worst of the depth splits |
| 9 | 2026-12-03 | 6 + 8 + 6 | 75.1M | 8×8 | 2 | x̂₀ | yes | T5Gemma-2b | best of the depth splits |
| 10 | 2026-12-03 | 4 − (6 × 2) − 4 | 55.1M | 8×8 | 2 | x̂₀ | yes | T5Gemma-2b | matched the flat 74.6M layout |
| 11 | 2026-12-04 | 4 − (12 × 2) − 4 | 74.6M | 8×8 | 2 | x̂₀ | yes | T5Gemma-2b | behind 8 × 3 at 24k |
| 12 | 2026-12-04 | 4 − (8 × 3) − 4 | 61.6M | 8×8 | 2 | x̂₀ | yes | T5Gemma-2b | **l62-1204** |
| 13 | 2026-12-06 | 4 − (6 × 3) − 4 | 55.1M | 8×8 | 2 | x̂₀ | yes | T5Gemma-2b | cheaper, no better |
| 14 | 2026-12-06 | 4 − (8 × 3) − (4 × 2) | 61.6M | 8×8 | 2 | x̂₀ | yes | T5Gemma-2b | **d62-1211**, **d62-1224** |
| 15 | 2026-12-10 | 4 − (8 × 3) − 4, pixel blocks × 2 | 61.6M | 8×8 | 2 × 2 | x̂₀ | yes | T5Gemma-2b | small gain, not pursued |
| 16 | 2026-12-10 | 4 − (6 × 2) − 4, core at 16×16 | 53.4M | 16×16 | 2 | x̂₀ | yes | T5Gemma-2b | best 24k loss; no long run |

Parameter counts leave out the text encoder. Those of layouts 8 and 9 are counted from [`model.py`](../model.py) with the other settings of layout 7; the rest are the counts recorded with the runs. The diagrams are in [`images/`](../images) as `architecture-history-*.svg` and `.png`.

## Hardware and memory

Training uses batch 256, bf16 autocast and `torch.compile`, on one GPU.

| GPU | Layout | Batch | GPU memory (allocated) | Step time | Notes |
|---|---|---:|---:|---:|---|
| RTX PRO 5000 Blackwell, 48 GB | d62 | 256 | 35.7 GB (peak, in the pre-launch test) | **0.78 min per 100 steps** (0.47 s/step) | the 1.0 run, with `train_model.py` as published; 0.46-0.47 s/step from the first steps to the last |
| RTX PRO 5000 Blackwell, 48 GB | d62 | 256 | **33.9 GB** | 0.90 min per 100 steps (0.54 s/step) | the beta run, with the in-house trainer; flat from step 300 to the end of the stable phase |
| RTX A6000, 48 GB | d62 | 256 | 33.6-33.7 GB | 1.55 min per 100 steps | a 24k-step rehearsal for the beta took 371.9 min |
| RTX PRO 5000 Blackwell, 48 GB | l62 (decoder runs once) | 256 | 27.8 GB | 0.86 min per 100 steps | including evals |
| RTX A6000, 48 GB | l62 | 256 | not recorded | 1.50 min per 100 steps | |

- **A 48 GB card fits batch 256** with `torch.compile` (33.9 GB). Without it, batch 256 takes two micro-batches on a 48 GB card (30.9 GB at micro-batch 128). A 24 GB card does not fit it in one pass: with `torch.compile` off, 16.2 GB at micro-batch 64 and 8.8 GB at 32; with it on, micro-batch 128 (two micro-batches) took 17.9 GB and micro-batch 64 took 9.9 GB, measured on an RTX 4090 (see [Measured on other cards](#measured-on-other-cards)). Even the 32 GB RTX 5090 ran out of memory at batch 256 in one piece with `torch.compile` on (29.8 GB allocated of 31.4 GB). The trainer splits each batch into micro-batches (`--accum`, gradient accumulation; same maths, less activation memory) and picks the split from the free GPU memory; it also has a gradient-checkpointing option for the core (`--ckpt`). Memory per micro-batch is in [Train your own](train-your-own.md#memory-and-time). Speed with `--ckpt` on the d62 layout: not measured; speed of micro-batches with `torch.compile` on is in the table below. Other batch sizes: not measured. If you change the batch, the learning rates below were only tuned at 256.
### Measured on other cards

Measured on 2026-12-28 on an RTX 4090 and an RTX 5090 with the public repo code (commit 9653898) and the public 1.0 recipe: batch 256, bf16 autocast, `--compile` on, both EMAs, torch 2.16.0+cu132, driver 595.112.13. Step time is the mean from step 100 on, on 200 sprites from the public prior dataset. The last column is the 336,000 steps of the 1.0 run, steps only.

| GPU | Micro-batch x `--accum` | Step time | Peak GPU memory | 336,000 steps, steps only |
|---|---|---:|---:|---:|
| RTX 5090, 32 GB | 256 x 1 | out of memory (29.8 GB allocated of 31.4 GB) | - | - |
| RTX 5090, 32 GB | 128 x 2 | 0.3705 s | 17.9 GB | 34.6 h |
| RTX 5090, 32 GB | 64 x 4 | 0.4032 s | not logged | 37.6 h |
| RTX 4090, 24 GB | 128 x 2 | 0.5077 s | 17.9 GB | 47.4 h |
| RTX 4090, 24 GB | 64 x 4 | 0.5476 s | 9.9 GB | 51.1 h |

Scaling the 1.0 run's 6.3 h of evals and saves by step time gives about 54 h wall-clock on an RTX 4090 and about 40 h on an RTX 5090 at micro-batch 128 (estimates, not measured end to end), against 50.1 h measured on the RTX PRO 5000 Blackwell. A smaller micro-batch costs about 8% more per step on both cards.

- **Why 1.0's steps are faster.** Same card, same layout and batch: 0.47 s per step against the beta's 0.54 s. The published trainer reads each batch's text-cache rows with parallel reads, prepares batches ahead on a prefetch thread, and runs the Muon update as one captured CUDA graph.
- **Evals cost time.** One eval (held-out losses, probes and sample sheets) took about 5 min on the Blackwell card in the 1.0 run, where the sample sheets replay captured CUDA graphs, and about 6.4 min in the beta's. The 1.0 run had 74 evals: every 6,000 steps all the way, and every 4,000 steps as well during the decay. The beta had 64: every 6,000 steps to 228,000, then every 2,000.
- **Total time.** The 1.0 run took **50.1 h wall-clock for 336,000 steps on one RTX PRO 5000 Blackwell**, from launch to the last eval in one go: about 43.7 h of steps plus about 6.3 h of evals and saves. The beta's 280,000 steps took 49.1 h on the same card (about 42 h of steps plus about 7 h of evals and saves). On an RTX A6000, the beta's run is about 72-76 h (estimate from the rehearsal's measured rate); the 1.0 run on an A6000: not measured.
- **Throughput limit.** A model this small fills a large GPU poorly: we measured about 18% of the A6000's dense bf16 peak. Expect H100- or B200-class cards to fall well short of their peak speed-up unless you raise the batch, which needs new learning rates. Measured speed on those cards: not measured.
- **`torch.compile`:** every reference run used it, so the uncompiled speed of the diffusion trainer is not measured. For comparison, in the Prism text-encoder distillation trainer (a different, launch-bound trainer) on an RTX A6000, compiling gave 2.35-3.18× more steps per second and 35-38% less peak memory. Fused AdamW alone gave 1.02-1.03×.
- **Disk for checkpoints.** One EMA weights file is 246 MB (61.56M fp32 parameters), and one full training state (weights, EMA and both optimizers) is 828 MB. With saves every 6k steps and every 2k steps during the decay, the beta run wrote about 25-30 GB. A second EMA (`--ema2`, as in 1.0) writes a second weights file at every save and makes the state about 1 GB; 1.0's decay was also twice as long, so plan for about twice the beta's disk. The trainer overwrites one rolling `state.pt`. If you want to branch a different decay later, copy it to a numbered file at each save (keeping one every 6k steps from 36k to 144k took about 16 GB).

## What it costs

Estimated cloud prices for making a sprite set with Krea 2 and our pixel-art LoRA and training Solstice on it from scratch. Prices are RunPod Secure Cloud on-demand rates in December 2026; the render rates are what we measured on those pods.

| Dataset (kept sprites) | Render pods | Rendering | Training + text embeddings | Working storage, 1 week | R2 backup, 1 year | **Total** |
|---|---|---:|---:|---:|---:|---:|
| 250k | 2× RTX 4090 | $98 | $50 | $4 | $11 | **about $165** |
| 250k | 2× RTX 5090 | $139 | $50 | $4 | $11 | **about $205** |
| 500k | 2× RTX 4090 | $195 | $53 | $8 | $11 | **about $270** |
| 500k | 2× RTX 5090 | $278 | $53 | $8 | $11 | **about $350** |
| 1M | 2× RTX 4090 | $391 | $58 | $16 | $12 | **about $480** |
| 1M | 2× RTX 5090 | $556 | $58 | $16 | $12 | **about $640** |

- **Rendering.** A 2× RTX 4090 pod ($1.78/h) drew about 5,350 sprites an hour (16 per 21.5 s per card), about 3,000 per dollar. Three 2× RTX 5090 pods ($2.78/h each) drew about 17,700 an hour together, about 2,100 per dollar: faster, but dearer per sprite. The table assumes 85% of renders are kept after review. One pod takes about 55 / 110 / 220 hours for 250k / 500k / 1M kept sprites on 4090s (about 50 / 100 / 200 on 5090s); run several pods side by side to shorten that.
- **Training.** The 1.0 schedule (336,000 steps) takes about 50 h on an RTX PRO 5000 Blackwell ($0.96/h) whatever the set size, plus about 10 h to build the text embeddings for 1M captions, scaled by caption count for the smaller sets.
- **Working storage.** A network volume at about $0.07 per GB per month, sized 250 GB / 500 GB / 1 TB and kept for about a week (rendering, then training).
- **Backup.** One model version (8.2 GB, every 1.0 file), its training states (60.1 GB) and the sprite set (a few GB) in Cloudflare R2: $0.015 per GB per month after the free 10 GB, no download fees.
- **Not included:** captioning (at this scale probably the largest cost after rendering), the Krea LoRA training, failed or repeated runs, and the turbo/Prism/ONNX release steps.

## Text cache: CPU RAM and disk

The frozen text encoder runs once per caption, before training, and its outputs are stored in a cache. The trainer then reads token states from the cache and never loads the encoder.

| Item | Beta run | 1.0 run |
|---|---|---|
| What is stored | int8 token states (64 × 2304) with one fp16 scale per token, about 147 KB per string, plus a pooled vector (about 152 KB in all) | same |
| Strings | 980,155 in the cache (885,033 needed by the pack): full captions, design rows, short forms, the mirrored form of each for flipped sprites, and probe prompts. About 2 strings per sprite once short forms are added (+23.7% over full captions and rows alone) | about 3.4 million: the same forms plus a reordered variant of each caption |
| Disk | about 130 GB: an 81.5 GB base plus about 50 GB of incremental shards | about 485 GB: a 110 GB base plus three incremental shards (185, 171 and 18 GB) |
| Encoding speed | 110 strings per second on the Blackwell card, beside a training run (552,980 strings in 84 min) | same encoder and card |
| Encoder memory | 5.5 GB peak GPU memory while encoding | same |

- **Incremental shards.** Adding sprites does not mean re-encoding everything: a shard encodes only the strings the existing cache lacks, and the loader opens all shards together. For the beta's pack this took about an hour instead of the 2.2 h of a full build.
- **Memory-mapped reads.** The cache is opened memory-mapped, read-only. The beta trainer's own memory stayed at **3.7 GB** after 35 hours. The other 133 GB of its resident size was file pages of the cache and the sprite pack, which the kernel counts as page cache and can drop.
- **RAM that holds the cache is best, but 1.0 trained without it.** If the page cache can't hold the whole cache, rows are read cold from disk (about 1.7 ms per row, read one at a time) and steps slow down. Nothing crashes. For a cache the beta's size, plan for about 130-140 GB of free RAM beside the trainer. 1.0's cache was larger than the training machine's RAM (see below), and the published trainer reads each batch's rows with parallel reads on a prefetch thread: about 12 ms per batch, where one row at a time took 100-120 ms. Its step time stayed at 0.46-0.47 s for the whole run. Other storage: not measured.
- **Reading the cache into RAM instead of mapping it** costs much more process memory. For distillation, the same cache took about **60 GB RSS read into RAM against about 5 GB memory-mapped**.
- **1.0's cache.** The same format and encoder, built the same way, and much larger: about 485 GB, nearly twice the training machine's 256 GB of RAM. The set has nearly three times as many sprites, and 1.0 also trains on a reordered variant of each caption, which is one more string per caption to encode. The base and the shards can sit on different disks; the loader opens them together.
- **Every caption form must be in the cache.** The trainer looks up every string strictly. A missing caption, mirrored caption or short form stops the run before step 0, not halfway through. `train_model.py` adds a shard for missing strings by itself at start (unless you pass `--no-cache-build`), then unloads the text encoder before the first step.

## Optimizer, batch and schedule

| Setting | 1.0 value (and the beta's, where it differed) |
|---|---|
| Batch | 256 sprites per step |
| Optimizer, matrices | **Muon, lr 0.015**, Nesterov momentum 0.95, 5 Newton-Schulz steps, weight decay 0.01. Applied to every linear weight inside the DiT blocks (self-attention, cross-attention, MLP) |
| Optimizer, everything else | **AdamW, lr 3e-4**, betas (0.9, 0.95), weight decay 0.01 |
| Gradient clipping | 1.0 |
| Warmup | 1,000 steps, linear |
| EMA | two, updated at every step: **0.9995** and a slower **0.999875** (`--ema2`; horizons of about 2,000 and 8,000 steps). Both are written at every save. Evals and sheets during training use the 0.9995 one; the released teacher is the slow one. The beta kept the 0.9995 EMA only |
| Steps | **336,000**. The beta ran 280,000, about 170 passes over each of its training sprites; 1.0's set is nearly three times as large, so each sprite was seen less than half as often |
| Epochs | not set directly; they follow from the steps: epochs = steps × batch ÷ training sprites. 1.0: 336,000 × 256 ÷ its training set ≈ **73** passes over each sprite. The beta: 280,000 × 256 ÷ its set ≈ 170 |
| Learning-rate schedule | flat after warmup to step 228,000, then a cosine decay to **0.1×** at 336,000 (the beta: to 0.2× at 280,000; see the next section) |
| Timestep sampling | logit-normal: `t = sigmoid(m + N(0, 1))`, where t = 1 is pure noise. **m = 0.25** (a shift toward noisier steps) until step 40,000, then ramped linearly to 0 by step 90,000 |
| Horizontal flips | each flippable sprite is mirrored with probability 0.5 and trained on its mirrored caption (left and right swapped). Sprites with readable text or digits are never mirrored. 98.9% of the beta's training sprites may be mirrored |
| Caption forms per sample | full caption 54%, design row 13.5%, short form 13.5%, shuffled variant of the caption 9%, empty 10% (for classifier-free guidance). The shuffled variant is new in 1.0: the beta had none and drew the full caption 63% of the time. See [dataset.md](dataset.md#captions) |
| Source weights | sprites are drawn with replacement by per-source weights. In both runs one source was drawn at half the weight of the rest |

**The 1.0 recipe as a command.** `train_model.py` has no preset named after 1.0. `--preset d62-1211` is the beta's exact recipe, and 1.0 is that preset with five values changed (flags on the command line always win over a preset):

    python train_model.py --data data/my-pack --out runs/my-model --preset d62-1211 \
        --steps 336000 --cooldown-floor 0.1 --ema2 0.999875 --p-reorder 0.1 --eval-every-cooldown 4000

Written out as flags, as the 1.0 run was launched (paths, logging and probe options left out):

    python train_model.py --data data/my-pack --out runs/my-model --preset manual --model d62-1211 --compile \
        --batch 256 --muon-lr 0.015 --adamw-lr 3e-4 --warmup 1000 --ema 0.9995 --ema2 0.999875 --flip aware \
        --t-mean 0.25 --t-mean-ramp 40000,90000 --p-row 0.15 --p-short 0.15 --p-reorder 0.1 --p-empty 0.1 \
        --steps 336000 --cooldown-from 228000 --cooldown-floor 0.1 \
        --save-every 6000 --eval-every 6000 --images-every 6000 \
        --save-every-cooldown 2000 --eval-every-cooldown 4000

- `--model d62-1211` names the model config; [`configs/d62-1224.json`](../configs/d62-1224.json) has the same constructor.
- `--p-reorder` needs a file of shuffled caption variants beside the pack (`reorder_variants.jsonl`, or `--reorder-variants FILE`), and the trainer stops at start if it finds none. The script that writes that file is not in this repository yet. Without one, leave `--p-reorder` out, as the beta did.
- Both runs added `--source-weights` for their one half-weight source (`"<source>=1,default=2"`, matched against the `source` label of each sprite), and 1.0 ran with `--probes --term-probe`.
- **The beta's recipe** is `--preset d62-1211` alone: 280,000 steps, decay to 0.2×, one EMA, no shuffled captions, evals every 2,000 steps in the decay.

**How these values were chosen.**

- **Learning rates:** a 6k-step sweep could not rank them. Muon 0.010 / 0.015 / 0.022 gave held-out loss 0.1126 / 0.1127 / 0.1137, and AdamW 2e-4 / 4.5e-4 gave 0.1136 / 0.1128. Every reference run since has used Muon 0.015 and AdamW 3e-4, 1.0 included, and the beta's smoke test matched an earlier run's first 200 steps with them.
- **Noise shift:** a shifted run trained the high-noise steps (where structure is decided), at a cost at the low-noise steps. In a matched test, the low-noise cost was gone 15k steps after the ramp ended, but the ramped run ended level with an unshifted one (held-out 0.10125 against 0.1013 at 36k). The loss does not show that the shift helps. It was kept because the shifted runs looked better by eye. If you drop it, expect very nearly the same loss.
- **Run length:** at full learning rate, l62's held-out design loss was flat from about 96k to 210k steps (with ~45k designs). The beta, with about twice the designs, was still falling at every eval up to 210k. 1.0, with nearly three times the beta's sprites, was lower or level at every eval up to the decay start (0.0893 at 108k, 0.0877 at 228k, on its own split), and its run was lengthened to 336k by giving the decay 56,000 more steps. The run lengths here are in steps at batch 256; a run on much more or less data than ours needs its own length.
- **Second EMA:** it costs one more copy of the weights in memory and on disk, and gives a second set of candidates at the end. In 1.0 the slow EMA at 332k scored the same held-out loss as the 0.9995 EMA at the same step (0.0803) and was the one picked by eye.

## Learning-rate decay: when to start it and where to stop

![The Solstice 62M 1.0 (d62-1224) training schedule: learning rate, noise shift, where training noise levels land, caption forms](../images/schedule-d62-1224.png)

1.0 holds the full learning rate to step 228,000 (67.9% of the run) and then decays with a cosine to **0.1×** the full rate at step 336,000. That is a 108,000-step decay, 32.1% of the run; it passes 0.2× at about 313k. The beta started its decay at the same step and stopped at **0.2×** at step 280,000: a 52,000-step decay, 18.6% of its run ([the beta's schedule figure](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/resolve/main/images/schedule-d62-1211.png)).

**Early decay helps.**

- l62's decay helped at once. A branch decay from mid-run improved within 2-4k steps of cooling. In l62's own decay, held-out sprite loss set a new best at every eval (0.0770 at 210k → 0.0746 at 242k), the lowest-noise loss fell (t = 0.1: 0.0687 → 0.0670), and dice and domino pips cleaned up by eye.
- Hands improved through the decay. On a strict count over 32 seeds of an open-hand prompt, l62 drew more than five fingers on 7 of 32 at 210k (before its decay) and on 3 of 32 at the end (248k).

**On smaller data, the last few percent of decay hurt.**

- l62's best held-out checkpoints were mid-decay: 230k at 0.62× the full rate (held-out designs 0.0997, text gain 0.0219) and 234k at 0.51× (0.0998 / 0.0213). Below about 0.5×, caption-following fell faster than detail improved (240k at 0.33×: 0.0999 / 0.0204). Held-out sprite loss kept falling to the end, but that is the model fitting training designs harder.
- Two other decay tests both turned worse below 0.25× the full rate.
- r80-1202's final checkpoint memorised the training set. Held-out design loss rose from 0.1238 (168k, released) to 0.1276 (176.5k, final), and the binding score fell from 0.58 to 0.49.

**On the beta's data it did not, by loss.** The beta has about twice l62's designs and fewer sprites per design. Its held-out design loss fell at every 2,000-step eval from 238k to the end, and the last eval was the lowest of the run (0.0888 at 228k, 0.0861 at 262k, 0.0855 at 270k, **0.0846 at 280k**). Held-out text gain held at 0.0270-0.0277 through the decay, so caption-following did not drop. The train/held-out gap still doubled (0.0023 → 0.0049), but held-out loss kept improving, so most of what the decay fitted carried over to unseen designs. Our reading: the tail harm in l62 and r80 came from fitting individual training sprites, which a pack with more designs leaves less room for. By eye the end was not the best, though: the beta's released Regular model is the EMA at 268k (0.30× the full rate), picked blind over 280k (see [Picking the checkpoint](#picking-the-checkpoint-to-release)).

**On 1.0's data a longer decay to a lower floor did not hurt either.** Held-out design loss was 0.0877 at the decay start and was lower or level at every eval after it: 0.0851 at 280k, 0.0819 at 312k (0.2×), 0.0803 at 332k and **0.0800 at 336k**, the lowest of the run. Most of the gain came in the second half of the decay. Held-out text gain rose all the way (0.0333 at 228k, 0.0349 at 336k), so caption-following did not drop. The train/held-out gap grew from 0.0004 to 0.0017, about a third of the beta's at its end. By eye the best checkpoints were at the very end this time: all three finalists came from saves between 316k and 332k (0.17× to 0.10× the full rate), and the released one is the slow EMA at 332k.

**Where to start.** Across four decay tests, starting the decay earlier never beat starting it later (the differences were within eval noise), and the longest decay tested (60k steps) was the worst at caption-following. Hence the late start in both d62 runs and the beta's 0.2 floor. 1.0 kept the start, lowered the floor to 0.1 and made the decay twice as long (108k steps); on its data, loss, text gain and the by-eye pick all say that did no harm. A floor of 0.02 was planned as a test for the beta and cancelled, so a floor below 0.1: not measured. A 0.1 floor on a set as small as l62's: not measured either, and the l62 and r80 results above are the reason to be careful there.

**Make the decay dense.** Save every 2,000 steps during the decay (every 6,000 before it), so you can pick and average checkpoints from anywhere in the decay instead of taking the last one. The beta also evaluated every 2,000 steps there; 1.0 saved every 2,000 and evaluated every 4,000.

## Evaluation during training

Every 6,000 steps, and more often during the decay (every 4,000 steps as well in 1.0, every 2,000 in the beta), the trainer scores the EMA weights (the 0.9995 EMA when there are two) and writes sample sheets. The losses, text gain and prompt sheets are always on; binding, the swaps and the probe sheets need `--probes` (and `--term-probe` for the term swaps).

| Metric | What it measures |
|---|---|
| Held-out designs | flow loss on sprites of designs never seen in training (the main generalisation number). 1.0 holds out about 0.5% of its designs; the beta held out 634 designs (2,555 sprites) |
| Held-out sprites | flow loss on unseen sprites of designs that are in training (171 sprites in the beta) |
| Train | the same loss on 2,048 fixed training sprites, to read the train/held-out gap |
| Loss per noise level | the same loss at fixed t = 0.1 … 0.9 with fixed noise |
| Text gain | loss with an empty caption minus loss with the real caption, on training and on held-out designs: how much the caption helps |
| Binding | 128 paired-attribute probes ("a green slime with a blue hat" against "a blue slime with a green hat"): does the attribute land on the right object |
| Colour, order and term swaps | whether the right caption scores better than a caption with swapped colours, word order or terms |
| Sheets | fixed prompts and seeds: structure probes (dice, dominoes, hands, buildings), held-out captions, short bare names |

**Caption memorisation warning.** If text gain rises on training sprites while it falls on held-out designs, the model is learning caption → sprite pairs instead of what the words mean. An earlier run did this (training text gain 0.027 → 0.037, held-out 0.021 → 0.015). We alert when the train/held-out text-gain gap passes 0.010, rises more than 0.003 above its lowest point, or held-out text gain drops more than 0.002. The beta's train/held-out loss gap stayed at 0.0016-0.0020 through 140k steps. 1.0's stayed at or under 0.0005 up to the decay start and ended at 0.0017; its text-gain gap (training minus held-out) was 0.0009 at the decay start and 0.0023 at the end, well under the alert.

**Memorisation check (1.0).** Beside every eval of the 1.0 run, a separate script (not in this repository) drew five samples each for 24 designs the model trained on and 24 held-out designs, and measured how far each sample was from the original sprite. Samples were as far from their originals for trained designs as for held-out ones (at 332k: 0.417 and 0.428 of pixels unlike the original), and there were no near-copies at any eval.

## Picking the checkpoint to release

**Judge by eye on fixed sheets, not by the lowest loss.** We have had runs that scored better and looked worse. Held-out loss and the probes set the window to look in and flag broken checkpoints. The pick itself is made by eye: on fixed sample sheets (same prompts, same seeds) compared side by side, and for both d62 runs also in a blind study.

**Try averages of late EMA checkpoints, but rank them against the singles.** Averaging the EMA weights of a few neighbouring decay checkpoints is cheap and often beats any single one, but not always:

- l62-1204's released Regular model is the mean of the EMA weights at **230k, 236k and 244k** of its 250k-step run, picked by eye and held-out metrics.
- r80-1202's released model is the single EMA at 168k, not the 176.5k final (see above).
- The beta's (d62-1211's) released Regular model is the **single EMA at 268k** of its 280k-step run, at 0.30× the full learning rate. Averages were in the running the whole time; in the final rounds the author preferred the single checkpoint, while the LLM judges leaned toward the blends (below).
- 1.0's (d62-1224's) released Regular model is the **single slow EMA (0.999875) at 332k** of its 336k-step run, at 0.10× the full learning rate. A blend of late 0.9995 EMA saves was one of the three finalists and finished 1.4 points behind it in the blind vote. A slow EMA is itself an average over the last several thousand steps, so it does some of what averaging saves does.

**What we did for 1.0:**

1. **Shortlist on fixed sheets.** Candidates were saves of both EMAs from the end of the decay and blends of late 0.9995 EMA saves, drawn on the same fixed sheets with the same prompts and noise (held-out designs beside their original sprites, and the binding probes). The author looked at these first and kept three finalists: the 0.9995 EMA at 328k, the slow EMA at 332k and a blend of late 0.9995 EMA saves.
2. **Blind comparison.** Each finalist drew 1,000 prompts, one caption each from 1,000 different held-out designs, at 4 seeds with the same noise (30 Heun steps, guidance 4). The sprites went onto unlabelled contact sheets, one row per prompt, with the order of the three finalists shuffled in every row, so a reviewer could not learn which was which. For each row a reviewer named the best group or a tie, judging prompt following, clean pixel art and whether the whole subject is in frame. The author reviewed part of the rows and model judges the full set, with the author's votes counted double.
3. **What it showed.** The finalists were very close: the combined vote was 31.2% (0.9995 EMA at 328k), 35.1% (slow EMA at 332k) and 33.7% (blend). Only one judge separated them, placing 328k lowest. The author picked the slow EMA at 332k. Held-out loss could not separate the candidates either: the slow EMA at 332k and the 0.9995 EMA at 332k both scored 0.0803 on held-out designs, and the 0.9995 EMA at 336k scored 0.0800.
4. **Counted probes afterwards.** On 64 seeds, the released model drew a die showing five pips right on 60/64 and a five of hearts on 14/64 (the beta's teacher: about 38/64 and about 12/64). Most misses were well-drawn dice or cards with another count. See [Evaluation: counting](evaluation.md#counting).

The study is evidence for the pick, not the pick itself: the sheets come first, the blind votes check the shortlist over far more prompts than the sheets hold, and the final choice is made by eye.

**What we did for the beta (d62-1211):**

1. **Candidates.** Single EMA checkpoints from 228k to 280k, plus averages of three checkpoints (6k or 2k apart) and a few weighted blends, each built as its last member was written. No average mixed branches (different decay runs) or checkpoints from before the decay started.
2. **Blind ranking.** Each screen showed a random training caption drawn by several shuffled, unlabeled candidates (usually four, two sprites each, on shared seeds). The judge picked a first and second choice and flagged broken tiles. The author answered part of the screens and LLM judges answered the rest, with the author's votes counted double; a judge with a strong bias toward the first tile position was dropped, and tile order was re-shuffled on every view. A Bradley-Terry strength with bootstrap 95% intervals ranked the candidates, and a Wilson interval on the broken-tile rate flagged bad ones.
3. **What the ranking showed.** The beta's checkpoints beat l62-1204 for the author and the LLM judges alike (see the [beta's evaluation](older-releases.md#d62-1211-evaluation)). Averages beat single checkpoints overall, most on the prompts the beta finds hardest (counted objects), but not on scenes with several objects. In the early rounds an equal average of the 250k, 256k and 262k EMAs led, and it won a head-to-head against a 240k/234k blend. Once the last checkpoints of the decay had enough screens, the final rounds (about 1,100 of the author's votes) put the single EMA at 268k first: it beat the 280k end 55-38 head to head, and the author ranked it above the best blend of 262k, 268k and 280k. Held-out loss could not separate these candidates (all within 0.0844-0.0854 on held-out designs).
4. **Counted probes afterwards.** Counted prompts were drawn on 64 seeds by 268k, 274k and 280k after the pick; they went on the model card as limitations and did not change the pick. The end of the decay counted worse: a die showing five pips came out right on about 38/64 at 268k against about 30/64 at 280k, and a five of hearts on about 12/64 against about 4/64. The 280k sprites were cleaner by eye, but they simplified counted objects (fewer pips, aces instead of fives).

[`release_model.py`](../release_model.py) builds a Regular model from one EMA save or the mean of several. The blind ranking and comparison tools are not published yet (see the status note at the top).

## What a healthy run looks like

From the 1.0 run, at batch 256 with the settings above (the beta's first steps in brackets):

| Step | Loss | Gradient norm |
|---:|---:|---:|
| 0 | 4.54 (4.47) | 34.8 (36.3) |
| 100 | 1.12 (1.15) | 13.5 (12.2) |
| 200 | 0.39 (0.38) | 3.0 (2.3) |
| 300 | 0.24 (0.25) | 2.4 (3.0) |

- The learning-rate factor reaches 1.0 at step 1,000.
- After 8k steps the median logged gradient norm was 0.18 at the full learning rate and 0.10 through the decay. One logged value in about 3,300 passed 1.0 (1.04). In the beta the median after 8k was about 0.3, and none passed 1.0.
- The step time stayed flat (0.46-0.47 s from start to end). A rising step time usually means the text cache is being read from disk (see [Text cache](#text-cache-cpu-ram-and-disk)).
- Held-out design loss was 0.1412 at the first eval (6k), 0.0937 at 30k, 0.0906 at 66k and 0.0878 at 210k, lower or level at every eval. It stayed level to the decay start (0.0877 at 228k), then fell through the decay to 0.0800 at 336k. All on 1.0's own held-out split.
- The beta, on its own split, did the same: 0.0939 at 30k, 0.0910 at 66k, 0.0887 at 210k, level to the decay start (0.0888 at 228k), then down at every eval of the decay to 0.0846 at 280k.
- Training loss stayed within about 0.002 of held-out design loss for the whole run.
- The noise-shift ramp (40k-90k) lowers the logged training loss by itself (about 9% by 90k in the beta), because noisier steps have higher loss. Judge that stretch on the fixed-t evals, not the training loss.
- `train_model.py` stops before applying a step whose loss or gradient is not finite, and `state.pt` keeps the last good save (the beta's in-house trainer had no such guard). Keep numbered copies of the training state anyway, so you can resume from before a fault or branch a different decay.
